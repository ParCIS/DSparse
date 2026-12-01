from __future__ import annotations

from typing import Optional

import torch
from flash_mla import cuda

from distributed.a2a_layout import PackedA2AShape


def _shape(local_out: torch.Tensor, world_size: int) -> PackedA2AShape:
    if world_size not in (2, 4, 8):
        raise ValueError("world_size must be 2, 4, or 8")
    if (
        local_out.dim() != 3
        or local_out.dtype != torch.bfloat16
        or not local_out.is_cuda
    ):
        raise ValueError(
            "local_out must be CUDA BF16 [num_queries, world*local_heads, value_dim]"
        )
    queries, heads, value_dim = local_out.shape
    if heads % world_size:
        raise ValueError("head count must be divisible by world_size")
    return PackedA2AShape(world_size, queries, heads // world_size, value_dim)


def pack_a2a(
    local_out: torch.Tensor,
    local_lse: torch.Tensor,
    world_size: int,
    out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, PackedA2AShape]:
    """Pack destination head slices and FP32 LSE into one byte buffer."""
    shape = _shape(local_out, world_size)
    if (
        local_lse.shape != local_out.shape[:2]
        or local_lse.dtype != torch.float32
        or not local_lse.is_cuda
    ):
        raise ValueError("local_lse must be CUDA FP32 [num_queries, world*local_heads]")
    send_bytes = (
        torch.empty(shape.total_bytes, dtype=torch.uint8, device=local_out.device)
        if out is None
        else out
    )
    if send_bytes.numel() != shape.total_bytes:
        raise ValueError("packed send buffer size mismatch")
    cuda.dsa_dist_pack_a2a(
        local_out.contiguous(), local_lse.contiguous(), send_bytes, world_size
    )
    return send_bytes, shape


def merge_packed_a2a(
    recv_bytes: torch.Tensor,
    shape: PackedA2AShape,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """FP32-accumulate all source partials and round once to BF16."""
    if recv_bytes.dtype != torch.uint8 or not recv_bytes.is_cuda:
        raise ValueError("recv_bytes must be a CUDA uint8 tensor")
    if recv_bytes.numel() != shape.total_bytes:
        raise ValueError("packed receive buffer size mismatch")
    merged = (
        torch.empty(
            (shape.num_queries, shape.local_heads, shape.value_dim),
            dtype=torch.bfloat16,
            device=recv_bytes.device,
        )
        if out is None
        else out
    )
    cuda.dsa_dist_merge_packed_a2a(recv_bytes.contiguous(), merged, shape.world_size)
    return merged
