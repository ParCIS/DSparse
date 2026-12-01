from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class PrefillProjectionResult:
    local_heads_output: torch.Tensor
    query_to_head_bytes: int


def exchange_prefill_output(
    projected: torch.Tensor,
    reducer_query_counts: Sequence[int],
    group: Optional[dist.ProcessGroup] = None,
    *,
    recv_output: Optional[torch.Tensor] = None,
    send_output: Optional[torch.Tensor] = None,
    heads_first: bool = False,
    all_to_all_fn: Optional[Callable[..., None]] = None,
) -> PrefillProjectionResult:
    """Restore global query/head order for an already-projected owner output.

    The production path (INT-005): SGLang owns the full-head ``W_vc``
    projection kernel and passes its BF16 result here — either
    ``[local_s_q, H_Q, D_OUT]`` (``heads_first=False``) or
    ``[H_Q, local_s_q, D_OUT]`` (``heads_first=True``, avoiding an intermediate
    transpose copy before A2A packing). This function performs only the
    destination-major query-to-head A2A.
    """
    if not dist.is_initialized():
        raise RuntimeError("distributed prefill requires an initialized process group")
    rank = dist.get_rank(group)
    world_size = dist.get_world_size(group)
    if world_size not in (1, 2, 4, 8):
        raise ValueError("world_size must be 1, 2, 4, or 8")
    counts = tuple(int(value) for value in reducer_query_counts)
    if len(counts) != world_size or any(value < 0 for value in counts):
        raise ValueError("reducer_query_counts must provide one non-negative count per rank")
    if projected.dtype != torch.bfloat16 or projected.dim() != 3:
        raise ValueError("projected must be BF16 3D tensor")
    if heads_first:
        heads = projected.size(0)
        local_queries = projected.size(1)
    else:
        local_queries = projected.size(0)
        heads = projected.size(1)
    if local_queries != counts[rank]:
        raise ValueError("projected query count does not match this query-owner rank")
    if heads not in (64, 128) or heads % world_size:
        raise ValueError("Prefill requires 64 or 128 heads divisible by world_size")
    value_dim = projected.size(2)
    if value_dim <= 0:
        raise ValueError("projected value_dim must be positive")
    if world_size == 1:
        out_qhd = projected.transpose(0, 1) if heads_first else projected
        if recv_output is not None:
            recv_output.copy_(out_qhd)
            out_qhd = recv_output
        elif heads_first:
            out_qhd = out_qhd.contiguous()
        return PrefillProjectionResult(
            local_heads_output=out_qhd,
            query_to_head_bytes=0,
        )
    local_heads = heads // world_size
    # Destination-major head slices. Each destination receives query chunks in
    # source-rank order, which is global contiguous query order by construction.
    if heads_first:
        send_view = projected.reshape(
            world_size, local_heads, counts[rank], value_dim
        ).permute(0, 2, 1, 3)
    else:
        send_view = projected.view(
            counts[rank], world_size, local_heads, value_dim
        ).permute(1, 0, 2, 3)
    if send_output is not None:
        if send_output.shape != (world_size, counts[rank], local_heads, value_dim):
            raise ValueError("send_output shape mismatch")
        if counts[rank]:
            send_output.copy_(send_view)
        send = send_output
    else:
        send = send_view.contiguous()
    total_queries = sum(counts)
    recv = (
        torch.empty(
            (total_queries, local_heads, value_dim),
            dtype=torch.bfloat16,
            device=projected.device,
        )
        if recv_output is None
        else recv_output
    )
    if recv.shape != (total_queries, local_heads, value_dim):
        raise ValueError("recv_output shape mismatch")
    elements_per_query = local_heads * value_dim
    output_split_sizes = [count * elements_per_query for count in counts]
    input_split_sizes = [counts[rank] * elements_per_query] * world_size
    if all_to_all_fn is not None:
        all_to_all_fn(
            recv.view(-1),
            send.view(-1),
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
        )
    else:
        dist.all_to_all_single(
            recv.view(-1),
            send.view(-1),
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=group,
        )
    return PrefillProjectionResult(
        local_heads_output=recv,
        query_to_head_bytes=send.numel() * send.element_size(),
    )
