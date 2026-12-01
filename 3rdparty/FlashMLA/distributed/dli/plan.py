"""Op-free DLI planning: dataclasses and build_dli_plan."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist

from dsa_cache.layout import TOPK

DLI_TOPK = TOPK
DLI_WORLD_SIZES = (1, 2, 4, 8)
DLI_INVALID_SCORE_BITS = -0x800000


@dataclass(frozen=True)
class CandidatePlan:
    send_offsets: torch.Tensor
    candidate_lengths: torch.Tensor
    input_split_sizes: tuple[int, ...]
    output_split_sizes: tuple[int, ...]
    recv_offsets: torch.Tensor
    query_source_offsets: torch.Tensor
    query_candidate_lengths: torch.Tensor
    total_send: int
    total_recv: int


@dataclass(frozen=True)
class DLIPlan:
    rank: int
    world_size: int
    num_queries: int
    reducer_query_counts: tuple[int, ...]
    reducer_query_offset: int
    local_token_counts: torch.Tensor
    local_score_starts: torch.Tensor
    candidates: CandidatePlan

    @property
    def local_reducer_queries(self) -> int:
        return self.reducer_query_counts[self.rank]

    @property
    def partition_width(self) -> int:
        return DLI_TOPK // self.world_size


@dataclass
class PrefillDLIWorkspace:
    """Candidate-only workspace for exact Prefill TopK reduction."""

    send_candidates: torch.Tensor
    recv_candidates: torch.Tensor

    @classmethod
    def allocate(cls, plan: DLIPlan, device: torch.device) -> "PrefillDLIWorkspace":
        send_candidates = torch.empty(
            (plan.candidates.total_send, 2), dtype=torch.int32, device=device
        )
        return cls(
            send_candidates=send_candidates,
            recv_candidates=(
                send_candidates
                if plan.world_size == 1
                else torch.empty(
                    (plan.candidates.total_recv, 2),
                    dtype=torch.int32,
                    device=device,
                )
            ),
        )


def _rank_and_world(
    group: Optional[dist.ProcessGroup],
) -> tuple[int, int]:
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("DLI requires an initialized torch.distributed group")
    rank = dist.get_rank(group)
    world_size = dist.get_world_size(group)
    if world_size not in DLI_WORLD_SIZES:
        raise ValueError(
            f"world_size must be one of {DLI_WORLD_SIZES}, got {world_size}"
        )
    return rank, world_size


def _pack_i32_to_device(
    arrays: list[np.ndarray], device: torch.device
) -> list[torch.Tensor]:
    """Transfer multiple int32 numpy arrays in one pinned async H2D copy."""
    shapes = [arr.shape for arr in arrays]
    sizes = [int(arr.size) for arr in arrays]
    total = sum(sizes)
    if total == 0:
        return [torch.empty(shape, dtype=torch.int32, device=device) for shape in shapes]
    use_pin = device.type == "cuda"
    packed_cpu = torch.empty(total, dtype=torch.int32, pin_memory=use_pin)
    packed_np = packed_cpu.numpy()
    offset = 0
    for arr, size in zip(arrays, sizes):
        if size:
            packed_np[offset : offset + size] = arr.reshape(-1)
            offset += size
    packed_dev = packed_cpu.to(device, non_blocking=use_pin)
    views: list[torch.Tensor] = []
    offset = 0
    for shape, size in zip(shapes, sizes):
        views.append(packed_dev[offset : offset + size].view(shape))
        offset += size
    return views


def _query_shards(num_queries: int, world_size: int) -> tuple[int, ...]:
    base, remainder = divmod(num_queries, world_size)
    return tuple(base + int(rank < remainder) for rank in range(world_size))


def build_dli_plan(
    sequence_lengths_cpu: torch.Tensor,
    device: torch.device,
    group: Optional[dist.ProcessGroup] = None,
    *,
    query_request_ids_cpu: torch.Tensor | None = None,
    request_final_lengths_cpu: torch.Tensor | None = None,
) -> DLIPlan:
    rank, world_size = _rank_and_world(group)
    if (
        sequence_lengths_cpu.device.type != "cpu"
        or sequence_lengths_cpu.dtype != torch.int32
        or sequence_lengths_cpu.dim() != 1
        or not sequence_lengths_cpu.is_contiguous()
    ):
        raise ValueError(
            "sequence_lengths_cpu must be contiguous CPU int32 [num_queries]"
        )
    if bool(torch.any(sequence_lengths_cpu < 0)):
        raise ValueError("sequence lengths must be non-negative")
    lengths = sequence_lengths_cpu.numpy().astype(np.int64, copy=False)
    num_queries = int(lengths.size)
    multi_request = (
        query_request_ids_cpu is not None or request_final_lengths_cpu is not None
    )
    if multi_request:
        if query_request_ids_cpu is None or request_final_lengths_cpu is None:
            raise ValueError("request ids and final lengths must be provided together")
        for name, tensor in (
            ("query_request_ids_cpu", query_request_ids_cpu),
            ("request_final_lengths_cpu", request_final_lengths_cpu),
        ):
            if (
                tensor.device.type != "cpu"
                or tensor.dtype != torch.int32
                or tensor.dim() != 1
                or not tensor.is_contiguous()
            ):
                raise ValueError(f"{name} must be contiguous CPU int32")
        if query_request_ids_cpu.numel() != num_queries:
            raise ValueError("one request id is required for every query")
        request_ids = query_request_ids_cpu.numpy().astype(np.int64, copy=False)
        final_lengths = request_final_lengths_cpu.numpy().astype(np.int64, copy=False)
        if final_lengths.size == 0 or bool(np.any(final_lengths < 0)):
            raise ValueError("request final lengths must be non-negative")
        if bool(np.any(request_ids < 0)) or bool(
            np.any(request_ids >= final_lengths.size)
        ):
            raise ValueError("query request id is out of range")
        if bool(np.any(lengths > final_lengths[request_ids])):
            raise ValueError("query length exceeds its request final length")
    else:
        request_ids = np.zeros(num_queries, dtype=np.int64)
        final_lengths = np.asarray([int(lengths.max(initial=0))], dtype=np.int64)
    reducer_counts = _query_shards(num_queries, world_size)
    reducer_offsets = np.zeros(world_size + 1, dtype=np.int64)
    np.cumsum(reducer_counts, out=reducer_offsets[1:])
    query_offset = int(reducer_offsets[rank])
    local_reducer_queries = reducer_counts[rank]

    ranks = np.arange(world_size, dtype=np.int64)[:, None]
    counts_by_rank = (
        np.maximum(lengths[None, :] + world_size - 1 - ranks, 0) // world_size
    )
    candidates_by_rank = np.minimum(counts_by_rank, DLI_TOPK).astype(np.int32)
    local_counts = counts_by_rank[rank].astype(np.int32)
    local_candidate_lengths = candidates_by_rank[rank]
    send_offsets = (np.arange(num_queries, dtype=np.int64) * DLI_TOPK).astype(np.int32)
    input_splits = tuple(count * DLI_TOPK for count in reducer_counts)
    output_splits = (local_reducer_queries * DLI_TOPK,) * world_size
    recv_lengths = np.ascontiguousarray(
        candidates_by_rank[:, query_offset : query_offset + local_reducer_queries]
    )
    recv_offsets = (
        np.arange(world_size * local_reducer_queries, dtype=np.int64).reshape(
            world_size, local_reducer_queries
        )
        * DLI_TOPK
    ).astype(np.int32)
    query_source_offsets = np.zeros_like(recv_lengths)
    if world_size > 1 and local_reducer_queries:
        np.cumsum(recv_lengths[:-1], axis=0, out=query_source_offsets[1:])
    query_candidate_lengths = recv_lengths.sum(axis=0, dtype=np.int32)
    request_local_counts = (
        np.maximum(final_lengths + world_size - 1 - rank, 0) // world_size
    )
    request_offsets = np.zeros(final_lengths.size + 1, dtype=np.int64)
    np.cumsum(request_local_counts, out=request_offsets[1:])
    local_score_starts = request_offsets[request_ids].astype(np.int32)
    (
        local_token_counts_dev,
        local_score_starts_dev,
        send_offsets_dev,
        candidate_lengths_dev,
        recv_offsets_dev,
        query_source_offsets_dev,
        query_candidate_lengths_dev,
    ) = _pack_i32_to_device(
        [
            local_counts,
            local_score_starts,
            send_offsets,
            local_candidate_lengths,
            recv_offsets,
            query_source_offsets,
            query_candidate_lengths,
        ],
        device,
    )
    return DLIPlan(
        rank=rank,
        world_size=world_size,
        num_queries=num_queries,
        reducer_query_counts=reducer_counts,
        reducer_query_offset=query_offset,
        local_token_counts=local_token_counts_dev,
        local_score_starts=local_score_starts_dev,
        candidates=CandidatePlan(
            send_offsets=send_offsets_dev,
            candidate_lengths=candidate_lengths_dev,
            input_split_sizes=input_splits,
            output_split_sizes=output_splits,
            recv_offsets=recv_offsets_dev,
            query_source_offsets=query_source_offsets_dev,
            query_candidate_lengths=query_candidate_lengths_dev,
            total_send=num_queries * DLI_TOPK,
            total_recv=local_reducer_queries * world_size * DLI_TOPK,
        ),
    )
