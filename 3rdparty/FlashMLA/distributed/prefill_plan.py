"""Query-owned distributed Prefill planning (op-free)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist

from dsa_cache.layout import (
    D_V,
    PREFILL_ROUND_ROWS,
    TOPK,
)
from dsa_cache.workspace import PrefillWorkspace

from .dli.plan import (
    DLIPlan,
    PrefillDLIWorkspace,
    _pack_i32_to_device,
    build_dli_plan,
)


_MAX_LOCAL_QUERY_ROWS = 8_192


def _require_cpu_i32_1d(value: torch.Tensor, name: str) -> None:
    if (
        value.device.type != "cpu"
        or value.dtype != torch.int32
        or value.ndim != 1
        or not value.is_contiguous()
    ):
        raise ValueError(f"{name} must be contiguous CPU int32 [batch]")


@dataclass(frozen=True)
class _PrefillBatchMetadata:
    sequence_lengths: np.ndarray
    prefix_lens: np.ndarray
    extend_lens: np.ndarray
    final_kv_lens: np.ndarray
    local_request_ordinals: np.ndarray
    local_cu_seqlens_q: np.ndarray
    local_fragment_kv_lens: np.ndarray


def _build_prefill_batch_metadata(
    prefix_lens: np.ndarray,
    extend_lens: np.ndarray,
    *,
    query_offset: int,
    local_query_count: int,
    max_context: int,
) -> _PrefillBatchMetadata:
    """Build request-major metadata without touching CUDA or collectives."""
    prefix = np.asarray(prefix_lens, dtype=np.int64)
    extend = np.asarray(extend_lens, dtype=np.int64)
    if prefix.ndim != 1 or extend.ndim != 1 or prefix.shape != extend.shape:
        raise ValueError("prefix_lens and extend_lens must be equally sized vectors")
    if prefix.size == 0:
        raise ValueError("Prefill batch must contain at least one request")
    if np.any(prefix < 0) or np.any(extend <= 0):
        raise ValueError("prefix lengths must be non-negative and extend lengths positive")
    final = prefix + extend
    if max_context <= 0 or np.any(final > max_context):
        raise ValueError("Prefill request length exceeds max_context")

    request_begins = np.zeros(prefix.size, dtype=np.int64)
    if prefix.size > 1:
        np.cumsum(extend[:-1], out=request_begins[1:])
    total_queries = int(extend.sum())
    if (
        query_offset < 0
        or local_query_count < 0
        or query_offset + local_query_count > total_queries
    ):
        raise ValueError("local query interval is outside the flattened batch")

    query_rows = np.arange(total_queries, dtype=np.int64)
    request_ordinals = np.repeat(np.arange(prefix.size, dtype=np.int64), extend)
    sequence_lengths = (
        prefix[request_ordinals]
        + query_rows
        - request_begins[request_ordinals]
        + 1
    )

    owner_begin = query_offset
    owner_end = query_offset + local_query_count
    request_ends = request_begins + extend
    fragment_begins = np.maximum(request_begins, owner_begin)
    fragment_ends = np.minimum(request_ends, owner_end)
    active = fragment_begins < fragment_ends
    local_request_ordinals = np.flatnonzero(active).astype(np.int32)
    local_lengths = (fragment_ends[active] - fragment_begins[active]).astype(np.int32)
    local_cu = np.zeros(local_lengths.size + 1, dtype=np.int32)
    if local_lengths.size:
        np.cumsum(local_lengths, out=local_cu[1:])
    local_fragment_kv_lens = (
        prefix[active] + fragment_ends[active] - request_begins[active]
    ).astype(np.int32)

    return _PrefillBatchMetadata(
        sequence_lengths=np.ascontiguousarray(sequence_lengths, dtype=np.int32),
        prefix_lens=np.ascontiguousarray(prefix, dtype=np.int32),
        extend_lens=np.ascontiguousarray(extend, dtype=np.int32),
        final_kv_lens=np.ascontiguousarray(final, dtype=np.int32),
        local_request_ordinals=local_request_ordinals,
        local_cu_seqlens_q=local_cu,
        local_fragment_kv_lens=np.ascontiguousarray(
            local_fragment_kv_lens, dtype=np.int32
        ),
    )


@dataclass(frozen=True)
class DistributedPrefillPlan:
    """Immutable request-major layout shared by DLI, Host staging and MLA."""

    dli: DLIPlan | None
    world_size: int
    q_heads: int
    v_head_dim: int
    query_owner_counts: tuple[int, ...]
    query_owner_offset: int
    query_owner_count: int
    sequence_lengths_cpu: torch.Tensor
    prefix_lens: torch.Tensor
    extend_lens: torch.Tensor
    final_kv_lens: torch.Tensor
    request_indices: torch.Tensor
    expected_epochs: torch.Tensor
    local_cu_seqlens_q: torch.Tensor
    local_request_indices: torch.Tensor
    local_expected_epochs: torch.Tensor
    local_fragment_kv_lens: torch.Tensor
    local_max_seqlen_q: int
    local_max_seqlen_k: int
    max_context: int

    @property
    def global_query_count(self) -> int:
        return int(self.sequence_lengths_cpu.numel())

    @property
    def local_query_offset(self) -> int:
        return self.query_owner_offset

    @property
    def local_query_count(self) -> int:
        return self.query_owner_count

    @property
    def local_request_count(self) -> int:
        return self.local_request_indices.numel()


@dataclass
class DistributedPrefillWorkspace:
    """Preallocated buffers for one fixed distributed Prefill plan."""

    dli: PrefillDLIWorkspace | None
    cache: PrefillWorkspace
    host_status: torch.Tensor
    owner_topk: torch.Tensor
    owner_out: torch.Tensor
    owner_lse: torch.Tensor
    recv_output: torch.Tensor | None

    @classmethod
    def allocate(
        cls,
        plan: DistributedPrefillPlan,
        device: torch.device,
        *,
        include_dli: bool = True,
    ) -> "DistributedPrefillWorkspace":
        target = torch.device(device)
        if include_dli and plan.dli is None:
            raise ValueError("plan was built without DLI metadata")
        local_q = plan.local_query_count
        local_requests = plan.local_request_count
        max_q = max(1, local_q)
        max_request_q = max(1, plan.local_max_seqlen_q)
        max_rounds = max(
            1, (max_request_q + PREFILL_ROUND_ROWS - 1) // PREFILL_ROUND_ROWS
        )
        return cls(
            dli=(
                PrefillDLIWorkspace.allocate(plan.dli, target)
                if include_dli and plan.dli is not None
                else None
            ),
            cache=PrefillWorkspace.allocate(
                device=target,
                max_context=plan.max_context,
                max_active_requests=max(1, local_requests),
                max_q_rows=max_q,
                max_rounds=max_rounds,
            ),
            host_status=torch.empty(1, dtype=torch.int32, device=target),
            owner_topk=torch.empty(
                (local_q, 1, TOPK), dtype=torch.int32, device=target
            ),
            owner_out=torch.empty(
                (local_q, 1, plan.q_heads, D_V), dtype=torch.bfloat16, device=target
            ),
            owner_lse=torch.empty(
                (local_q, 1, plan.q_heads), dtype=torch.float32, device=target
            ),
            recv_output=(
                None
                if plan.world_size == 1
                else torch.empty(
                    (
                        plan.global_query_count,
                        plan.q_heads // plan.world_size,
                        plan.v_head_dim,
                    ),
                    dtype=torch.bfloat16,
                    device=target,
                )
            ),
        )


def build_distributed_prefill_plan(
    prefix_lens_cpu: torch.Tensor,
    extend_lens_cpu: torch.Tensor,
    request_indices: torch.Tensor,
    expected_epochs: torch.Tensor,
    *,
    q_heads: int,
    v_head_dim: int,
    max_context: int,
    device: torch.device,
    group: Optional[dist.ProcessGroup] = None,
    include_dli: bool = True,
    request_indices_cpu: Optional[torch.Tensor] = None,
    world_size: Optional[int] = None,
    rank: Optional[int] = None,
) -> DistributedPrefillPlan:
    """Build one contiguous query-owner plan for a ragged Prefill batch."""
    if q_heads not in (64, 128):
        raise ValueError("distributed Prefill requires 64 or 128 query heads")
    if v_head_dim <= 0:
        raise ValueError("distributed Prefill value head dim must be positive")
    _require_cpu_i32_1d(prefix_lens_cpu, "prefix_lens_cpu")
    _require_cpu_i32_1d(extend_lens_cpu, "extend_lens_cpu")
    if prefix_lens_cpu.shape != extend_lens_cpu.shape:
        raise ValueError("prefix_lens_cpu and extend_lens_cpu must have one shape")
    batch = prefix_lens_cpu.numel()
    target = torch.device(device)
    for value, name in (
        (request_indices, "request_indices"),
        (expected_epochs, "expected_epochs"),
    ):
        if (
            value.dtype != torch.int32
            or not value.is_cuda
            or not value.is_contiguous()
            or value.shape != (batch,)
            or value.device != target
        ):
            raise ValueError(f"{name} must be contiguous CUDA int32 [batch]")
    if request_indices_cpu is not None and request_indices_cpu.numel() == batch:
        if len(set(request_indices_cpu.tolist())) != batch:
            raise ValueError("request_indices must be unique within a Prefill batch")
    elif torch.unique(request_indices).numel() != batch:
        raise ValueError("request_indices must be unique within a Prefill batch")

    prefix_np = prefix_lens_cpu.numpy().astype(np.int64, copy=False)
    extend_np = extend_lens_cpu.numpy().astype(np.int64, copy=False)
    if batch == 0:
        raise ValueError("Prefill batch must contain at least one request")
    if np.any(prefix_np < 0) or np.any(extend_np <= 0):
        raise ValueError("prefix lengths must be non-negative and extend lengths positive")
    if world_size is None:
        world_size = dist.get_world_size(group)
    if rank is None:
        rank = 0 if world_size == 1 else dist.get_rank(group)
    if world_size not in (1, 2, 4, 8):
        raise ValueError("distributed Prefill requires world size 1, 2, 4, or 8")
    if q_heads % world_size:
        raise ValueError("query heads must be divisible by world size")
    total_queries = int(extend_np.sum())
    base, remainder = divmod(total_queries, world_size)
    owner_counts = tuple(
        base + int(owner < remainder) for owner in range(world_size)
    )
    owner_offset = sum(owner_counts[:rank])
    owner_count = owner_counts[rank]
    if owner_count > _MAX_LOCAL_QUERY_ROWS:
        raise ValueError(
            "distributed Prefill supports at most 8K query rows per rank"
        )
    metadata = _build_prefill_batch_metadata(
        prefix_np,
        extend_np,
        query_offset=owner_offset,
        local_query_count=owner_count,
        max_context=max_context,
    )
    sequence_lengths_cpu = torch.from_numpy(metadata.sequence_lengths)
    dli_plan = (
        build_dli_plan(sequence_lengths_cpu, target, group) if include_dli else None
    )
    (
        prefix_lens_dev,
        extend_lens_dev,
        final_kv_lens_dev,
        local_cu_seqlens_q_dev,
        local_fragment_kv_lens_dev,
        active_i32_dev,
    ) = _pack_i32_to_device(
        [
            metadata.prefix_lens,
            metadata.extend_lens,
            metadata.final_kv_lens,
            metadata.local_cu_seqlens_q,
            metadata.local_fragment_kv_lens,
            metadata.local_request_ordinals,
        ],
        target,
    )
    active = active_i32_dev.to(torch.int64)

    return DistributedPrefillPlan(
        dli=dli_plan,
        world_size=world_size,
        q_heads=q_heads,
        v_head_dim=v_head_dim,
        query_owner_counts=owner_counts,
        query_owner_offset=owner_offset,
        query_owner_count=owner_count,
        sequence_lengths_cpu=sequence_lengths_cpu,
        prefix_lens=prefix_lens_dev,
        extend_lens=extend_lens_dev,
        final_kv_lens=final_kv_lens_dev,
        request_indices=request_indices,
        expected_epochs=expected_epochs,
        local_cu_seqlens_q=local_cu_seqlens_q_dev,
        local_request_indices=request_indices.index_select(0, active),
        local_expected_epochs=expected_epochs.index_select(0, active),
        local_fragment_kv_lens=local_fragment_kv_lens_dev,
        local_max_seqlen_q=(
            int(np.diff(metadata.local_cu_seqlens_q).max())
            if metadata.local_request_ordinals.size
            else 0
        ),
        local_max_seqlen_k=(
            int(metadata.local_fragment_kv_lens.max())
            if metadata.local_request_ordinals.size
            else 0
        ),
        max_context=max_context,
    )
