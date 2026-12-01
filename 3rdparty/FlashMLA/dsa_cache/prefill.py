"""Call-local dual-bank DSA Cache Prefill."""

from __future__ import annotations

import torch

from ._validation import require_cuda_int32
from .layout import (
    BYTES_PER_TOKEN,
    D_QK,
    D_V,
    PREFILL_ROUND_ROWS,
)
from .plans import PrefillPlan, PrefillResult
from .state import DSAHostView
from .workspace import PrefillWorkspace


def _default_ops():
    """FlashMLA provider for standalone use; serving injects torch.ops."""

    from flash_mla import cuda

    return cuda


def _validate_prefill_problem(
    host: DSAHostView,
    workspace: PrefillWorkspace,
    logical_topk: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    request_indices: torch.Tensor,
    expected_epochs: torch.Tensor,
    kv_lens: torch.Tensor,
    *,
    max_seqlen_q: int,
    max_seqlen_k: int,
    layer_id: int,
    fresh_kv: torch.Tensor | None,
) -> tuple[int, int, int, torch.Tensor]:
    n = request_indices.numel()
    total = logical_topk.size(0)
    rounds = (max_seqlen_q + PREFILL_ROUND_ROWS - 1) // PREFILL_ROUND_ROWS
    if not 0 < n <= workspace.max_active_requests:
        raise ValueError("Prefill active-request count exceeds workspace")
    if not 0 < total <= workspace.max_q_rows or not 0 < rounds <= workspace.max_rounds:
        raise ValueError("Prefill shape exceeds workspace")
    if logical_topk.shape != (total, 1, workspace.topk):
        raise ValueError("logical_topk shape does not match workspace topk")
    if (
        logical_topk.dtype != torch.int32
        or not logical_topk.is_cuda
        or not logical_topk.is_contiguous()
    ):
        raise ValueError("logical_topk must be contiguous CUDA int32")
    device = logical_topk.device
    if host.host_locs.device != device or workspace.banks.device != device:
        raise ValueError("Host view, workspace, and topk must use one CUDA device")
    if host.max_context != workspace.max_context:
        raise ValueError("Prefill workspace max_context does not match Host view")
    if not 0 < max_seqlen_k <= workspace.max_context:
        raise ValueError("max_seqlen_k must fit the Prefill workspace")
    require_cuda_int32(cu_seqlens_q, (n + 1,), "cu_seqlens_q")
    for tensor, name in (
        (request_indices, "request_indices"),
        (expected_epochs, "expected_epochs"),
        (kv_lens, "kv_lens"),
    ):
        require_cuda_int32(tensor, (n,), name)
    if any(
        tensor.device != device
        for tensor in (cu_seqlens_q, request_indices, expected_epochs, kv_lens)
    ):
        raise ValueError("Prefill metadata must use the same CUDA device as topk")
    if not 0 <= layer_id < host.num_layers:
        raise ValueError("layer_id out of range")
    resolved_fresh = workspace.empty_fresh_kv if fresh_kv is None else fresh_kv
    if (
        resolved_fresh.dtype != torch.uint8
        or not resolved_fresh.is_cuda
        or not resolved_fresh.is_contiguous()
        or resolved_fresh.ndim != 2
        or resolved_fresh.size(1) != BYTES_PER_TOKEN
        or resolved_fresh.device != device
    ):
        raise ValueError(
            f"fresh_kv must be contiguous CUDA uint8 [rows, {BYTES_PER_TOKEN}]"
        )
    return n, total, rounds, resolved_fresh


def _validate_prefill_outputs(
    q: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    total_q_rows: int,
) -> None:
    if q.ndim != 4 or q.shape[:2] != (total_q_rows, 1) or q.size(3) != D_QK:
        raise ValueError("q must be [total_q, 1, heads, 576]")
    q_heads = q.size(2)
    if q_heads not in (64, 128):
        raise ValueError("Prefill requires 64 or 128 query heads")
    if out.shape != (total_q_rows, 1, q_heads, D_V):
        raise ValueError("out must be [total_q, 1, heads, 512]")
    if lse.shape != (total_q_rows, 1, q_heads):
        raise ValueError("lse must be [total_q, 1, heads]")


@torch.inference_mode()
def _run_dsa_cache_prefill_planner(
    host: DSAHostView,
    workspace: PrefillWorkspace,
    logical_topk: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    request_indices: torch.Tensor,
    expected_epochs: torch.Tensor,
    kv_lens: torch.Tensor,
    *,
    max_seqlen_q: int,
    max_seqlen_k: int,
    layer_id: int,
    fresh_kv: torch.Tensor | None = None,
    ops=None,
) -> PrefillPlan:
    """Test/benchmark-only Planner; production callers use dsa_cache_prefill."""

    n, total, rounds, resolved_fresh = _validate_prefill_problem(
        host,
        workspace,
        logical_topk,
        cu_seqlens_q,
        request_indices,
        expected_epochs,
        kv_lens,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        layer_id=layer_id,
        fresh_kv=fresh_kv,
    )
    physical = workspace.physical_remap[:total]
    ops = _default_ops() if ops is None else ops
    ops._run_dsa_cache_prefill_planner(
        logical_topk,
        cu_seqlens_q,
        request_indices,
        expected_epochs,
        kv_lens,
        host.host_ready_lens,
        host.request_epoch,
        workspace.bank_token_to_slot[:n],
        workspace.bank_slot_to_token[:n],
        workspace.working_tokens[:n],
        workspace.missing_tokens[:n],
        workspace.lru_scratch[:n],
        workspace.chunk_bits,
        workspace.desired_bits,
        workspace.request_round_offsets_view(n, rounds),
        workspace.request_round_counts[:n],
        workspace.actual_rounds,
        workspace.kv_prepare_descriptors[: total * workspace.topk],
        workspace.round_kv_prepare_counts[:rounds],
        workspace.execution_round_offsets[: rounds + 1],
        workspace.execution_row_ids[:total],
        physical,
        workspace.compact_remap_scratch[:total],
        workspace.phase_state,
        workspace.status[:n],
        max_seqlen_k,
        rounds,
        layer_id,
    )
    return PrefillPlan(
        physical_indices=physical,
        execution_round_offsets=workspace.execution_round_offsets[: rounds + 1],
        execution_row_ids=workspace.execution_row_ids[:total],
        actual_rounds=workspace.actual_rounds,
        kv_prepare_descriptors=workspace.kv_prepare_descriptors[: total * workspace.topk],
        round_kv_prepare_counts=workspace.round_kv_prepare_counts[:rounds],
        status=workspace.status[:n],
        host=host,
        workspace=workspace,
        request_indices=request_indices,
        layer_id=layer_id,
        fresh_kv=resolved_fresh,
        workspace_generation=workspace._next_plan_generation(),
    )


@torch.inference_mode()
def _run_dsa_cache_prefill_executor(
    plan: PrefillPlan,
    q: torch.Tensor,
    host_pool: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    *,
    softmax_scale: float | None = None,
    ops=None,
) -> PrefillResult:
    """Test/benchmark-only Executor; production callers use dsa_cache_prefill."""

    plan.raise_if_stale()
    _validate_prefill_outputs(q, out, lse, plan.total_q_rows)
    workspace = plan.workspace
    n = plan.request_indices.numel()
    ops = _default_ops() if ops is None else ops
    ops._run_dsa_cache_prefill_executor(
        q,
        plan.physical_indices,
        host_pool,
        workspace.banks_view(n),
        plan.fresh_kv,
        plan.host.host_locs,
        plan.request_indices,
        plan.execution_round_offsets,
        plan.execution_row_ids,
        plan.actual_rounds,
        plan.kv_prepare_descriptors,
        plan.round_kv_prepare_counts,
        workspace.phase_state,
        out,
        lse,
        plan.status,
        D_QK**-0.5 if softmax_scale is None else softmax_scale,
    )
    return PrefillResult(out, lse, plan.status)


@torch.inference_mode()
def dsa_cache_prefill(
    host: DSAHostView,
    workspace: PrefillWorkspace,
    logical_topk: torch.Tensor,
    q: torch.Tensor,
    host_pool: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    request_indices: torch.Tensor,
    expected_epochs: torch.Tensor,
    kv_lens: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    *,
    max_seqlen_q: int,
    max_seqlen_k: int,
    layer_id: int,
    fresh_kv: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    reuse_plan: bool = False,
    ops=None,
) -> PrefillResult:
    """Run the production Planner -> Executor path with preallocated outputs."""

    n, total, rounds, resolved_fresh = _validate_prefill_problem(
        host,
        workspace,
        logical_topk,
        cu_seqlens_q,
        request_indices,
        expected_epochs,
        kv_lens,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        layer_id=layer_id,
        fresh_kv=fresh_kv,
    )
    _validate_prefill_outputs(q, out, lse, total)
    status = workspace.status[:n]
    if not reuse_plan:
        workspace._next_plan_generation()
    ops = _default_ops() if ops is None else ops
    ops.dsa_cache_prefill(
        q,
        logical_topk,
        host_pool,
        workspace.banks_view(n),
        resolved_fresh,
        host.host_locs,
        host.host_ready_lens,
        host.request_epoch,
        cu_seqlens_q,
        request_indices,
        expected_epochs,
        kv_lens,
        workspace.bank_token_to_slot[:n],
        workspace.bank_slot_to_token[:n],
        workspace.working_tokens[:n],
        workspace.missing_tokens[:n],
        workspace.lru_scratch[:n],
        workspace.chunk_bits,
        workspace.desired_bits,
        workspace.request_round_offsets_view(n, rounds),
        workspace.request_round_counts[:n],
        workspace.actual_rounds,
        workspace.kv_prepare_descriptors[: total * workspace.topk],
        workspace.round_kv_prepare_counts[:rounds],
        workspace.execution_round_offsets[: rounds + 1],
        workspace.execution_row_ids[:total],
        workspace.physical_remap[:total],
        workspace.compact_remap_scratch[:total],
        workspace.phase_state,
        out,
        lse,
        status,
        max_seqlen_k,
        rounds,
        layer_id,
        D_QK**-0.5 if softmax_scale is None else softmax_scale,
        reuse_plan,
    )
    return PrefillResult(out, lse, status)


__all__ = ["dsa_cache_prefill"]
