"""Batched FreshKV staging and Host-readiness publication."""

from __future__ import annotations

import torch

from ._validation import require_cuda_int32
from .layout import BYTES_PER_TOKEN
from .state import DSAHostView


def _default_ops():
    """FlashMLA provider for standalone use; serving injects torch.ops."""

    from flash_mla import cuda

    return cuda


def _require_batch_vector(
    value: torch.Tensor, size: int, name: str, device: torch.device
) -> None:
    require_cuda_int32(value, (size,), name)
    if value.device != device:
        raise ValueError(f"{name} must use the Host-view CUDA device")


@torch.inference_mode()
def stage_fresh_kv_to_host_batch(
    host: DSAHostView,
    fresh_kv: torch.Tensor,
    host_pool: torch.Tensor,
    status: torch.Tensor,
    request_indices: torch.Tensor,
    expected_epochs: torch.Tensor,
    prefix_lens: torch.Tensor,
    final_kv_lens: torch.Tensor,
    local_cu_seqlens_q: torch.Tensor,
    local_request_indices: torch.Tensor,
    local_expected_epochs: torch.Tensor,
    local_fragment_kv_lens: torch.Tensor,
    *,
    layer_id: int,
    ops=None,
) -> None:
    """Validate one batch and stage this rank's disjoint FreshKV fragments.

    This operation never advances ``host_ready_lens``. Distributed callers
    must globally reduce ``status`` after staging and then call
    :func:`publish_host_ready_batch` on every rank.
    """

    device = host.host_locs.device
    if (
        fresh_kv.dtype != torch.uint8
        or not fresh_kv.is_cuda
        or not fresh_kv.is_contiguous()
        or fresh_kv.ndim != 2
        or fresh_kv.size(1) != BYTES_PER_TOKEN
        or fresh_kv.device != device
    ):
        raise ValueError(
            f"fresh_kv must be contiguous CUDA uint8 [local_q, {BYTES_PER_TOKEN}]"
        )
    if (
        status.dtype != torch.int32
        or not status.is_cuda
        or not status.is_contiguous()
        or status.shape != (1,)
        or status.device != device
    ):
        raise ValueError("status must be contiguous CUDA int32 [1]")
    batch = request_indices.numel()
    if batch <= 0:
        raise ValueError("Host transaction batch must be non-empty")
    for value, name in (
        (request_indices, "request_indices"),
        (expected_epochs, "expected_epochs"),
        (prefix_lens, "prefix_lens"),
        (final_kv_lens, "final_kv_lens"),
    ):
        _require_batch_vector(value, batch, name, device)
    local_n = local_request_indices.numel()
    for value, name in (
        (local_request_indices, "local_request_indices"),
        (local_expected_epochs, "local_expected_epochs"),
        (local_fragment_kv_lens, "local_fragment_kv_lens"),
    ):
        _require_batch_vector(value, local_n, name, device)
    require_cuda_int32(
        local_cu_seqlens_q, (local_n + 1,), "local_cu_seqlens_q"
    )
    if local_cu_seqlens_q.device != device:
        raise ValueError("local_cu_seqlens_q must use the Host-view CUDA device")
    if not 0 <= layer_id < host.num_layers:
        raise ValueError("layer_id out of range")

    status.zero_()
    ops = _default_ops() if ops is None else ops
    ops.dsa_cache_stage_fresh_to_host_batch(
        fresh_kv,
        host_pool,
        host.host_locs,
        host.host_ready_lens,
        host.request_epoch,
        request_indices,
        expected_epochs,
        prefix_lens,
        final_kv_lens,
        local_cu_seqlens_q,
        local_request_indices,
        local_expected_epochs,
        local_fragment_kv_lens,
        status,
        layer_id,
    )


@torch.inference_mode()
def publish_host_ready_batch(
    host: DSAHostView,
    status: torch.Tensor,
    request_indices: torch.Tensor,
    final_kv_lens: torch.Tensor,
    *,
    layer_id: int,
    ops=None,
) -> None:
    """Publish a validated batch after all ranks have completed Host staging."""

    device = host.host_locs.device
    batch = request_indices.numel()
    _require_batch_vector(request_indices, batch, "request_indices", device)
    _require_batch_vector(final_kv_lens, batch, "final_kv_lens", device)
    if (
        status.dtype != torch.int32
        or not status.is_cuda
        or not status.is_contiguous()
        or status.shape != (1,)
        or status.device != device
    ):
        raise ValueError("status must be contiguous CUDA int32 [1]")
    if not 0 <= layer_id < host.num_layers:
        raise ValueError("layer_id out of range")
    ops = _default_ops() if ops is None else ops
    ops.dsa_cache_publish_host_ready_batch(
        host.host_ready_lens,
        request_indices,
        final_kv_lens,
        status,
        layer_id,
    )


__all__ = ["publish_host_ready_batch", "stage_fresh_kv_to_host_batch"]
