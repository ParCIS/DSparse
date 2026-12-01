"""Non-owning Host and Decode cache tensor views."""

from __future__ import annotations

import dataclasses

import torch

from ._validation import require_cuda_int32
from .layout import DECODE_CACHE_CAPACITY, MAX_CONTEXT, PAGE_SIZE


@dataclasses.dataclass
class DSAHostView:
    """Node-shared Host-KV mapping and request generation state."""

    host_locs: torch.Tensor
    host_ready_lens: torch.Tensor
    request_epoch: torch.Tensor
    max_context: int

    def __post_init__(self) -> None:
        if (
            self.host_locs.dtype not in (torch.int32, torch.int64)
            or not self.host_locs.is_cuda
            or not self.host_locs.is_contiguous()
            or self.host_locs.ndim != 2
        ):
            raise ValueError(
                "host_locs must be contiguous CUDA int32 [requests, pages] or int64 [requests, context]"
            )
        requests = self.host_locs.size(0)
        required_cols = (
            (self.max_context + PAGE_SIZE - 1) // PAGE_SIZE
            if self.host_locs.dtype == torch.int32
            else self.max_context
        )
        if not 0 < self.max_context <= MAX_CONTEXT or self.host_locs.size(1) < required_cols:
            raise ValueError(
                f"max_context must be in [1, {MAX_CONTEXT}] and fit host_locs"
            )
        layers = self.host_ready_lens.size(0) if self.host_ready_lens.ndim == 2 else -1
        require_cuda_int32(self.host_ready_lens, (layers, requests), "host_ready_lens")
        require_cuda_int32(self.request_epoch, (requests,), "request_epoch")
        if self.host_ready_lens.device != self.host_locs.device or self.request_epoch.device != self.host_locs.device:
            raise ValueError("Host-view tensors must use one CUDA device")

    @property
    def num_layers(self) -> int:
        return self.host_ready_lens.size(0)

    @property
    def max_requests(self) -> int:
        return self.host_locs.size(0)


@dataclasses.dataclass
class DecodeCacheView:
    """Persistent DSA Cache Decode state.

    ``physical_slots[:, -1]`` is the step-local newest-token slot.  It is not
    represented in ``cache_tokens`` or ``lru_slots`` and therefore does not
    consume persistent cache capacity.
    """

    cache_tokens: torch.Tensor
    lru_slots: torch.Tensor
    physical_slots: torch.Tensor

    def __post_init__(self) -> None:
        layers = self.cache_tokens.size(0) if self.cache_tokens.ndim == 3 else -1
        requests = self.cache_tokens.size(1) if self.cache_tokens.ndim == 3 else -1
        capacity = self.cache_tokens.size(2) if self.cache_tokens.ndim == 3 else -1
        if capacity <= 0 or capacity % PAGE_SIZE:
            raise ValueError(f"Decode capacity must be a positive multiple of {PAGE_SIZE}")
        require_cuda_int32(
            self.cache_tokens, (layers, requests, capacity), "cache_tokens"
        )
        if (
            self.lru_slots.dtype != torch.int16
            or not self.lru_slots.is_cuda
            or not self.lru_slots.is_contiguous()
            or tuple(self.lru_slots.shape) != (layers, requests, capacity)
        ):
            raise ValueError(
                "lru_slots must be contiguous CUDA int16 [layers, requests, capacity]"
            )
        require_cuda_int32(
            self.physical_slots,
            (requests, capacity + 1),
            "physical_slots",
        )
        if any(
            tensor.device != self.cache_tokens.device
            for tensor in (self.lru_slots, self.physical_slots)
        ):
            raise ValueError("Decode cache tensors must use one CUDA device")

    @property
    def num_layers(self) -> int:
        return self.cache_tokens.size(0)

    @property
    def max_requests(self) -> int:
        return self.cache_tokens.size(1)

    @property
    def capacity(self) -> int:
        return self.cache_tokens.size(2)

    @staticmethod
    def required_capacity(world_size: int) -> int:
        if world_size not in (1, 2, 4, 8):
            raise ValueError("world_size must be 1, 2, 4, or 8")
        return DECODE_CACHE_CAPACITY // world_size


__all__ = ["DSAHostView", "DecodeCacheView"]
