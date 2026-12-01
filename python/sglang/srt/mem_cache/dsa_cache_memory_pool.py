"""Logical KV slot allocator for the DSA Cache distributed Prefill/Decode path."""

from __future__ import annotations

from typing import Callable

import torch

from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.allocator import (
    BaseTokenToKVPoolAllocator,
    PagedTokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
from sglang.srt.utils.common import get_num_new_pages


class DSACacheTokenToKVPool(DSATokenToKVPool):
    """Minimal dummy device KV pool routing any translated write to page 0.

    Distributed Prefill stages fresh KV directly to Host in-flight and stores
    owner Indexer K into the coordinator's owner cache, so the SGLang device
    pool only needs a single dummy page.
    """

    def translate_loc_to_device(self, loc: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(loc, dtype=torch.int64)

    def set_kv_buffer(
        self,
        layer: RadixAttention,
        loc: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
    ) -> None:
        super().set_kv_buffer(
            layer, self.translate_loc_to_device(loc), cache_k, cache_v
        )

    def set_mla_kv_buffer(
        self,
        layer: RadixAttention,
        loc: torch.Tensor,
        cache_k_nope: torch.Tensor,
        cache_k_rope: torch.Tensor,
    ) -> None:
        super().set_mla_kv_buffer(
            layer,
            self.translate_loc_to_device(loc),
            cache_k_nope,
            cache_k_rope,
        )

    def get_mla_kv_buffer(
        self,
        layer: RadixAttention,
        loc: torch.Tensor,
        dst_dtype: torch.dtype | None = None,
    ):
        return super().get_mla_kv_buffer(
            layer, self.translate_loc_to_device(loc), dst_dtype
        )


class DSACacheTokenToKVPoolAllocator(BaseTokenToKVPoolAllocator):
    """Allocate stable Host-backed logical KV pages with Radix eviction hook."""

    def __init__(
        self,
        size: int,
        logical_size: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device | str,
        kvcache: DSACacheTokenToKVPool,
        need_sort: bool,
    ) -> None:
        if logical_size < page_size:
            raise ValueError(
                "DSA Cache logical KV capacity must be at least one page"
            )
        if logical_size % page_size:
            raise ValueError("DSA Cache logical KV capacity must be page aligned")

        self._kvcache = kvcache
        self._size_logical = logical_size
        self.page_size = page_size
        self.dtype = dtype
        self.device = torch.device(device)
        self.need_sort = need_sort
        self.logical_allocator = PagedTokenToKVPoolAllocator(
            logical_size, page_size, dtype, device, kvcache, need_sort
        )
        self.is_not_in_free_group = True
        self.free_group: list[torch.Tensor] = []
        self._radix_block_releaser: Callable[[torch.Tensor], None] | None = None

    def bind_radix_block_releaser(
        self, releaser: Callable[[torch.Tensor], None]
    ) -> None:
        self._radix_block_releaser = releaser

    @property
    def size(self) -> int:
        return self._size_logical

    @property
    def size_full(self) -> int:
        return self._size_logical

    @property
    def free_pages(self):
        return self.logical_allocator.free_pages

    @property
    def release_pages(self):
        return self.logical_allocator.release_pages

    def get_kvcache(self) -> DSACacheTokenToKVPool:
        return self._kvcache

    def available_size(self) -> int:
        return self.logical_allocator.available_size()

    def clear(self) -> None:
        self.logical_allocator.clear()
        self.is_not_in_free_group = True
        self.free_group = []

    def alloc(self, need_size: int):
        raise NotImplementedError(
            "DSA Cache allocator requires paged alloc_extend or alloc_decode"
        )

    def alloc_extend(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
    ):
        num_new_pages = get_num_new_pages(
            seq_lens=seq_lens_cpu,
            page_size=self.page_size,
            prefix_lens=prefix_lens_cpu,
        )
        if num_new_pages * self.page_size > self.logical_allocator.available_size():
            return None
        return self.logical_allocator.alloc_extend(
            prefix_lens,
            prefix_lens_cpu,
            seq_lens,
            seq_lens_cpu,
            last_loc,
            extend_num_tokens,
            num_new_pages=num_new_pages,
        )

    def alloc_decode(
        self,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
    ):
        return self.logical_allocator.alloc_decode(seq_lens, seq_lens_cpu, last_loc)

    def translate_loc_to_device(self, logical_locs: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(logical_locs, dtype=torch.int64)

    def free_group_begin(self) -> None:
        self.is_not_in_free_group = False
        self.free_group = []

    def free_group_end(self) -> None:
        self.is_not_in_free_group = True
        if self.free_group:
            self.free(torch.cat(self.free_group))

    def free(self, free_index: torch.Tensor) -> None:
        if free_index.numel() == 0:
            return
        if not self.is_not_in_free_group:
            self.free_group.append(free_index)
            return
        if self._radix_block_releaser is not None:
            self._radix_block_releaser(free_index)
        self.logical_allocator.free(free_index)

    def backup_state(self):
        return self.logical_allocator.backup_state()

    def restore_state(self, state) -> None:
        self.logical_allocator.restore_state(state)
