"""DSA Cache distributed Prefill admission and Host-offload lifecycle.

Distributed Prefill reserves Host/Indexer page leases before batch launch,
stages Host KV and owner Indexer K inside the forward pass, and publishes
each request independently as soon as its final chunk completes — with zero
FIFO group blocking and zero per-tick Gloo collectives.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.common import maybe_cache_unfinished_req, release_kv_cache

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.layers.attention.dsa.dsa_cache_coordinator import (
        DSACacheCoordinator,
    )
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
    from sglang.srt.mem_cache.dsa_cache_memory_pool import (
        DSACacheTokenToKVPoolAllocator,
    )
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool


@dataclass(eq=False)
class _PendingReq:
    """Per-request chunk progress during distributed Prefill admission."""

    req: Req
    staged_through: int = 0
    final_len: int | None = None
    logical_locs: torch.Tensor | None = None
    cancelled: bool = False
    finish_after_publish: bool = False
    # Overlap may queue multiple distributed-Prefill chunks before their
    # results are processed. A cancelled request keeps its lease until all
    # queued chunks have completed.
    inflight_chunks: int = 0


@dataclass
class _ReadyReq:
    req: Req
    logical_locs: torch.Tensor


@dataclass
class _PrefillCapacityBudget:
    host_pages: int = 0
    indexer_pages: int = 0


class PostfillOffloadAdmission:
    """Manage lease reservation, Radix eviction, and completion for distributed Prefill."""

    def __init__(
        self,
        *,
        coordinator: DSACacheCoordinator,
        req_to_token_pool: ReqToTokenPool,
        token_allocator: DSACacheTokenToKVPoolAllocator,
        producer_stream: torch.cuda.Stream,
        tree_cache: BasePrefixCache | None = None,
    ) -> None:
        self.coordinator = coordinator
        self.req_to_token_pool = req_to_token_pool
        self.token_allocator = token_allocator
        self.producer_stream = producer_stream
        self.tree_cache = tree_cache
        self._ready: deque[_ReadyReq] = deque()
        self._tracked: dict[int, _PendingReq] = {}
        self._min_logical_free_tokens: int | None = None
        self._min_host_free_pages: int | None = None
        self._min_indexer_free_pages: int | None = None
        self._evicted_radix_blocks = 0

    # ------------------------------------------------------------------
    # Chunk hooks (called from Scheduler / BatchResultProcessor)
    # ------------------------------------------------------------------

    def on_distributed_prefill_launch(self, reqs: list[Req]) -> None:
        """Reserve or extend distributed leases before batch launch."""

        if not reqs:
            return
        self._sample_logical_free()
        new_reqs = [req for req in reqs if req.req_pool_idx not in self._tracked]
        known = [req for req in reqs if req.req_pool_idx in self._tracked]
        if new_reqs:
            self._reserve_distributed(new_reqs)
        if known:
            sequence_lengths = [req.fill_len for req in known]
            reserved_lengths = [self._reserved_length(req) for req in known]
            self.coordinator.extend_admission_reservation(
                [req.req_pool_idx for req in known],
                sequence_lengths,
                reserved_lengths,
                None,
            )
        for req in reqs:
            self._tracked[req.req_pool_idx].inflight_chunks += 1

    def on_prefill_chunks(self, chunk_reqs: list[tuple[Req, bool]]) -> None:
        """Report a prefill batch result: ``(req, is_final_chunk)`` pairs."""

        if not chunk_reqs:
            return
        self._sample_logical_free()
        for req, _final in chunk_reqs:
            if (
                getattr(req, "dsa_cache_admission_pending", False)
                and req.req_pool_idx not in self._tracked
            ):
                raise RuntimeError(
                    "DSA Cache request reported a chunk while not tracked"
                )

        new_reqs = [
            req for req, _final in chunk_reqs if req.req_pool_idx not in self._tracked
        ]
        if new_reqs:
            self._reserve_distributed(new_reqs)

        entries_to_check: list[_PendingReq] = []
        for req, final in chunk_reqs:
            entry = self._tracked[req.req_pool_idx]
            entry.inflight_chunks = max(entry.inflight_chunks - 1, 0)
            if final and entry.final_len is None:
                entry.final_len = req.fill_len
            if not entry.cancelled and req.fill_len > entry.staged_through:
                self._advance_chunk_progress(entry)
            entries_to_check.append(entry)
        for entry in entries_to_check:
            self._try_complete_entry(entry)

    def on_prefill_finished(self, req: Req) -> bool:
        """Take over a request that finished during prefill (e.g. ``max_new_tokens=1``)."""

        entry = self._tracked.get(req.req_pool_idx)
        if entry is None:
            return bool(getattr(req, "dsa_cache_release_owned", False))
        if not entry.cancelled:
            self._sample_logical_free()
            entry.final_len = req.fill_len
            if req.fill_len > entry.staged_through:
                self._advance_chunk_progress(entry)
            entry.finish_after_publish = True
        entry.inflight_chunks = max(entry.inflight_chunks - 1, 0)
        self._try_complete_entry(entry)
        return True

    def on_prefill_result_seen(self, req: Req) -> None:
        """Mark an aborted-in-flight request's chunk result as landed."""

        entry = self._tracked.get(req.req_pool_idx)
        if entry is not None:
            entry.inflight_chunks = max(entry.inflight_chunks - 1, 0)
            self._try_complete_entry(entry)

    def _advance_chunk_progress(self, entry: _PendingReq) -> None:
        entry.staged_through = entry.req.fill_len
        if (
            entry.final_len is not None
            and entry.staged_through >= entry.final_len
            and entry.logical_locs is None
        ):
            entry.logical_locs = self.req_to_token_pool.req_to_token[
                entry.req.req_pool_idx, : entry.req.fill_len
            ].clone()

    def _reserve_distributed(self, reqs: list[Req]) -> None:
        """Reserve leases per request for distributed Prefill."""

        sequence_lengths = [req.fill_len for req in reqs]
        reserved_lengths = [self._reserved_length(req) for req in reqs]
        req_pool_indices = [req.req_pool_idx for req in reqs]
        if any(index is None for index in req_pool_indices):
            raise RuntimeError("DSA Cache admission requires allocated request slots")
        prefix_locs = self._prefix_locs(reqs)
        self._evict_for_admission(req_pool_indices, reserved_lengths, prefix_locs)
        self.coordinator.reserve_distributed_admission(
            req_pool_indices,
            sequence_lengths,
            reserved_lengths,
            prefix_locs=prefix_locs,
        )
        self._sample_page_free()
        radix_enabled = getattr(self.coordinator, "radix_enabled", False)
        for req in reqs:
            entry = _PendingReq(
                req=req,
                staged_through=req.cache_protected_len if radix_enabled else 0,
            )
            self._tracked[req.req_pool_idx] = entry
            req.dsa_cache_admission_pending = True
            req.dsa_cache_release_owned = True

    def _try_complete_entry(self, entry: _PendingReq) -> None:
        """Immediately finalize a single distributed-Prefill request when ready."""

        if entry.inflight_chunks > 0:
            return
        if not (
            entry.cancelled
            or entry.finish_after_publish
            or (entry.final_len is not None and entry.staged_through >= entry.final_len)
        ):
            return
        req = entry.req
        if self._tracked.pop(req.req_pool_idx, None) is None:
            return
        logical_locs = self._entry_release_locs(entry)
        if entry.cancelled:
            self._release_request(req, logical_locs)
            return
        self._sample_logical_free()
        self.coordinator.mark_producer_ready(req.req_pool_idx, self.producer_stream)
        if entry.finish_after_publish:
            if self.tree_cache is None:
                self._release_request(req, logical_locs)
            else:
                req_pool_idx = req.req_pool_idx
                inserted = self.publish_finished_prefix(req)
                release_kv_cache(req, self.tree_cache, is_insert=not inserted)
                self.coordinator.release_if_present(req_pool_idx)
                req.dsa_cache_admission_pending = False
            return
        self.publish_ready_prefix(req)
        req.dsa_cache_admission_pending = False
        self._ready.append(_ReadyReq(req, logical_locs))
        logger.debug(
            "DSA Cache distributed admission ready: req_pool_idx=%d, "
            "host_free=%d, indexer_free=%d, evicted_radix_blocks=%d",
            req.req_pool_idx,
            self.coordinator.available_host_pages,
            self.coordinator.available_indexer_pages,
            getattr(
                self.coordinator,
                "evicted_radix_blocks",
                self._evicted_radix_blocks,
            ),
        )

    def _sample_logical_free(self) -> None:
        logical_free = self.token_allocator.available_size()
        if self._min_logical_free_tokens is None:
            self._min_logical_free_tokens = logical_free
        else:
            self._min_logical_free_tokens = min(
                self._min_logical_free_tokens, logical_free
            )

    def _prefix_locs(self, reqs: list[Req]) -> list[torch.Tensor] | None:
        if not getattr(self.coordinator, "radix_enabled", False):
            return None
        return [req.prefix_indices[: req.cache_protected_len] for req in reqs]

    def _reserved_length(self, req: Req) -> int:
        remaining_new = max(
            req.sampling_params.max_new_tokens - len(req.output_ids), 0
        )
        return min(
            len(req.origin_input_ids) + len(req.output_ids) + remaining_new,
            self.coordinator.max_context,
        )

    def new_prefill_budget(self) -> _PrefillCapacityBudget:
        self.coordinator.reclaim_completed_releases()
        return _PrefillCapacityBudget()

    def can_schedule_prefill(
        self, req: Req, budget: _PrefillCapacityBudget
    ) -> bool:
        prefix_locs = self._prefix_locs([req])
        host_pages, indexer_pages = self.coordinator.admission_page_demand(
            [None], [self._reserved_length(req)], prefix_locs
        )
        required_host_pages = budget.host_pages + host_pages
        required_indexer_pages = budget.indexer_pages + indexer_pages
        if self.tree_cache is not None and not self.tree_cache.disable:
            self.tree_cache.inc_lock_ref(req.last_node)
            try:
                self._evict_page_deficit(
                    required_host_pages, required_indexer_pages
                )
            finally:
                self.tree_cache.dec_lock_ref(req.last_node)
        if (
            required_host_pages > self.coordinator.available_host_pages
            or required_indexer_pages > self.coordinator.available_indexer_pages
        ):
            return False
        budget.host_pages = required_host_pages
        budget.indexer_pages = required_indexer_pages
        return True

    def _evict_for_admission(
        self,
        req_pool_indices: list[int],
        reserved_lengths: list[int],
        prefix_locs: list[torch.Tensor] | None,
    ) -> None:
        if self.tree_cache is None or self.tree_cache.disable:
            return
        host_pages, indexer_pages = self.coordinator.admission_page_demand(
            req_pool_indices, reserved_lengths, prefix_locs
        )
        self._evict_page_deficit(host_pages, indexer_pages)

    def _evict_page_deficit(self, host_pages: int, indexer_pages: int) -> None:
        if self.tree_cache is None or self.tree_cache.disable:
            return
        self.coordinator.reclaim_completed_releases()
        missing_host_blocks = max(host_pages - self.coordinator.available_host_pages, 0)
        missing_host_blocks = (
            missing_host_blocks + self.coordinator.world_size - 1
        ) // self.coordinator.world_size
        missing_indexer_blocks = max(
            indexer_pages - self.coordinator.available_indexer_pages, 0
        )
        blocks = max(missing_host_blocks, missing_indexer_blocks)
        if blocks:
            result = self.tree_cache.evict(
                EvictParams(num_tokens=blocks * self.coordinator.radix_block_tokens)
            )
            self._evicted_radix_blocks += (
                result.num_tokens_evicted // self.coordinator.radix_block_tokens
            )
            self.coordinator.reclaim_completed_releases()

    def _sample_page_free(self) -> None:
        host_free = self.coordinator.available_host_pages
        indexer_free = self.coordinator.available_indexer_pages
        self._min_host_free_pages = (
            host_free
            if self._min_host_free_pages is None
            else min(self._min_host_free_pages, host_free)
        )
        self._min_indexer_free_pages = (
            indexer_free
            if self._min_indexer_free_pages is None
            else min(self._min_indexer_free_pages, indexer_free)
        )

    # ------------------------------------------------------------------
    # Readiness & Radix publication
    # ------------------------------------------------------------------

    def _entry_release_locs(self, entry: _PendingReq) -> torch.Tensor:
        if entry.logical_locs is not None:
            return entry.logical_locs
        length = entry.req.fill_len
        return self.req_to_token_pool.req_to_token[
            entry.req.req_pool_idx, :length
        ].clone()

    def _release_request(self, req: Req, logical_locs: torch.Tensor) -> None:
        req_pool_idx = req.req_pool_idx
        if self.tree_cache is not None:
            release_kv_cache(req, self.tree_cache, is_insert=False)
        else:
            self.token_allocator.free(logical_locs)
            if req.req_pool_idx is not None:
                self.req_to_token_pool.free(req)
        self.coordinator.release_if_present(req_pool_idx)
        req.dsa_cache_admission_pending = False

    def publish_ready_prefix(self, req: Req, *, chunked: bool = False) -> None:
        if self.tree_cache is None:
            return
        maybe_cache_unfinished_req(req, self.tree_cache, chunked=chunked)
        if self.tree_cache.disable:
            return
        prefix_length = req.cache_protected_len
        canonical_locs = self.req_to_token_pool.req_to_token[
            req.req_pool_idx, :prefix_length
        ]
        self.coordinator.publish_prefix(req.req_pool_idx, canonical_locs, prefix_length)

    def publish_finished_prefix(self, req: Req) -> bool:
        """Atomically insert and publish every complete committed Radix block."""

        if (
            self.tree_cache is None
            or self.tree_cache.disable
            or getattr(self.tree_cache, "disable_finished_insert", False)
        ):
            return False
        final_ids = req.origin_input_ids + req.output_ids
        req.full_untruncated_fill_ids = final_ids
        req.fill_len = min(req._cache_commit_len(), len(final_ids))
        self.publish_ready_prefix(req)
        return True

    def _drain_ready(self) -> list[Req]:
        ready = [item.req for item in self._ready]
        self._ready.clear()
        return ready

    def poll_ready(self) -> list[Req]:
        return self._drain_ready()

    def abort(self, req: Req) -> bool:
        entry = self._tracked.get(req.req_pool_idx)
        if entry is not None:
            if entry.cancelled:
                return False
            entry.cancelled = True
            self._try_complete_entry(entry)
            return True
        for item in self._ready:
            if item.req is req:
                self._ready.remove(item)
                self._release_request(item.req, item.logical_locs)
                return True
        return False

    def has_pending(self) -> bool:
        return bool(self._tracked or self._ready)

    def pending_reqs(self) -> list[Req]:
        return [
            entry.req for entry in self._tracked.values() if not entry.cancelled
        ] + [item.req for item in self._ready]

    def close(self) -> None:
        for entry in list(self._tracked.values()):
            self._tracked.pop(entry.req.req_pool_idx, None)
            self._release_request(entry.req, self._entry_release_locs(entry))
        while self._ready:
            item = self._ready.popleft()
            self._release_request(item.req, item.logical_locs)


__all__ = ["PostfillOffloadAdmission"]
