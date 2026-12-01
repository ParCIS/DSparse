"""Host/Indexer page pool, request lease lifecycle, and Radix block table."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import torch

from sglang.srt.layers.attention.dsa.dsa_constants import PAGE_SIZE


def dsa_owner_lengths(
    sequence_lengths: torch.Tensor, rank: int, world_size: int
) -> torch.Tensor:
    """Return one rank's round-robin token count for each request."""

    return torch.clamp(sequence_lengths + world_size - 1 - rank, min=0).div(
        world_size, rounding_mode="floor"
    )


def distributed_indexer_page_capacity(
    real_host_pages: int, world_size: int, max_running_requests: int
) -> int:
    """Pages needed for sharded Host KV plus one owner tail per request."""

    return (
        real_host_pages + world_size - 1
    ) // world_size + max_running_requests


@dataclass
class DSARequestLease:
    req_pool_idx: int
    epoch: int
    sequence_length: int
    reserved_length: int
    host_pages: torch.Tensor
    indexer_pages: torch.Tensor
    published_blocks: int = 0


@dataclass
class _PendingRelease:
    lease: DSARequestLease
    finish_event: torch.cuda.Event


@dataclass(frozen=True)
class DSAHostView:
    host_locs: torch.Tensor
    host_ready_lens: torch.Tensor
    request_epoch: torch.Tensor
    max_context: int

    @property
    def num_layers(self) -> int:
        return self.host_ready_lens.size(0)


@dataclass(frozen=True)
class DecodeCacheView:
    physical_slots: torch.Tensor
    cache_tokens: torch.Tensor
    lru_slots: torch.Tensor


class _DevicePageAllocator:
    """Fixed-capacity GPU-resident page-id stack (O(n) alloc/free, no torch.cat)."""

    def __init__(self, pages: int, device: torch.device) -> None:
        self._pages = pages
        self._device = device
        self._buf = torch.empty(pages, dtype=torch.int32, device=device)
        self._top = 0
        self.clear()

    def clear(self) -> None:
        # Store in descending order so popping from the top yields 0, 1, 2, ...
        torch.arange(
            self._pages - 1, -1, -1, dtype=torch.int32, device=self._device, out=self._buf
        )
        self._top = self._pages

    @property
    def available(self) -> int:
        return self._top

    def allocate(self, count: int) -> torch.Tensor:
        if count > self._top:
            raise RuntimeError("DSA page capacity exhausted")
        if count == 0:
            return torch.empty(0, dtype=torch.int32, device=self._device)
        new_top = self._top - count
        pages = self._buf[new_top : self._top].clone()
        self._top = new_top
        return pages

    def free(self, pages: torch.Tensor) -> None:
        n = pages.numel()
        if n == 0:
            return
        if self._top + n > self._pages:
            raise RuntimeError("DSA page double-free exceeds pool capacity")
        self._buf[self._top : self._top + n].copy_(pages.to(torch.int32))
        self._top += n


class DSAPageManager:
    """Own Host/Indexer page tables, request leases, Radix sharing, and reclamation."""

    def __init__(
        self,
        *,
        max_req_pool_slots: int,
        dummy_slots: int,
        real_host_pages: int,
        real_indexer_pages: int,
        max_context: int,
        num_layers: int,
        world_size: int,
        device: torch.device,
        decode_view: DecodeCacheView,
        lru_order: torch.Tensor,
        logical_token_capacity: int = 0,
        radix_enabled: bool = False,
    ) -> None:
        self.device = device
        self.world_size = world_size
        self.num_layers = num_layers
        self.max_context = max_context
        self.dummy_slot_begin = max_req_pool_slots
        self.total_slots = max_req_pool_slots + dummy_slots
        self.radix_enabled = radix_enabled
        self.radix_block_tokens = world_size * PAGE_SIZE
        self._decode = decode_view
        self._lru_order = lru_order

        i32 = {"dtype": torch.int32, "device": device}
        # Compact 64-token page table (int32[total_slots, ceil(max_context/64)])
        # instead of per-token int64[total_slots, max_context]: 128x smaller HBM
        # footprint (e.g. 545 MB -> 4.3 MB at 1M context) and fits inside L2.
        self.host_pages_per_slot = (max_context + PAGE_SIZE - 1) // PAGE_SIZE
        host_locs = torch.full(
            (self.total_slots, self.host_pages_per_slot),
            -1,
            **i32,
        )
        host_ready_lens = torch.zeros((num_layers, self.total_slots), **i32)
        request_epoch = torch.zeros(self.total_slots, **i32)
        self.host = DSAHostView(host_locs, host_ready_lens, request_epoch, max_context)

        self.owner_pages_per_slot = (
            (max_context + world_size - 1) // world_size + PAGE_SIZE - 1
        ) // PAGE_SIZE
        self.indexer_page_table = torch.full(
            (self.total_slots, self.owner_pages_per_slot), -1, **i32
        )

        self.radix_block_table: torch.Tensor | None = None
        if radix_enabled:
            logical_pages = (logical_token_capacity + PAGE_SIZE - 1) // PAGE_SIZE
            if logical_pages <= 0:
                raise ValueError("DSA Radix Cache requires logical KV capacity")
            self.radix_block_table = torch.full(
                (logical_pages + 1, world_size + 1), -1, **i32
            )

        self._host_pages = _DevicePageAllocator(real_host_pages, device)
        self._indexer_pages = _DevicePageAllocator(real_indexer_pages, device)

        self.host.host_locs[self.dummy_slot_begin :, 0].fill_(real_host_pages)
        self.indexer_page_table[self.dummy_slot_begin :].fill_(real_indexer_pages)
        self.host.request_epoch[self.dummy_slot_begin :].fill_(1)

        self._leases: dict[int, DSARequestLease] = {}
        self._pending_releases: deque[_PendingRelease] = deque()
        self._request_epochs = [0] * max_req_pool_slots
        self._producer_recorded = [False] * max_req_pool_slots
        self._producer_events = [torch.cuda.Event() for _ in range(max_req_pool_slots)]
        self._decode_use_event = torch.cuda.Event()
        self._decode_use_recorded = False
        self._evicted_radix_blocks = 0

    @property
    def available_host_pages(self) -> int:
        return self._host_pages.available

    @property
    def available_indexer_pages(self) -> int:
        return self._indexer_pages.available

    @property
    def evicted_radix_blocks(self) -> int:
        return self._evicted_radix_blocks

    def _stream(self, stream: torch.cuda.Stream | None) -> torch.cuda.Stream:
        return torch.cuda.current_stream(self.device) if stream is None else stream

    def admission_page_demand(
        self,
        req_pool_indices: list[int | None],
        reserved_lengths: list[int],
        prefix_locs: list[torch.Tensor] | None = None,
    ) -> tuple[int, int]:
        host_pages = 0
        indexer_pages = 0
        block_tokens = self.radix_block_tokens
        prefixes = prefix_locs or [None] * len(req_pool_indices)
        for req_pool_idx, reserved_length, prefix in zip(
            req_pool_indices, reserved_lengths, prefixes, strict=True
        ):
            lease = self._leases.get(req_pool_idx)
            prefix_blocks = len(prefix) // block_tokens if prefix is not None else 0
            host_pages += max(
                (reserved_length + PAGE_SIZE - 1) // PAGE_SIZE
                - (
                    len(lease.host_pages)
                    if lease is not None
                    else prefix_blocks * self.world_size
                ),
                0,
            )
            indexer_pages += max(
                (reserved_length + block_tokens - 1) // block_tokens
                - (len(lease.indexer_pages) if lease is not None else prefix_blocks),
                0,
            )
        return host_pages, indexer_pages

    def resolve_host_row(self, req_pool_idx: int, logical_position: int) -> int:
        """Resolve one logical token position to its Host KV row index."""

        page_id = int(
            self.host.host_locs[req_pool_idx, logical_position // PAGE_SIZE].item()
        )
        if page_id < 0:
            return -1
        return page_id * PAGE_SIZE + (logical_position % PAGE_SIZE)

    def resolve_host_rows(
        self, req_pool_idx: int, start: int, end: int, step: int = 1
    ) -> torch.Tensor:
        """Resolve logical positions ``range(start, end, step)`` to CPU int64 Host rows."""

        positions = torch.arange(start, end, step, dtype=torch.int64)
        page_ids = self.host.host_locs[
            req_pool_idx, positions.div(PAGE_SIZE, rounding_mode="floor")
        ].to(dtype=torch.int64, device="cpu")
        rows = page_ids * PAGE_SIZE + (positions % PAGE_SIZE)
        return torch.where(page_ids >= 0, rows, torch.full_like(rows, -1))

    def acquire(
        self,
        req_pool_idx: int,
        sequence_length: int,
        reserved_length: int | None = None,
        prefix_locs: torch.Tensor | None = None,
    ) -> DSARequestLease:
        self._reclaim_completed_releases()
        if not 0 < req_pool_idx < self.dummy_slot_begin:
            raise ValueError("req_pool_idx is out of range")
        if req_pool_idx in self._leases:
            raise RuntimeError("request already owns DSA Cache state")
        reserved_length = (
            sequence_length if reserved_length is None else reserved_length
        )
        if not 0 < sequence_length <= reserved_length <= self.max_context:
            raise ValueError("sequence/reserved length is out of range")
        prefix_blocks = (
            len(prefix_locs) // self.radix_block_tokens
            if prefix_locs is not None
            else 0
        )
        prefix_resources = None
        if prefix_blocks:
            block_starts = prefix_locs[
                : prefix_blocks * self.radix_block_tokens : self.radix_block_tokens
            ]
            prefix_resources = self.radix_block_table[
                block_starts.to(torch.int64).div(PAGE_SIZE, rounding_mode="floor")
            ]

        page_count = (reserved_length + PAGE_SIZE - 1) // PAGE_SIZE
        private_host_count = page_count - prefix_blocks * self.world_size
        indexer_page_count = (
            reserved_length + self.radix_block_tokens - 1
        ) // self.radix_block_tokens
        private_indexer_count = indexer_page_count - prefix_blocks
        try:
            private_host_pages = self._host_pages.allocate(private_host_count)
            pages = (
                torch.cat(
                    (
                        prefix_resources[:, : self.world_size].reshape(-1),
                        private_host_pages,
                    )
                )
                if prefix_resources is not None
                else private_host_pages
            )
            private_indexer_pages = self._indexer_pages.allocate(private_indexer_count)
            indexer_pages = (
                torch.cat((prefix_resources[:, -1], private_indexer_pages))
                if prefix_resources is not None
                else private_indexer_pages
            )
        except RuntimeError:
            if "private_host_pages" in locals():
                self._host_pages.free(private_host_pages)
            raise

        # The scheduler owns req_pool_idx reuse. A monotonically increasing
        # generation keeps Prefill publication tied to the current request.
        epoch = self._request_epochs[req_pool_idx] + 1
        self._request_epochs[req_pool_idx] = epoch
        lease = DSARequestLease(
            req_pool_idx=req_pool_idx,
            epoch=epoch,
            sequence_length=sequence_length,
            reserved_length=reserved_length,
            host_pages=pages,
            indexer_pages=indexer_pages,
            published_blocks=prefix_blocks,
        )
        self._leases[req_pool_idx] = lease
        self.host.host_locs[req_pool_idx].fill_(-1)
        self.host.host_locs[req_pool_idx, :page_count].copy_(pages)
        self.indexer_page_table[req_pool_idx].fill_(-1)
        self.indexer_page_table[req_pool_idx, :indexer_page_count].copy_(indexer_pages)
        published_length = prefix_blocks * self.radix_block_tokens
        self.host.host_ready_lens[:, req_pool_idx].fill_(published_length)
        # CUDA tensor scalar assignment dispatches a blocking host-to-device
        # copy. fill_ queues a tiny kernel on the current stream instead.
        self.host.request_epoch[req_pool_idx].fill_(epoch)
        self._decode.cache_tokens[:, req_pool_idx].fill_(-1)
        self._decode.lru_slots[:, req_pool_idx].copy_(self._lru_order)
        self._producer_recorded[req_pool_idx] = False
        return lease

    def extend(self, req_pool_idx: int, sequence_length: int) -> None:
        lease = self._leases[req_pool_idx]
        if not lease.sequence_length < sequence_length <= self.max_context:
            raise ValueError("extended sequence length is out of range")
        self._reserve(lease, sequence_length)
        lease.sequence_length = sequence_length

    def _reserve(self, lease: DSARequestLease, reserved_length: int) -> None:
        if reserved_length <= lease.reserved_length:
            return
        if reserved_length > self.max_context:
            raise ValueError("reserved length is out of range")
        required_pages = (reserved_length + PAGE_SIZE - 1) // PAGE_SIZE
        old_pages = len(lease.host_pages)
        extra = required_pages - old_pages
        if extra > 0:
            extra_host_pages = self._host_pages.allocate(extra)
            lease.host_pages = torch.cat((lease.host_pages, extra_host_pages))
            self.host.host_locs[
                lease.req_pool_idx, old_pages:required_pages
            ].copy_(extra_host_pages)
        required_indexer_pages = (
            reserved_length + self.radix_block_tokens - 1
        ) // self.radix_block_tokens
        extra_indexer = required_indexer_pages - len(lease.indexer_pages)
        if extra_indexer > 0:
            new_indexer_pages = self._indexer_pages.allocate(extra_indexer)
            old_count = len(lease.indexer_pages)
            lease.indexer_pages = torch.cat((lease.indexer_pages, new_indexer_pages))
            self.indexer_page_table[
                lease.req_pool_idx, old_count:required_indexer_pages
            ].copy_(new_indexer_pages)
        lease.reserved_length = reserved_length

    def reserve_distributed_admission(
        self,
        req_pool_indices: list[int],
        sequence_lengths: list[int],
        reserved_lengths: list[int],
        prefix_locs: list[torch.Tensor] | None = None,
    ) -> list[DSARequestLease]:
        """Claim leases and Host/Indexer pages for distributed Prefill."""

        batch = len(req_pool_indices)
        if (
            batch == 0
            or len(sequence_lengths) != batch
            or len(reserved_lengths) != batch
        ):
            raise ValueError(
                "Prefill admission requires sequence and reservation lengths"
            )
        if len(set(req_pool_indices)) != batch:
            raise ValueError("Prefill admission request slots must be unique")
        self._reclaim_completed_releases()
        for req_pool_idx, length, reserved_length in zip(
            req_pool_indices, sequence_lengths, reserved_lengths, strict=True
        ):
            if not 0 < length <= reserved_length <= self.max_context:
                raise ValueError("Prefill admission length is out of range")
        required_host_pages, required_indexer_pages = self.admission_page_demand(
            req_pool_indices, reserved_lengths, prefix_locs
        )
        if (
            required_host_pages > self.available_host_pages
            or required_indexer_pages > self.available_indexer_pages
        ):
            raise RuntimeError("DSA Cache admission capacity exhausted")

        leases = []
        prefixes = prefix_locs or [None] * batch
        for req_pool_idx, length, reserved_length, prefix in zip(
            req_pool_indices,
            sequence_lengths,
            reserved_lengths,
            prefixes,
            strict=True,
        ):
            if req_pool_idx in self._leases:
                lease = self._leases[req_pool_idx]
                if length < lease.sequence_length:
                    raise ValueError("Prefill refresh cannot shrink a DSA request")
                if length > lease.sequence_length:
                    self.extend(req_pool_idx, length)
                self._reserve(lease, reserved_length)
                lease = self._leases[req_pool_idx]
            else:
                lease = self.acquire(
                    req_pool_idx,
                    length,
                    reserved_length,
                    prefix_locs=prefix,
                )
            leases.append(lease)
        return leases

    def extend_admission_reservation(
        self,
        req_pool_indices: list[int],
        sequence_lengths: list[int],
        reserved_lengths: list[int],
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Grow existing distributed-Prefill leases without touching readiness."""

        if not req_pool_indices:
            return
        execution_stream = self._stream(stream)
        current_stream = torch.cuda.current_stream(self.device)
        if execution_stream != current_stream:
            execution_stream.wait_stream(current_stream)
        with torch.cuda.stream(execution_stream):
            for req_pool_idx, length, reserved_length in zip(
                req_pool_indices, sequence_lengths, reserved_lengths, strict=True
            ):
                lease = self._leases.get(req_pool_idx)
                if lease is None:
                    raise RuntimeError(
                        "distributed Prefill reservation extension requires an "
                        "existing lease"
                    )
                if length < lease.sequence_length:
                    raise ValueError("Prefill refresh cannot shrink a DSA request")
                if length > lease.sequence_length:
                    self.extend(req_pool_idx, length)
                self._reserve(self._leases[req_pool_idx], reserved_length)

    def mark_producer_ready(
        self,
        req_pool_idx: int,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Record producer stream completion for a distributed-Prefill request."""

        self._producer_events[req_pool_idx].record(self._stream(stream))
        self._producer_recorded[req_pool_idx] = True

    def record_decode_step_use(self, stream: torch.cuda.Stream | None = None) -> None:
        """Fence request release after the most recently launched Decode step."""

        self._decode_use_event.record(self._stream(stream))
        self._decode_use_recorded = True

    def publish_prefix(
        self,
        req_pool_idx: int,
        canonical_locs: torch.Tensor,
        prefix_length: int,
    ) -> None:
        """Transfer complete private blocks from an active lease to Radix."""

        if not self.radix_enabled:
            return
        lease = self._leases[req_pool_idx]
        new_blocks = prefix_length // self.radix_block_tokens
        old_blocks = lease.published_blocks
        if new_blocks <= old_blocks:
            return

        stream = torch.cuda.current_stream(self.device)
        if self._producer_recorded[req_pool_idx]:
            stream.wait_event(self._producer_events[req_pool_idx])
        if self._decode_use_recorded:
            stream.wait_event(self._decode_use_event)

        host_begin = old_blocks * self.world_size
        host_end = new_blocks * self.world_size
        private_resources = torch.cat(
            (
                lease.host_pages[host_begin:host_end].view(
                    new_blocks - old_blocks, self.world_size
                ),
                lease.indexer_pages[old_blocks:new_blocks].unsqueeze(1),
            ),
            dim=1,
        ).to(torch.int32)
        block_begin = old_blocks * self.radix_block_tokens
        block_end = new_blocks * self.radix_block_tokens
        block_keys = (
            canonical_locs[block_begin : block_end : self.radix_block_tokens]
            .to(torch.int64)
            .div(PAGE_SIZE, rounding_mode="floor")
        )
        cached_resources = self.radix_block_table[block_keys]
        inserted = cached_resources[:, -1] < 0
        resources = torch.where(
            inserted.unsqueeze(1), private_resources, cached_resources
        )
        # Unconditional write of merged resources avoids boolean-index GPU sync.
        self.radix_block_table[block_keys] = resources

        lease.host_pages[host_begin:host_end].copy_(
            resources[:, : self.world_size].reshape(-1)
        )
        lease.indexer_pages[old_blocks:new_blocks].copy_(resources[:, -1])
        self.host.host_locs[req_pool_idx, host_begin:host_end].copy_(
            resources[:, : self.world_size].reshape(-1)
        )
        self.indexer_page_table[req_pool_idx, old_blocks:new_blocks].copy_(
            resources[:, -1]
        )
        lease.published_blocks = new_blocks

        dup_idx = torch.nonzero(~inserted, as_tuple=False).flatten()
        if dup_idx.numel() > 0:
            duplicates = private_resources.index_select(0, dup_idx)
            # The stream waits above make these pages immediately reusable by
            # the following admission without a CPU synchronize.
            self._host_pages.free(duplicates[:, : self.world_size].reshape(-1))
            self._indexer_pages.free(duplicates[:, -1])

    def release_radix_blocks(self, logical_locs: torch.Tensor) -> None:
        """Release DSA resources paired with logical blocks evicted by Radix."""

        if not self.radix_enabled or logical_locs.numel() == 0:
            return
        block_starts = logical_locs[:: self.radix_block_tokens]
        block_keys = block_starts.to(torch.int64).div(PAGE_SIZE, rounding_mode="floor")
        resources = self.radix_block_table[block_keys]
        valid_idx = torch.nonzero(resources[:, -1] >= 0, as_tuple=False).flatten()
        if valid_idx.numel() > 0:
            valid_keys = block_keys.index_select(0, valid_idx)
            valid_resources = resources.index_select(0, valid_idx)
            self.radix_block_table.index_fill_(0, valid_keys, -1)
            self._evicted_radix_blocks += valid_idx.numel()
            stream = torch.cuda.current_stream(self.device)
            if self._decode_use_recorded:
                stream.wait_event(self._decode_use_event)
            self._host_pages.free(valid_resources[:, : self.world_size].reshape(-1))
            self._indexer_pages.free(valid_resources[:, -1])

    def _reclaim_completed_releases(self, *, force: bool = False) -> None:
        while self._pending_releases:
            pending = self._pending_releases[0]
            if force:
                pending.finish_event.synchronize()
            elif not pending.finish_event.query():
                break
            self._pending_releases.popleft()
            lease = pending.lease
            self._producer_recorded[lease.req_pool_idx] = False
            private_host_begin = lease.published_blocks * self.world_size
            self._host_pages.free(lease.host_pages[private_host_begin:])
            self._indexer_pages.free(lease.indexer_pages[lease.published_blocks :])

    def reclaim_completed_releases(self) -> None:
        self._reclaim_completed_releases()

    def reset_cache_pages(self) -> None:
        self._reclaim_completed_releases(force=True)
        self._host_pages.clear()
        self._indexer_pages.clear()
        if self.radix_block_table is not None:
            self.radix_block_table.fill_(-1)

    def release(self, req_pool_idx: int) -> None:
        lease = self._leases.pop(req_pool_idx)
        stream = torch.cuda.current_stream(self.device)
        if self._producer_recorded[req_pool_idx]:
            stream.wait_event(self._producer_events[req_pool_idx])
        if self._decode_use_recorded:
            stream.wait_event(self._decode_use_event)

        with torch.cuda.stream(stream):
            self.host.request_epoch[req_pool_idx].fill_(-lease.epoch)
            self.host.host_ready_lens[:, req_pool_idx].zero_()
            self.host.host_locs[req_pool_idx].fill_(-1)
            self.indexer_page_table[req_pool_idx].fill_(-1)
            finish_event = torch.cuda.Event()
            finish_event.record(stream)
        self._pending_releases.append(_PendingRelease(lease, finish_event))

    def release_if_present(self, req_pool_idx: int | None) -> None:
        if req_pool_idx is not None and req_pool_idx in self._leases:
            self.release(req_pool_idx)

    def close(self) -> None:
        for req_pool_idx in list(self._leases):
            self.release(req_pool_idx)
        self._reclaim_completed_releases(force=True)


__all__ = [
    "DSAPageManager",
    "DSAHostView",
    "DSARequestLease",
    "DecodeCacheView",
    "distributed_indexer_page_capacity",
    "dsa_owner_lengths",
]
