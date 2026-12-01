from __future__ import annotations

import heapq
import logging
import sys
import time
from array import array
from typing import TYPE_CHECKING, List, Optional, Set

import torch

from sglang.srt.mem_cache.base_prefix_cache import (
    DecLockRefParams,
    DecLockRefResult,
    EvictParams,
    EvictResult,
    IncLockRefResult,
    InsertParams,
    InsertResult,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.mem_cache.hisparse_memory_pool import HiSparseTokenToKVPoolAllocator
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey, TreeNode
from sglang.srt.mem_cache.utils import split_node_hash_value

if TYPE_CHECKING:
    from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams

logger = logging.getLogger(__name__)


class HiSparseTreeNode(TreeNode):
    """Radix tree node for HiSparse co-located multi-turn prefix caching.

    Every non-root node owns:
      - ``value``: logical indices in ``logical_attn_allocator`` (GPU Indexer K).
      - ``host_value``: host indices in ``mem_pool_host`` (Host MLA Attention KV).
      - ``hisparse_hbm_resident``: whether ``full_to_hisparse_device_index_mapping[value]``
        currently maps to valid physical HBM MLA KV pages in ``hisparse_attn_allocator``.
      - ``prefill_lock_ref``: number of active requests in extend prefill or staging
        requiring full HBM MLA KV residency on this node.

    Invariants:
      - ``len(key) == len(value) == len(host_value)`` (all page-aligned).
      - ``prefill_lock_ref <= lock_ref``.
      - A node is HBM-evictable iff ``hisparse_hbm_resident and prefill_lock_ref == 0``.
        Evicting HBM MLA KV leaves the node, its ``value``, and its ``host_value`` intact.
    """

    def __init__(self, id: Optional[int] = None, priority: int = 0):
        super().__init__(id=id, priority=priority)
        self.hisparse_hbm_resident: bool = False
        self.prefill_lock_ref: int = 0


class HiSparseRadixCache(RadixCache):
    """Radix prefix cache for co-located PD HiSparse serving.

    Unifies the host MLA KV pool owned by ``HiSparseCoordinator`` with SGLang's
    RadixCache so multi-turn sessions reuse both GPU Indexer K and Host MLA KV
    across turns, while lazily retaining HBM MLA KV when space permits and
    evicting unlocked HBM MLA KV first under memory pressure.
    """

    def __init__(
        self,
        params: CacheInitParams,
        hisparse_coordinator: HiSparseCoordinator,
    ):
        assert isinstance(
            params.token_to_kv_pool_allocator, HiSparseTokenToKVPoolAllocator
        ), "HiSparseRadixCache requires HiSparseTokenToKVPoolAllocator"
        self.hisparse_coordinator = hisparse_coordinator
        self.mem_pool_host = hisparse_coordinator.mem_pool_host
        self.mem_pool_device = hisparse_coordinator.mem_pool_device
        self.allocator: HiSparseTokenToKVPoolAllocator = (
            params.token_to_kv_pool_allocator
        )
        self.hbm_evictable_nodes: Set[HiSparseTreeNode] = set()
        self.hbm_evictable_size_: int = 0
        super().__init__(params=params)
        self.hisparse_coordinator.attach_radix_cache(self)

    def reset(self):
        self.root_node = HiSparseTreeNode(priority=-sys.maxsize)
        self.root_node.key = RadixKey(token_ids=array("q"), extra_key=None)
        self.root_node.value = []
        self.root_node.host_value = []
        self.root_node.lock_ref = 1
        self.root_node.prefill_lock_ref = 1
        self.root_node.hisparse_hbm_resident = False
        self.root_node.hash_value = []
        self.evictable_size_ = 0
        self.protected_size_ = 0
        self.evictable_leaves.clear()
        self.hbm_evictable_nodes.clear()
        self.hbm_evictable_size_ = 0
        self._empty_match_result = MatchResult(
            device_indices=torch.empty(
                (0,),
                dtype=torch.int64,
                device=self.device,
            ),
            last_device_node=self.root_node,
            last_host_node=self.root_node,
            best_match_node=self.root_node,
        )
        self._record_all_cleared_event()

    # ------------------------------------------------------------------
    # HBM residency & prefill lock tracking
    # ------------------------------------------------------------------

    def _update_hbm_evictable(self, node: HiSparseTreeNode) -> None:
        if node is self.root_node:
            return
        should_be = node.hisparse_hbm_resident and node.prefill_lock_ref == 0
        in_set = node in self.hbm_evictable_nodes
        if should_be and not in_set:
            self.hbm_evictable_nodes.add(node)
            self.hbm_evictable_size_ += len(node.key)
        elif not should_be and in_set:
            self.hbm_evictable_nodes.remove(node)
            self.hbm_evictable_size_ -= len(node.key)

    def hbm_evictable_size(self) -> int:
        return self.hbm_evictable_size_

    def inc_prefill_lock_ref(self, node: Optional[HiSparseTreeNode]) -> None:
        if self.disable or node is None:
            return
        while node is not self.root_node:
            node.prefill_lock_ref += 1
            self._update_hbm_evictable(node)
            node = node.parent

    def dec_prefill_lock_ref(self, node: Optional[HiSparseTreeNode]) -> None:
        if self.disable or node is None:
            return
        while node is not self.root_node:
            assert (
                node.prefill_lock_ref > 0
            ), f"prefill_lock_ref underflow on node {node.id}"
            node.prefill_lock_ref -= 1
            self._update_hbm_evictable(node)
            node = node.parent

    def acquire_prefill_lock(self, req: Req, node: Optional[HiSparseTreeNode]) -> None:
        if self.disable or node is None or node is self.root_node:
            req.hisparse_prefill_lock_node = None
            return
        if req.hisparse_prefill_lock_node is not None:
            self.release_prefill_lock(req)
        self.inc_prefill_lock_ref(node)
        req.hisparse_prefill_lock_node = node

    def release_prefill_lock(self, req: Req) -> None:
        locked_node = getattr(req, "hisparse_prefill_lock_node", None)
        if locked_node is not None:
            self.dec_prefill_lock_ref(locked_node)
            req.hisparse_prefill_lock_node = None

    def get_hbm_miss_len(self, node: Optional[HiSparseTreeNode]) -> int:
        """Total prefix tokens along node -> root whose MLA KV is not in HBM."""
        if self.disable or node is None:
            return 0
        miss = 0
        cur = node
        while cur is not self.root_node:
            if not cur.hisparse_hbm_resident:
                miss += len(cur.key)
            cur = cur.parent
        return miss

    def get_hbm_lock_delta(self, node: Optional[HiSparseTreeNode]) -> int:
        """Tokens along node -> root that will leave hbm_evictable_size when prefill-locked."""
        if self.disable or node is None:
            return 0
        delta = 0
        cur = node
        while cur is not self.root_node:
            if cur.hisparse_hbm_resident and cur.prefill_lock_ref == 0:
                delta += len(cur.key)
            cur = cur.parent
        return delta

    def get_prefix_host_indices(self, node: Optional[HiSparseTreeNode]) -> torch.Tensor:
        """Collect host MLA KV indices along root -> node in sequence order."""
        if self.disable or node is None or node is self.root_node:
            return torch.empty((0,), dtype=torch.int64, device=self.device)
        chunks: List[torch.Tensor] = []
        cur = node
        while cur is not self.root_node:
            chunks.append(cur.host_value)
            cur = cur.parent
        chunks.reverse()
        return torch.cat(chunks)

    def ensure_prefix_hbm_resident(self, req: Req) -> int:
        """Pin matched prefix in HBM and H2D reload any HBM-evicted prefix nodes.

        Called when ``req`` is admitted for extend prefill (``req.last_node``
        must already hold ``lock_ref``). Returns the number of tokens reloaded
        from host memory to HBM.
        """
        node = req.last_node
        if self.disable or node is None or node is self.root_node:
            req.hisparse_host_backed_len = 0
            req.hisparse_prefill_lock_node = None
            return 0

        self.acquire_prefill_lock(req, node)

        missing_nodes: List[HiSparseTreeNode] = []
        cur = node
        while cur is not self.root_node:
            if not cur.hisparse_hbm_resident:
                missing_nodes.append(cur)
            cur = cur.parent

        total_reloaded = 0
        if missing_nodes:
            missing_nodes.reverse()
            total_reloaded = sum(len(n.value) for n in missing_nodes)

            avail = self.allocator.hisparse_attn_allocator.available_size()
            if avail < total_reloaded:
                self.evict_hbm_kv(total_reloaded - avail)

            logical_locs = torch.cat([n.value for n in missing_nodes])
            host_locs = torch.cat([n.host_value for n in missing_nodes])

            dev_locs = self.allocator.alloc_hisparse_pages(logical_locs)
            if dev_locs is None:
                # Fallback: try full tree eviction before giving up.
                self.evict(EvictParams(num_tokens=total_reloaded))
                dev_locs = self.allocator.alloc_hisparse_pages(logical_locs)
            if dev_locs is None:
                self.release_prefill_lock(req)
                raise RuntimeError(
                    f"HiSparseRadixCache: failed to allocate {total_reloaded} HBM "
                    f"tokens for prefix H2D reload "
                    f"(hisparse_avail={self.allocator.hisparse_attn_allocator.available_size()}, "
                    f"hbm_evictable={self.hbm_evictable_size_})"
                )

            # Ensure any in-flight decode backup to host has completed before reading host pool.
            self.hisparse_coordinator.wait_for_pending_backup()
            self.mem_pool_host.load_to_device_all_layer(
                self.mem_pool_device,
                host_locs,
                dev_locs,
                io_backend="kernel",
            )
            producer_stream = self.hisparse_coordinator.decode_producer_stream
            if producer_stream is not None:
                producer_stream.wait_stream(torch.cuda.current_stream())
            for n in missing_nodes:
                n.hisparse_hbm_resident = True
                # prefill_lock_ref > 0 so n stays out of hbm_evictable_nodes.
                self._update_hbm_evictable(n)

        req.hisparse_host_backed_len = len(req.prefix_indices)
        return total_reloaded

    # ------------------------------------------------------------------
    # Eviction (2-tier: HBM MLA KV first, then logical + host leaves)
    # ------------------------------------------------------------------

    def evict_hbm_kv(self, num_tokens: int) -> int:
        """Evict physical HBM MLA KV from nodes with prefill_lock_ref == 0.

        Nodes stay in the radix tree with their GPU Indexer K (``value``) and
        Host MLA KV (``host_value``) intact.
        """
        if self.disable or num_tokens <= 0 or not self.hbm_evictable_nodes:
            return 0

        eviction_heap = [
            (self.eviction_strategy.get_priority(n), n)
            for n in self.hbm_evictable_nodes
        ]
        heapq.heapify(eviction_heap)

        num_evicted = 0
        while num_evicted < num_tokens and eviction_heap:
            _priority, x = heapq.heappop(eviction_heap)
            if not x.hisparse_hbm_resident or x.prefill_lock_ref > 0:
                continue
            self.allocator.free_hisparse(x.value)
            x.hisparse_hbm_resident = False
            self._update_hbm_evictable(x)
            num_evicted += len(x.value)

        return num_evicted

    def evict_host_and_logical(self, num_tokens: int) -> int:
        """Evict unlocked radix tree leaves, freeing logical, host, and any HBM slots."""
        if self.disable or num_tokens <= 0 or not self.evictable_leaves:
            return 0

        start_time = time.perf_counter()
        eviction_heap = [
            (self.eviction_strategy.get_priority(node), node)
            for node in self.evictable_leaves
        ]
        heapq.heapify(eviction_heap)

        num_evicted = 0
        while num_evicted < num_tokens and eviction_heap:
            _priority, x = heapq.heappop(eviction_heap)
            if x.lock_ref > 0:
                continue

            if x.hisparse_hbm_resident:
                self.allocator.free_hisparse(x.value)
                x.hisparse_hbm_resident = False
                self._update_hbm_evictable(x)
            self.allocator.free_logical(x.value)
            self.mem_pool_host.free(x.host_value)
            num_evicted += len(x.value)
            self._delete_leaf(x)

            if len(x.parent.children) == 0 and x.parent.lock_ref == 0:
                new_priority = self.eviction_strategy.get_priority(x.parent)
                heapq.heappush(eviction_heap, (new_priority, x.parent))

            self._record_remove_event(x)

        self.update_eviction_metrics(num_evicted, start_time)
        return num_evicted

    def evict(self, params: EvictParams) -> EvictResult:
        if self.disable:
            return EvictResult()

        num_tokens = params.num_tokens
        total_evicted = 0

        # Tier 1: Reclaim physical HBM MLA KV without dropping host prefix cache.
        hisparse_avail = self.allocator.hisparse_attn_allocator.available_size()
        if hisparse_avail < num_tokens:
            total_evicted += self.evict_hbm_kv(num_tokens - hisparse_avail)

        # Tier 2: If logical (GPU Indexer K) or host MLA KV pool is short, evict leaves.
        logical_avail = self.allocator.logical_attn_allocator.available_size()
        host_avail = self.mem_pool_host.available_size()
        need_logical_or_host = max(
            0, num_tokens - logical_avail, num_tokens - host_avail
        )
        if need_logical_or_host > 0:
            total_evicted += self.evict_host_and_logical(need_logical_or_host)

        return EvictResult(num_tokens_evicted=total_evicted)

    # ------------------------------------------------------------------
    # Node split & insertion
    # ------------------------------------------------------------------

    def _split_node(
        self, key: RadixKey, child: HiSparseTreeNode, split_len: int
    ) -> HiSparseTreeNode:
        was_hbm_evictable = child in self.hbm_evictable_nodes
        if was_hbm_evictable:
            self.hbm_evictable_nodes.remove(child)
            self.hbm_evictable_size_ -= len(child.key)

        new_node = HiSparseTreeNode(priority=child.priority)
        new_node.hit_count = child.hit_count
        new_node.last_access_time = child.last_access_time
        new_node.creation_time = child.creation_time
        new_node.children = {key[split_len:].child_key(self.page_size): child}
        new_node.parent = child.parent
        new_node.lock_ref = child.lock_ref
        new_node.prefill_lock_ref = child.prefill_lock_ref
        new_node.hisparse_hbm_resident = child.hisparse_hbm_resident
        new_node.key = child.key[:split_len]
        new_node.value = child.value[:split_len].clone()
        new_node.host_value = child.host_value[:split_len].clone()

        child.parent = new_node
        child.key = child.key[split_len:]
        child.value = child.value[split_len:].clone()
        child.host_value = child.host_value[split_len:].clone()
        new_node.parent.children[key.child_key(self.page_size)] = new_node

        new_node.hash_value, child.hash_value = split_node_hash_value(
            child.hash_value, split_len, self.page_size
        )

        self._update_hbm_evictable(new_node)
        self._update_hbm_evictable(child)
        return new_node

    def insert_hisparse(
        self,
        key: RadixKey,
        logical_values: torch.Tensor,
        host_values: torch.Tensor,
        *,
        hbm_resident: bool,
        priority: int = 0,
        chunked: bool = False,
    ) -> InsertResult:
        if self.disable:
            return InsertResult(prefix_len=0)

        key = key.page_aligned(self.page_size)
        key_len = len(key)
        if key_len == 0:
            return InsertResult(prefix_len=0)

        logical_values = logical_values[:key_len]
        host_values = host_values[:key_len]

        if priority is None:
            priority = 0
        access_time = time.monotonic()
        node: HiSparseTreeNode = self.root_node
        node.last_access_time = access_time
        node.priority = max(node.priority, priority)

        child_key = key.child_key(self.page_size)
        total_prefix_length = 0

        while len(key) > 0 and child_key in node.children:
            node = node.children[child_key]
            node.last_access_time = access_time
            prefix_len = node.key.match(key, page_size=self.page_size)
            total_prefix_length += prefix_len
            key = key[prefix_len:]
            logical_values = logical_values[prefix_len:]
            host_values = host_values[prefix_len:]

            if prefix_len < len(node.key):
                new_node = self._split_node(node.key, node, prefix_len)
                new_node.priority = max(new_node.priority, priority)
                self._inc_hit_count(new_node, chunked)
                node = new_node
            else:
                node.priority = max(node.priority, priority)
                self._inc_hit_count(node, chunked)

            if len(key):
                child_key = key.child_key(self.page_size)

        if len(key):
            new_node = HiSparseTreeNode(priority=priority)
            new_node.parent = node
            new_node.key = key
            new_node.value = logical_values.to(dtype=torch.int64, copy=True)
            new_node.host_value = host_values.to(dtype=torch.int64, copy=True)
            new_node.hisparse_hbm_resident = hbm_resident
            new_node.prefill_lock_ref = 0
            self._inc_hit_count(new_node, chunked)
            node.children[child_key] = new_node
            self.evictable_size_ += len(key)
            self._update_leaf_status(node)
            self._update_leaf_status(new_node)
            self._update_hbm_evictable(new_node)
            self._record_store_event(new_node)

        return InsertResult(prefix_len=total_prefix_length)

    def insert(self, params: InsertParams) -> InsertResult:
        raise NotImplementedError(
            "Use insert_hisparse() with both logical_values and host_values."
        )

    # ------------------------------------------------------------------
    # Request lifecycle hooks
    # ------------------------------------------------------------------

    def cache_unfinished_req(self, req: Req, chunked: bool = False):
        if self.disable:
            return
        if chunked:
            # Mirror ChunkCache for intermediate chunks: preserve full computed
            # logical indices so add_chunked_req continues from req.fill_len,
            # while keeping req.hisparse_prefill_lock_node & req.last_node pinned
            # until staging completes.
            kv_indices = self.req_to_token_pool.req_to_token[
                req.req_pool_idx, : req.fill_len
            ]
            req.prefix_indices = kv_indices.to(dtype=torch.int64, copy=True)
        # When chunked=False (called right before admit_request_into_staging),
        # defer tree insertion until staging D2H DMA finishes in cache_staged_req().

    def cache_staged_req(self, req: Req) -> None:
        """Insert newly prefilled page-aligned tokens into the tree after staging DMA."""
        if self.disable:
            return

        req_pool_idx = req.req_pool_idx
        fill_len = req.fill_len
        token_ids = req.get_fill_ids()[:fill_len]
        radix_key = RadixKey(
            token_ids, req.extra_key, is_bigram=self.is_eagle
        ).page_aligned(self.page_size)
        key_len = len(radix_key)

        logical_indices = self.req_to_token_pool.req_to_token[
            req_pool_idx, :fill_len
        ].to(dtype=torch.int64, copy=True)

        if key_len > 0:
            host_indices = self.hisparse_coordinator.req_to_host_pool[
                req_pool_idx, :key_len
            ].to(dtype=torch.int64, copy=True)
            priority = getattr(req, "priority", 0) or 0
            result = self.insert_hisparse(
                key=radix_key,
                logical_values=logical_indices[:key_len],
                host_values=host_indices,
                hbm_resident=True,
                priority=priority,
            )
            new_prefix_len = result.prefix_len

            # Free any newly allocated duplicate pages that were already inserted
            # concurrently by another request.
            if new_prefix_len > req.cache_protected_len:
                dup_logical = logical_indices[req.cache_protected_len : new_prefix_len]
                dup_host = host_indices[req.cache_protected_len : new_prefix_len]
                self.allocator.free(dup_logical)
                self.mem_pool_host.free(dup_host)

            match_result = self.match_prefix(MatchPrefixParams(key=radix_key))
            new_logical = match_result.device_indices
            new_last_node = match_result.last_device_node
            assert len(new_logical) == key_len, f"{len(new_logical)=} != {key_len=}"

            if key_len > req.cache_protected_len:
                self.req_to_token_pool.write(
                    (req_pool_idx, slice(req.cache_protected_len, key_len)),
                    new_logical[req.cache_protected_len :],
                )
                canonical_host = self.get_prefix_host_indices(new_last_node)
                self.hisparse_coordinator.req_to_host_pool[
                    req_pool_idx, req.cache_protected_len : key_len
                ] = canonical_host[req.cache_protected_len :]

            # Acquire lock on new_last_node BEFORE releasing old lock so shared
            # ancestors never drop to lock_ref == 0.
            self.inc_lock_ref(new_last_node)
            if req.last_node is not None:
                self.dec_lock_ref(req.last_node)

            req.last_node = new_last_node
            req.cache_protected_len = key_len
            req.hisparse_host_backed_len = key_len

        # Release prefill HBM lock: prefix HBM MLA KV becomes lazily evictable.
        self.release_prefill_lock(req)

        # Unaligned tail [key_len : fill_len) is not in the tree; its MLA KV is
        # already backed up in req_to_host_pool, so free its partial HBM page now
        # before allocating the isolated decode buffer.
        if fill_len > key_len:
            self.allocator.free_hisparse(logical_indices[key_len:fill_len])

    def cache_finished_req(self, req: Req, is_insert: bool = True):
        if self.disable_finished_insert:
            is_insert = False

        kv_committed_len = req.pop_committed_kv_cache()
        req_pool_idx = req.req_pool_idx
        logical_indices = self.req_to_token_pool.req_to_token[
            req_pool_idx, :kv_committed_len
        ].to(dtype=torch.int64, copy=True)

        if self.disable:
            self.allocator.free(logical_indices)
            return

        token_ids = (req.origin_input_ids + req.output_ids)[:kv_committed_len]
        radix_key = RadixKey(
            token_ids, req.extra_key, is_bigram=self.is_eagle
        ).page_aligned(self.page_size)
        key_len = len(radix_key)
        priority = getattr(req, "priority", 0) or 0

        entered_decode = getattr(req, "hisparse_entered_decode", False)

        if entered_decode:
            # Decode path: request_finished() already flushed the last decode token
            # to req_to_host_pool, freed the 4K decode buffer, and cleared uncached
            # HBM mapping entries.
            host_alloc_len = int(
                self.hisparse_coordinator.req_to_host_pool_allocated_len[req_pool_idx]
            )
            host_indices_all = self.hisparse_coordinator.req_to_host_pool[
                req_pool_idx, :host_alloc_len
            ].to(dtype=torch.int64, copy=True)

            if is_insert and key_len > req.cache_protected_len:
                assert (
                    host_alloc_len >= key_len
                ), f"Host slots ({host_alloc_len}) < key_len ({key_len})"
                result = self.insert_hisparse(
                    key=radix_key,
                    logical_values=logical_indices[:key_len],
                    host_values=host_indices_all[:key_len],
                    hbm_resident=False,
                    priority=priority,
                )
                if result.prefix_len > req.cache_protected_len:
                    self.allocator.free_logical(
                        logical_indices[req.cache_protected_len : result.prefix_len]
                    )
                    self.mem_pool_host.free(
                        host_indices_all[req.cache_protected_len : result.prefix_len]
                    )
                host_tail_start = key_len
            else:
                if key_len > req.cache_protected_len:
                    self.allocator.free_logical(
                        logical_indices[req.cache_protected_len : key_len]
                    )
                host_tail_start = req.cache_protected_len

            # Free unaligned logical tail [key_len : kv_committed_len)
            if kv_committed_len > key_len:
                self.allocator.free_logical(logical_indices[key_len:kv_committed_len])

            # Free all host pages beyond what is owned by the radix tree
            if host_alloc_len > host_tail_start:
                tail_host = host_indices_all[host_tail_start:host_alloc_len]
                tail_host = tail_host[tail_host >= 0]
                if tail_host.numel() > 0:
                    self.mem_pool_host.free(tail_host)

            self.hisparse_coordinator.clear_req_host_slots(req_pool_idx)
        else:
            # Prefill-only finish (e.g., max_new_tokens=1) or retraction during
            # prefill/staging: newly allocated tokens still hold HBM MLA KV.
            if is_insert and key_len > req.cache_protected_len:
                backed_len = req.hisparse_host_backed_len
                need_host = key_len - backed_len
                if self.mem_pool_host.available_size() < need_host:
                    self.evict_host_and_logical(
                        need_host - self.mem_pool_host.available_size()
                    )
                new_host_slots = self.mem_pool_host.alloc(need_host)
                if new_host_slots is not None:
                    producer_stream = self.hisparse_coordinator.decode_producer_stream
                    if producer_stream is not None:
                        torch.cuda.current_stream().wait_stream(producer_stream)
                    new_host_slots_gpu = new_host_slots.to(
                        device=self.device, non_blocking=True
                    )
                    new_device_locs = (
                        self.mem_pool_device.translate_loc_from_full_to_hisparse_device(
                            logical_indices[backed_len:key_len]
                        )
                    )
                    self.mem_pool_host.backup_from_device_all_layer(
                        self.mem_pool_device,
                        new_host_slots_gpu,
                        new_device_locs,
                        io_backend="kernel",
                    )
                    prefix_host = self.get_prefix_host_indices(req.last_node)[
                        :backed_len
                    ]
                    full_host = (
                        torch.cat([prefix_host, new_host_slots_gpu])
                        if backed_len > 0
                        else new_host_slots_gpu
                    )
                    result = self.insert_hisparse(
                        key=radix_key,
                        logical_values=logical_indices[:key_len],
                        host_values=full_host,
                        hbm_resident=True,
                        priority=priority,
                    )
                    if result.prefix_len > req.cache_protected_len:
                        self.allocator.free(
                            logical_indices[req.cache_protected_len : result.prefix_len]
                        )
                        self.mem_pool_host.free(
                            full_host[req.cache_protected_len : result.prefix_len]
                        )
                    if kv_committed_len > key_len:
                        self.allocator.free(logical_indices[key_len:kv_committed_len])
                else:
                    # Host pool completely full (all locked); fall back to freeing.
                    self.allocator.free(
                        logical_indices[req.cache_protected_len : kv_committed_len]
                    )
            else:
                if kv_committed_len > req.cache_protected_len:
                    self.allocator.free(
                        logical_indices[req.cache_protected_len : kv_committed_len]
                    )

        self.release_prefill_lock(req)
        if req.last_node is not None:
            self.dec_lock_ref(req.last_node)
        req.hisparse_entered_decode = False
        req.hisparse_host_backed_len = 0

    def available_and_evictable_str(self) -> str:
        return (
            f"logical_avail={self.allocator.logical_attn_allocator.available_size()}, "
            f"hisparse_avail={self.allocator.hisparse_attn_allocator.available_size()}, "
            f"host_avail={self.mem_pool_host.available_size()}, "
            f"evictable_size={self.evictable_size()}, "
            f"hbm_evictable_size={self.hbm_evictable_size()}, "
            f"protected_size={self.protected_size()}"
        )
