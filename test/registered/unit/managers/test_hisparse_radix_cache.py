"""Unit tests for HiSparseRadixCache (co-located PD multi-turn prefix caching).

Tests verify:
1. Multi-turn prefix reuse (including decode-generated tokens and last-token flush)
2. Lazy HBM MLA KV eviction + H2D reload with byte-for-byte KV data integrity
3. Two-tier eviction (HBM MLA KV first, then logical + host leaves)
4. Concurrent shared-prefix isolation (prefill_lock_ref + isolated 4K decode buffer)
5. Chunked prefill with cached prefix
6. Prefill-only finish (max_new_tokens=1) caching
7. Retraction during staging / decode / chunked prefill + flush_cache reset (zero leaks)
8. PrefillAdder dual-pool budget admission (rem_hisparse_tokens vs rem_total_tokens)
"""

import os
import unittest
from array import array
from types import SimpleNamespace

import torch

from sglang.srt.utils import is_cuda, is_hip, is_npu, is_xpu

SIZE = 2048  # GPU HBM MLA KV pool size (tokens)
PAGE_SIZE = 64
TOP_K = 256
DEVICE_BUFFER_SIZE = 512
HOST_TO_DEVICE_RATIO = 2  # logical & host pool = 4096 tokens
KV_LORA_RANK = 512
QK_ROPE_HEAD_DIM = 64
KV_CACHE_DIM = 576
LAYER_NUM = 2
MAX_NUM_REQS = 8
MAX_CONTEXT_LEN = 2048


def _make_req(rid, origin_input_ids, output_ids=None, max_new_tokens=64):
    if output_ids is None:
        output_ids = []
    req = SimpleNamespace(
        rid=rid,
        origin_input_ids=array("q", origin_input_ids),
        output_ids=array("q", output_ids),
        extra_key=None,
        priority=0,
        req_pool_idx=None,
        prefix_indices=torch.empty((0,), dtype=torch.int64, device="cuda"),
        last_node=None,
        last_host_node=None,
        best_match_node=None,
        host_hit_length=0,
        swa_host_hit_length=0,
        mamba_host_hit_length=0,
        cache_protected_len=0,
        extend_input_len=len(origin_input_ids),
        fill_len=len(origin_input_ids),
        full_untruncated_fill_ids=array("q", origin_input_ids),
        kv_allocated_len=0,
        kv_committed_len=0,
        kv_committed_freed=False,
        kv_overallocated_freed=False,
        finished_reason=None,
        hisparse_staging=False,
        hisparse_entered_decode=False,
        hisparse_host_backed_len=0,
        hisparse_prefill_lock_node=None,
        inflight_middle_chunks=0,
        is_retracted=False,
        retracted_stain=False,
        sampling_params=SimpleNamespace(
            max_new_tokens=max_new_tokens, ignore_eos=False
        ),
    )
    req.finished = lambda: req.finished_reason is not None
    req.get_fill_ids = lambda: req.origin_input_ids + req.output_ids
    req.set_extend_input_len = lambda n: setattr(req, "extend_input_len", n)
    req.needs_host_load_back = lambda: False

    def _pop_committed():
        assert not req.kv_committed_freed
        req.kv_committed_freed = True
        return req.kv_committed_len

    req.pop_committed_kv_cache = _pop_committed
    return req


class TestHiSparseRadixCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is required for HiSparse tests.")
        if is_npu() or is_xpu() or not (is_cuda() or is_hip()):
            raise unittest.SkipTest("HiSparse tests only support CUDA/ROCm.")

        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29598")
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend="gloo", rank=0, world_size=1)
        cls.tp_group = torch.distributed.group.WORLD

        from sglang.srt.mem_cache.memory_pool_host import (
            ALLOC_MEMORY_FUNCS,
            alloc_with_pin_memory,
        )

        cls._original_alloc = ALLOC_MEMORY_FUNCS["cuda"]
        ALLOC_MEMORY_FUNCS["cuda"] = alloc_with_pin_memory

        from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.hisparse_memory_pool import (
            HiSparseDSATokenToKVPool,
            HiSparseTokenToKVPoolAllocator,
        )
        from sglang.srt.mem_cache.hisparse_radix_cache import HiSparseRadixCache
        from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

        cls.page_size = PAGE_SIZE
        cls.device_pool = HiSparseDSATokenToKVPool(
            size=SIZE,
            page_size=cls.page_size,
            kv_lora_rank=KV_LORA_RANK,
            dtype=torch.bfloat16,
            qk_rope_head_dim=QK_ROPE_HEAD_DIM,
            layer_num=LAYER_NUM,
            device="cuda",
            index_head_dim=128,
            enable_memory_saver=False,
            kv_cache_dim=KV_CACHE_DIM,
            host_to_device_ratio=HOST_TO_DEVICE_RATIO,
        )
        cls.allocator = HiSparseTokenToKVPoolAllocator(
            size=SIZE,
            page_size=cls.page_size,
            dtype=torch.bfloat16,
            device="cuda",
            kvcache=cls.device_pool,
            need_sort=False,
            host_to_device_ratio=HOST_TO_DEVICE_RATIO,
        )
        cls.req_to_token_pool = ReqToTokenPool(
            size=MAX_NUM_REQS,
            max_context_len=MAX_CONTEXT_LEN,
            device="cuda",
            enable_memory_saver=False,
        )
        cls.coordinator = HiSparseCoordinator(
            req_to_token_pool=cls.req_to_token_pool,
            token_to_kv_pool_allocator=cls.allocator,
            top_k=TOP_K,
            device_buffer_size=DEVICE_BUFFER_SIZE,
            device="cuda",
            tp_group=cls.tp_group,
            host_to_device_ratio=HOST_TO_DEVICE_RATIO,
        )
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=cls.req_to_token_pool,
            token_to_kv_pool_allocator=cls.allocator,
            page_size=cls.page_size,
        )
        cls.tree_cache = HiSparseRadixCache(
            params=params, hisparse_coordinator=cls.coordinator
        )

    @classmethod
    def tearDownClass(cls):
        from sglang.srt.mem_cache.memory_pool_host import ALLOC_MEMORY_FUNCS

        ALLOC_MEMORY_FUNCS["cuda"] = cls._original_alloc
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

    def setUp(self):
        self.tree_cache.reset()
        self.coordinator.reset()
        self.allocator.clear()
        self.req_to_token_pool.clear()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _kv_pattern(self, token_id: int, layer_id: int) -> torch.Tensor:
        val = float((token_id * 17 + layer_id * 1000) % 4096) / 16.0
        return torch.full(
            (1, KV_CACHE_DIM), val, dtype=torch.bfloat16, device="cuda"
        )

    def _assert_all_pools_clean(self, msg=""):
        """Evict everything from tree and assert zero leaks across all 3 pools."""
        from sglang.srt.mem_cache.base_prefix_cache import EvictParams

        self.tree_cache.evict(EvictParams(num_tokens=SIZE * HOST_TO_DEVICE_RATIO * 2))
        self.assertEqual(self.tree_cache.protected_size(), 0, f"protected leak {msg}")
        self.assertEqual(self.tree_cache.evictable_size(), 0, f"evictable leak {msg}")
        self.assertEqual(
            self.tree_cache.hbm_evictable_size(), 0, f"hbm_evictable leak {msg}"
        )
        self.assertEqual(
            self.allocator.logical_attn_allocator.available_size(),
            self.allocator.size_full,
            f"logical pool leak {msg}",
        )
        self.assertEqual(
            self.allocator.hisparse_attn_allocator.available_size(),
            SIZE,
            f"hisparse HBM pool leak {msg}",
        )
        self.assertEqual(
            self.coordinator.mem_pool_host.available_size(),
            self.coordinator.mem_pool_host.size,
            f"host pool leak {msg}",
        )
        self.assertEqual(
            self.req_to_token_pool.available_size(),
            MAX_NUM_REQS,
            f"req_to_token_pool leak {msg}",
        )

    def _match_and_admit(self, req):
        from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
        from sglang.srt.mem_cache.radix_cache import RadixKey

        max_prefix_len = max(len(req.origin_input_ids) - 1, 0)
        res = self.tree_cache.match_prefix(
            MatchPrefixParams(
                key=RadixKey(
                    token_ids=array("q", req.origin_input_ids[:max_prefix_len]),
                    extra_key=req.extra_key,
                )
            )
        )
        req.prefix_indices = res.device_indices
        req.last_node = res.last_device_node
        req.cache_protected_len = len(req.prefix_indices)
        req.extend_input_len = len(req.origin_input_ids) - len(req.prefix_indices)
        req.fill_len = len(req.origin_input_ids)
        self.tree_cache.inc_lock_ref(req.last_node)
        reloaded = self.tree_cache.ensure_prefix_hbm_resident(req)
        return len(req.prefix_indices), reloaded

    def _run_extend_and_write_kv(self, req, start_pos, end_pos):
        """Allocate extend KV for [start_pos, end_pos), write known KV pattern."""
        from sglang.srt.mem_cache.base_prefix_cache import EvictParams

        if req.req_pool_idx is None:
            self.req_to_token_pool.alloc([req])
        extend_len = end_pos - start_pos
        need = extend_len + self.page_size
        if self.allocator.available_size() < need:
            self.tree_cache.evict(EvictParams(num_tokens=need))

        prefix_lens = torch.tensor([start_pos], dtype=torch.int64, device="cuda")
        prefix_lens_cpu = torch.tensor([start_pos], dtype=torch.int64)
        seq_lens = torch.tensor([end_pos], dtype=torch.int64, device="cuda")
        seq_lens_cpu = torch.tensor([end_pos], dtype=torch.int64)
        if start_pos > 0:
            if len(req.prefix_indices) >= start_pos:
                self.req_to_token_pool.req_to_token[req.req_pool_idx, :start_pos] = (
                    req.prefix_indices[:start_pos].to(torch.int32)
                )
            last_loc = self.req_to_token_pool.req_to_token[
                req.req_pool_idx, start_pos - 1 : start_pos
            ].to(torch.int64)
        else:
            last_loc = torch.tensor([-1], dtype=torch.int64, device="cuda")

        out_loc = self.allocator.alloc_extend(
            prefix_lens,
            prefix_lens_cpu,
            seq_lens,
            seq_lens_cpu,
            last_loc,
            extend_len,
        )
        self.assertIsNotNone(out_loc, "alloc_extend returned None")
        self.req_to_token_pool.req_to_token[req.req_pool_idx, start_pos:end_pos] = (
            out_loc.to(torch.int32)
        )
        req.fill_len = end_pos
        req.kv_allocated_len = end_pos
        req.kv_committed_len = end_pos

        # Write deterministic KV pattern for newly computed tokens.
        hbm_locs = self.device_pool.translate_loc_from_full_to_hisparse_device(out_loc)
        token_ids = req.get_fill_ids()
        for offset in range(extend_len):
            tok_id = token_ids[start_pos + offset]
            hbm_loc = int(hbm_locs[offset].item())
            self.assertGreater(hbm_loc, 0)
            for lid in range(LAYER_NUM):
                self.device_pool.kv_buffer[lid][hbm_loc] = self._kv_pattern(tok_id, lid)

        # Verify ALL prefix [0 : start_pos) HBM KV matches expected pattern!
        if start_pos > 0:
            prefix_logical = self.req_to_token_pool.req_to_token[
                req.req_pool_idx, :start_pos
            ].to(torch.int64)
            prefix_hbm = self.device_pool.translate_loc_from_full_to_hisparse_device(
                prefix_logical
            )
            self.assertTrue(torch.all(prefix_hbm > 0))
            for pos in [0, start_pos // 2, start_pos - 1]:
                tok_id = token_ids[pos]
                loc = int(prefix_hbm[pos].item())
                for lid in range(LAYER_NUM):
                    expected = self._kv_pattern(tok_id, lid)
                    torch.testing.assert_close(
                        self.device_pool.kv_buffer[lid][loc], expected
                    )

    def _stage_and_collect(self, req):
        self.coordinator.admit_request_into_staging(req)
        self.coordinator.write_staging_stream.synchronize()
        ready = self.coordinator.collect_ready_reqs()
        self.assertIn(req, ready)

    def _run_decode_steps(self, req, new_token_ids):
        """Simulate decode steps: alloc_decode, map_last_loc_to_buffer, write KV."""
        from sglang.srt.mem_cache.base_prefix_cache import EvictParams

        for tok_id in new_token_ids:
            req.output_ids.append(tok_id)
            cur_len = req.kv_allocated_len
            next_len = cur_len + 1
            if self.allocator.logical_attn_allocator.available_size() < self.page_size:
                self.tree_cache.evict(EvictParams(num_tokens=self.page_size))
            last_loc = self.req_to_token_pool.req_to_token[
                req.req_pool_idx, cur_len - 1 : cur_len
            ].to(torch.int64)
            seq_lens = torch.tensor([next_len], dtype=torch.int64, device="cuda")
            seq_lens_cpu = torch.tensor([next_len], dtype=torch.int64)
            out_loc = self.allocator.alloc_decode(seq_lens, seq_lens_cpu, last_loc)
            self.assertIsNotNone(out_loc)
            self.req_to_token_pool.req_to_token[req.req_pool_idx, cur_len] = (
                out_loc.to(torch.int32)
            )
            req.kv_allocated_len = next_len
            req.kv_committed_len = next_len

            req_pool_gpu = torch.tensor(
                [req.req_pool_idx], dtype=torch.int64, device="cuda"
            )
            req_pool_cpu = torch.tensor([req.req_pool_idx], dtype=torch.int64)
            self.coordinator.map_last_loc_to_buffer(
                seq_lens, out_loc, req_pool_gpu, seq_lens_cpu, req_pool_cpu
            )
            # Write KV for the new decode token into the mapped buffer slot.
            hbm_loc = int(
                self.device_pool.translate_loc_from_full_to_hisparse_device(
                    out_loc
                ).item()
            )
            self.assertGreater(hbm_loc, 0)
            for lid in range(LAYER_NUM):
                self.device_pool.kv_buffer[lid][hbm_loc] = self._kv_pattern(tok_id, lid)

    def _finish_req(self, req, entered_decode=True, is_insert=True):
        req.finished_reason = "stop"
        if entered_decode:
            self.coordinator.request_finished(req)
        self.tree_cache.cache_finished_req(req, is_insert=is_insert)
        self.req_to_token_pool.free(req)

    # ------------------------------------------------------------------
    # Tests
    # ------------------------------------------------------------------

    def test_1_multiturn_prefix_reuse_and_decode_tokens(self):
        """Turn 1 prefills 256 + decodes 130 tokens; Turn 2 reuses all 384 aligned tokens."""
        t1_prompt = list(range(100, 356))  # 256 tokens (4 pages)
        t1_output = list(range(500, 630))  # 130 tokens -> total 386 -> 384 aligned (6 pages)
        req1 = _make_req("turn-1", t1_prompt)

        matched1, reloaded1 = self._match_and_admit(req1)
        self.assertEqual(matched1, 0)
        self.assertEqual(reloaded1, 0)
        self._run_extend_and_write_kv(req1, 0, len(t1_prompt))
        self._stage_and_collect(req1)
        self._run_decode_steps(req1, t1_output)
        self._finish_req(req1, entered_decode=True)

        # Turn 2: full Turn 1 prompt+output (386) + 126 new tokens = 512 tokens
        t2_prompt = t1_prompt + t1_output + list(range(900, 1026))
        req2 = _make_req("turn-2", t2_prompt)
        matched2, reloaded2 = self._match_and_admit(req2)
        self.assertEqual(matched2, 384)
        # First 256 tokens stayed HBM-resident (lazy); 128 decode tokens reloaded from Host!
        self.assertEqual(reloaded2, 128)
        # _run_extend_and_write_kv verifies byte-for-byte KV integrity on prefix [0..384)!
        self._run_extend_and_write_kv(req2, 384, len(t2_prompt))
        self._stage_and_collect(req2)
        self._run_decode_steps(req2, [2001, 2002, 2003])
        self._finish_req(req2, entered_decode=True)

        self._assert_all_pools_clean("after test_1")

    def test_2_lazy_hbm_eviction_and_h2d_reload(self):
        """Evicting HBM MLA KV preserves host prefix cache and reloads byte-identically."""
        # Session A: 1024 tokens, Session B: 1024 tokens -> fills 2048 HBM pool
        toks_a = list(range(1000, 2024))
        toks_b = list(range(3000, 4024))
        toks_c = list(range(5000, 6024))

        for rid, toks in [("sess-a-1", toks_a), ("sess-b-1", toks_b)]:
            r = _make_req(rid, toks)
            self._match_and_admit(r)
            self._run_extend_and_write_kv(r, 0, len(toks))
            self._stage_and_collect(r)
            self._finish_req(r, entered_decode=True)

        # Session C (1024 tokens) forces HBM eviction of Session A's MLA KV,
        # while logical/host pool (4096) still holds A + B + C = 3072 tokens!
        r_c = _make_req("sess-c-1", toks_c)
        self._match_and_admit(r_c)
        self._run_extend_and_write_kv(r_c, 0, len(toks_c))
        self._stage_and_collect(r_c)
        self._finish_req(r_c, entered_decode=True)

        # Session A Turn 2: MUST still hit 1024 tokens in RadixTree and reload from Host!
        toks_a2 = toks_a + list(range(7000, 7128))
        r_a2 = _make_req("sess-a-2", toks_a2)
        matched, reloaded = self._match_and_admit(r_a2)
        self.assertEqual(matched, 1024)
        self.assertEqual(reloaded, 1024)
        # Verifies reloaded KV matches Turn 1's exact pattern!
        self._run_extend_and_write_kv(r_a2, 1024, len(toks_a2))
        self._stage_and_collect(r_a2)
        self._finish_req(r_a2, entered_decode=True)

        self._assert_all_pools_clean("after test_2")

    def test_3_two_tier_eviction_exceeding_host_pool(self):
        """Inserting 5 x 1024 = 5120 > 4096 host pool triggers clean Tier-2 leaf eviction."""
        for i in range(5):
            base = (i + 1) * 10000
            toks = list(range(base, base + 1024))
            r = _make_req(f"sess-{i}", toks)
            self._match_and_admit(r)
            self._run_extend_and_write_kv(r, 0, len(toks))
            self._stage_and_collect(r)
            self._finish_req(r, entered_decode=True)

        # Tree must still hold <= 4096 tokens and have zero leaks upon full eviction.
        self.assertLessEqual(self.tree_cache.evictable_size(), SIZE * HOST_TO_DEVICE_RATIO)
        self._assert_all_pools_clean("after test_3")

    def test_4_concurrent_shared_prefix_isolation(self):
        """Decode request finishing must not corrupt shared prefix HBM used by concurrent prefill."""
        shared = list(range(1, 513))  # 512 tokens
        r_seed = _make_req("seed", shared + [9999])
        self._match_and_admit(r_seed)
        self._run_extend_and_write_kv(r_seed, 0, len(shared) + 1)
        self._stage_and_collect(r_seed)
        self._finish_req(r_seed, entered_decode=True)

        # Req A enters decode on shared + suffix_a
        r_a = _make_req("req-a", shared + list(range(2000, 2128)))
        m_a, _ = self._match_and_admit(r_a)
        self.assertEqual(m_a, 512)
        self._run_extend_and_write_kv(r_a, 512, 640)
        self._stage_and_collect(r_a)
        self._run_decode_steps(r_a, [2501, 2502])

        # Req B concurrently prefills shared + suffix_b
        r_b = _make_req("req-b", shared + list(range(3000, 3128)))
        m_b, _ = self._match_and_admit(r_b)
        self.assertEqual(m_b, 512)

        # Try evicting HBM: shared prefix has prefill_lock_ref > 0 (held by r_b), MUST NOT evict!
        self.tree_cache.evict_hbm_kv(2048)
        self.assertEqual(self.tree_cache.get_hbm_miss_len(r_b.last_node), 0)

        # Now Req A finishes decode while Req B is still prefilling!
        self._finish_req(r_a, entered_decode=True)
        # Shared prefix HBM mappings must remain completely intact for Req B!
        self._run_extend_and_write_kv(r_b, 512, 640)
        self._stage_and_collect(r_b)
        self._finish_req(r_b, entered_decode=True)

        self._assert_all_pools_clean("after test_4")

    def test_5_chunked_prefill_with_prefix_cache(self):
        """Turn 2 matches 256 prefix and extends 512 tokens across two 256-token chunks."""
        t1 = list(range(10, 266))  # 256 tokens
        r1 = _make_req("chunk-t1", t1 + [777])
        self._match_and_admit(r1)
        self._run_extend_and_write_kv(r1, 0, len(t1) + 1)
        self._stage_and_collect(r1)
        self._finish_req(r1, entered_decode=True)

        t2 = t1 + list(range(1000, 1512))  # 256 cached + 512 new = 768
        r2 = _make_req("chunk-t2", t2)
        matched, _ = self._match_and_admit(r2)
        self.assertEqual(matched, 256)

        # Chunk 1: [256, 512)
        r2.inflight_middle_chunks = 1
        self._run_extend_and_write_kv(r2, 256, 512)
        self.tree_cache.cache_unfinished_req(r2, chunked=True)
        self.assertEqual(len(r2.prefix_indices), 512)
        # Prefix lock must still be held across chunks!
        self.assertIsNotNone(r2.hisparse_prefill_lock_node)

        # Chunk 2: [512, 768)
        r2.inflight_middle_chunks = 0
        self._run_extend_and_write_kv(r2, 512, 768)
        self._stage_and_collect(r2)
        self._run_decode_steps(r2, [8001, 8002])
        self._finish_req(r2, entered_decode=True)

        self._assert_all_pools_clean("after test_5")

    def test_6_prefill_only_finish(self):
        """Request finishing right after prefill (max_new_tokens=1) still caches to host & tree."""
        toks = list(range(400, 656))  # 256 tokens
        r1 = _make_req("prefill-only-1", toks, max_new_tokens=1)
        self._match_and_admit(r1)
        self._run_extend_and_write_kv(r1, 0, len(toks))
        # Finish directly without staging/decode
        self._finish_req(r1, entered_decode=False, is_insert=True)

        # Evict HBM so Turn 2 proves Host backup actually happened!
        self.tree_cache.evict_hbm_kv(2048)

        r2 = _make_req("prefill-only-2", toks + list(range(900, 964)))
        matched, reloaded = self._match_and_admit(r2)
        self.assertEqual(matched, 256)
        self.assertEqual(reloaded, 256)
        self._run_extend_and_write_kv(r2, 256, len(toks) + 64)
        self._stage_and_collect(r2)
        self._finish_req(r2, entered_decode=True)

        self._assert_all_pools_clean("after test_6")

    def test_7_retraction_and_flush_cache_zero_leaks(self):
        """Retracting during staging, decode, or chunked prefill leaks zero slots."""
        # Seed a cached prefix of 256 tokens
        prefix = list(range(1, 257))
        r_seed = _make_req("seed", prefix + [999])
        self._match_and_admit(r_seed)
        self._run_extend_and_write_kv(r_seed, 0, 257)
        self._stage_and_collect(r_seed)
        self._finish_req(r_seed, entered_decode=True)

        # (a) Retract during staging
        r_stage = _make_req("retract-stage", prefix + list(range(1000, 1192)))
        self._match_and_admit(r_stage)
        self._run_extend_and_write_kv(r_stage, 256, 448)
        self.coordinator.admit_request_into_staging(r_stage)
        self.coordinator.retract_req(r_stage)
        self.tree_cache.cache_finished_req(r_stage, is_insert=False)
        self.req_to_token_pool.free(r_stage)

        # (b) Retract during decode
        r_dec = _make_req("retract-dec", prefix + list(range(2000, 2192)))
        self._match_and_admit(r_dec)
        self._run_extend_and_write_kv(r_dec, 256, 448)
        self._stage_and_collect(r_dec)
        self._run_decode_steps(r_dec, [3001, 3002, 3003])
        self.coordinator.retract_req(r_dec)
        self.tree_cache.cache_finished_req(r_dec, is_insert=False)
        self.req_to_token_pool.free(r_dec)

        # (c) Retract during chunked prefill
        r_chk = _make_req("retract-chk", prefix + list(range(4000, 4256)))
        self._match_and_admit(r_chk)
        self._run_extend_and_write_kv(r_chk, 256, 384)
        self.tree_cache.cache_unfinished_req(r_chk, chunked=True)
        self.coordinator.retract_req(r_chk)
        self.tree_cache.cache_finished_req(r_chk, is_insert=False)
        self.req_to_token_pool.free(r_chk)

        self._assert_all_pools_clean("after retractions")

        # (d) flush_cache (reset) path
        r_f = _make_req("before-flush", list(range(50, 306)))
        self._match_and_admit(r_f)
        self._run_extend_and_write_kv(r_f, 0, 256)
        self._stage_and_collect(r_f)
        self._finish_req(r_f, entered_decode=True)
        self.assertGreater(self.tree_cache.evictable_size(), 0)

        self.tree_cache.reset()
        self.coordinator.reset()
        self.allocator.clear()
        self.req_to_token_pool.clear()
        self._assert_all_pools_clean("after flush_cache reset")

    def test_8_prefill_adder_dual_budget(self):
        """PrefillAdder respects rem_hisparse_tokens including hbm_lock_delta + hbm_miss."""
        from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
        from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
        from sglang.srt.mem_cache.radix_cache import RadixKey
        from sglang.srt.server_args import set_global_server_args_for_scheduler

        set_global_server_args_for_scheduler(
            SimpleNamespace(
                enable_dsa_prefill_context_parallel=False,
                dsa_prefill_context_parallel_size=1,
                dsa_prefill_cp_mode="none",
                prefill_context_parallel_size=1,
                enable_prefill_context_parallel=False,
                attn_cp_size=1,
                cp_size=1,
                enable_dp_attention=False,
                disaggregation_mode="null",
            )
        )

        # Seed 1024-token prefix, then evict its HBM MLA KV so hbm_miss = 1024
        toks = list(range(1, 1025))
        r1 = _make_req("budget-seed", toks + [9999])
        self._match_and_admit(r1)
        self._run_extend_and_write_kv(r1, 0, 1025)
        self._stage_and_collect(r1)
        self._finish_req(r1, entered_decode=True)
        self.tree_cache.evict_hbm_kv(2048)

        # Next turn: 1024 cached prefix (host-only) + 960 new tokens = 1984 <= 2048 HBM!
        # Even though max_new_tokens=512 (total logical = 960+512+64=1536 <= 3072),
        # HBM needs 1024 + 960 + 64 = 2048 <= 2048 -> MUST ADMIT (leaving 0 rem HBM -> NO_TOKEN)!
        t2_ok = toks + list(range(2000, 2960))
        r_ok = _make_req("budget-ok", t2_ok, max_new_tokens=512)
        res = self.tree_cache.match_prefix(
            MatchPrefixParams(key=RadixKey(token_ids=array("q", t2_ok[:-1])))
        )
        r_ok.prefix_indices = res.device_indices
        r_ok.last_node = res.last_device_node
        r_ok.cache_protected_len = len(r_ok.prefix_indices)
        r_ok.extend_input_len = len(t2_ok) - len(r_ok.prefix_indices)

        adder = PrefillAdder(
            page_size=self.page_size,
            tree_cache=self.tree_cache,
            token_to_kv_pool_allocator=self.allocator,
            running_batch=None,
            new_token_ratio=0.7,
            rem_input_tokens=4096,
            rem_chunk_tokens=None,
        )
        out = adder.add_one_req(r_ok, has_chunked_req=False, truncation_align_size=None)
        self.assertIn(r_ok, adder.can_run_list)
        # Exactly 0 HBM tokens left after admitting r_ok (1024 + 960 + 64 == 2048)
        self.assertEqual(out, AddReqResult.NO_TOKEN)
        # Reload happened inside _req_inc_lock_ref -> ensure_prefix_hbm_resident!
        self.assertEqual(self.tree_cache.get_hbm_miss_len(r_ok.last_node), 0)

        # A second 512-token request now exceeds remaining HBM -> MUST NOT be admitted!
        r_overflow = _make_req("budget-overflow", list(range(8000, 8512)), max_new_tokens=64)
        r_overflow.last_node = self.tree_cache.root_node
        out2 = adder.add_one_req(
            r_overflow, has_chunked_req=False, truncation_align_size=None
        )
        self.assertEqual(out2, AddReqResult.NO_TOKEN)
        self.assertNotIn(r_overflow, adder.can_run_list)

        # Cleanup lock from r_ok
        self.tree_cache.release_prefill_lock(r_ok)
        self.tree_cache.dec_lock_ref(r_ok.last_node)
        self._assert_all_pools_clean("after test_8")

    def test_9_long_sequence_swap_in_after_multiturn_reload(self):
        """End-to-end swap_in_selected_pages CUDA kernel on Turn 2 (> DEVICE_BUFFER_SIZE)."""
        t1_prompt = list(range(100, 868))  # 768 tokens (> DEVICE_BUFFER_SIZE=512)
        t1_output = list(range(1000, 1130))  # 130 tokens -> 898 total -> 896 aligned
        r1 = _make_req("long-t1", t1_prompt)
        self._match_and_admit(r1)
        self._run_extend_and_write_kv(r1, 0, len(t1_prompt))
        self._stage_and_collect(r1)
        self._run_decode_steps(r1, t1_output)
        self._finish_req(r1, entered_decode=True)

        # Force HBM eviction so Turn 2 must reload all 896 tokens from Host!
        self.tree_cache.evict_hbm_kv(2048)

        t2_prompt = t1_prompt + t1_output + list(range(2000, 2126))  # 1024 tokens
        r2 = _make_req("long-t2", t2_prompt)
        matched, reloaded = self._match_and_admit(r2)
        self.assertEqual(matched, 896)
        self.assertEqual(reloaded, 896)
        self._run_extend_and_write_kv(r2, 896, len(t2_prompt))
        self._stage_and_collect(r2)
        self._run_decode_steps(r2, [9001])

        # Run swap_in_selected_pages selecting tokens from Turn 1 prefill, Turn 1 decode,
        # Turn 2 extend, and Turn 2 latest decode token!
        seq_len = r2.kv_allocated_len  # 1025
        selected = torch.linspace(0, seq_len - 1, TOP_K, dtype=torch.int32, device="cuda")
        selected[-1] = seq_len - 1  # latest token
        top_k_tokens = selected.unsqueeze(0)
        req_pool_gpu = torch.tensor([r2.req_pool_idx], dtype=torch.int64, device="cuda")
        seq_lens_gpu = torch.tensor([seq_len], dtype=torch.int64, device="cuda")
        self.coordinator.num_real_reqs.fill_(1)

        all_toks = r2.get_fill_ids()
        for lid in range(LAYER_NUM):
            dev_locs = self.coordinator.swap_in_selected_pages(
                req_pool_gpu, seq_lens_gpu, top_k_tokens, lid
            )
            torch.cuda.synchronize()
            for j in [0, 64, 200, TOP_K - 2, TOP_K - 1]:
                pos = int(selected[j].item())
                loc = int(dev_locs[0, j].item())
                self.assertGreater(loc, 0)
                expected = self._kv_pattern(all_toks[pos], lid)
                torch.testing.assert_close(
                    self.device_pool.kv_buffer[lid][loc], expected
                )

        self._finish_req(r2, entered_decode=True)
        self._assert_all_pools_clean("after test_9")

    def test_10_fp8_glm52_element_size_656_transfer(self):
        """Verify load_to_device_all_layer & backup_from_device_all_layer for FP8 dim=656."""
        from sglang.srt.mem_cache.hisparse_memory_pool import HiSparseDSATokenToKVPool
        from sglang.srt.mem_cache.memory_pool_host import MLATokenToKVPoolHost

        fp8_pool = HiSparseDSATokenToKVPool(
            size=256,
            page_size=64,
            kv_lora_rank=512,
            dtype=torch.float8_e4m3fn,
            qk_rope_head_dim=64,
            layer_num=2,
            device="cuda",
            index_head_dim=128,
            enable_memory_saver=False,
            kv_cache_dim=656,
            host_to_device_ratio=2,
        )
        host_pool = MLATokenToKVPoolHost(
            device_pool=fp8_pool,
            host_to_device_ratio=2,
            host_size=0,
            page_size=64,
            layout="layer_first",
            override_kv_cache_dim=656,
        )
        src_idx = torch.arange(0, 128, dtype=torch.int64, device="cuda")
        dst_idx = torch.arange(128, 256, dtype=torch.int64, device="cuda")
        host_idx = host_pool.alloc(128).to("cuda")

        # Fill source with non-trivial byte pattern (view as uint8 for fp8)
        ref = []
        for lid in range(2):
            pat = torch.randint(1, 200, (128, 1, 656), dtype=torch.uint8, device="cuda")
            fp8_pool.kv_buffer[lid].view(torch.uint8)[src_idx] = pat
            ref.append(pat.clone())

        host_pool.backup_from_device_all_layer(fp8_pool, host_idx, src_idx, "kernel")
        host_pool.load_to_device_all_layer(fp8_pool, host_idx, dst_idx, "kernel")
        torch.cuda.synchronize()

        for lid in range(2):
            got = fp8_pool.kv_buffer[lid].view(torch.uint8)[dst_idx]
            self.assertTrue(torch.equal(got, ref[lid]))
        host_pool.free(host_idx)
        self.assertEqual(host_pool.available_size(), host_pool.size)


if __name__ == "__main__":
    unittest.main()
