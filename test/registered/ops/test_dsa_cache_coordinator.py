import mmap
import os
import sys
import tempfile
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.layers.attention.dsa.dsa_cache_coordinator import (
    HOST_REGISTER_FALLBACK_CHUNK_BYTES,
    PAGE_SIZE,
    DSACacheCoordinator,
    SharedRegisteredHostKV,
    distributed_indexer_page_capacity,
)
from sglang.srt.layers.attention.dsa.quant_k_cache import (
    quantize_k_cache_into,
    quantize_k_cache_separate,
)
from sglang.srt.layers.attention.dsa_cache_backend import DSACacheAttentionBackend
from sglang.srt.managers.postfill_offload_admission import PostfillOffloadAdmission
from sglang.srt.mem_cache.dsa_cache_memory_pool import (
    DSACacheTokenToKVPool,
    DSACacheTokenToKVPoolAllocator,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci

# DSA Cache kernels require SM90 (H100-class) runners.
register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-large")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="DSA Cache requires SM90",
)


def _file_store() -> str:
    fd, path = tempfile.mkstemp(prefix="sglang-dsa-dist-")
    os.close(fd)
    os.unlink(path)
    return f"file://{path}"


class _NoopCollectiveFactory:
    def make_graph_all_to_all_plan(self, *_args, **_kwargs):
        return SimpleNamespace(run=lambda: None)


def test_distributed_prefill_indexer_ignores_dpa_padding_rows():
    backend = object.__new__(DSACacheAttentionBackend)
    state = SimpleNamespace(
        plan=SimpleNamespace(global_query_count=2),
        index_owner_rows=torch.empty(0, dtype=torch.int64),
        index_owner_positions=torch.empty(0, dtype=torch.int64),
        index_store_locs=torch.empty(0, dtype=torch.int64),
        req_page_table=torch.zeros(1, 1, dtype=torch.int32),
        req_owner_lens=torch.tensor([2], dtype=torch.int32),
        total_owner_k=2,
        max_owner_k=2,
        owner_score_starts=torch.zeros(2, dtype=torch.int32),
        owner_score_ends=torch.tensor([1, 2], dtype=torch.int32),
        score_block_rows=1,
    )
    packed = []
    gathers = []
    sentinel_kv = object()

    class FakeIndexer:
        def prepare_dsa_cache_prefill(self, x, q_lora, positions, *_args, **_kwargs):
            assert x.shape == q_lora.shape == (2, 1)
            assert positions.shape == (2,)
            return x, q_lora

        def _gather_dsa_cache_prefill_k(
            self, _cache, req_page_table, req_owner_lens, total_owner_k, max_owner_k
        ):
            gathers.append((req_page_table.shape, req_owner_lens.tolist(), total_owner_k, max_owner_k))
            return sentinel_kv

        def _get_dsa_cache_prefill_scores(self, q, kv_fp8, _w, ks, ke):
            assert kv_fp8 is sentinel_kv
            assert ks.shape == ke.shape == (q.shape[0],)
            return q

    backend.coordinator = SimpleNamespace(
        indexer_pool=[torch.empty(0)],
        _distributed_prefill=lambda: SimpleNamespace(
            pack_score_block=lambda _state, scores, begin: packed.append(
                (scores.shape, begin)
            )
        ),
    )
    backend._distributed_state = lambda: state

    backend.prepare_distributed_prefill_indexer(
        FakeIndexer(),
        torch.empty(4, 1),
        torch.empty(4, 1),
        torch.empty(4, dtype=torch.int64),
        layer_id=0,
    )
    # Local K must be gathered once per layer and reused across all score slabs.
    assert gathers == [(torch.Size([1, 1]), [2], 2, 2)]
    assert packed == [(torch.Size([1, 1]), 0), (torch.Size([1, 1]), 1)]


def test_distributed_prefill_indexer_skips_scorer_when_rank_owns_zero_k():
    backend = object.__new__(DSACacheAttentionBackend)
    state = SimpleNamespace(
        plan=SimpleNamespace(global_query_count=2),
        index_owner_rows=torch.empty(0, dtype=torch.int64),
        index_owner_positions=torch.empty(0, dtype=torch.int64),
        index_store_locs=torch.empty(0, dtype=torch.int64),
        total_owner_k=0,
    )
    cleared = []

    class FakeIndexer:
        def prepare_dsa_cache_prefill(self, x, q_lora, _positions, *_args, **_kwargs):
            return x, q_lora

        def _gather_dsa_cache_prefill_k(self, *_args, **_kwargs):
            raise AssertionError("gather must not run when rank owns zero K")

    backend.coordinator = SimpleNamespace(
        indexer_pool=[torch.empty(0)],
        _distributed_prefill=lambda: SimpleNamespace(
            clear_empty_candidates=lambda s: cleared.append(s)
        ),
    )
    backend._distributed_state = lambda: state

    backend.prepare_distributed_prefill_indexer(
        FakeIndexer(),
        torch.empty(2, 1),
        torch.empty(2, 1),
        torch.empty(2, dtype=torch.int64),
        layer_id=0,
    )
    assert cleared == [state]


def test_prefill_score_block_rows_budget():
    from sglang.srt.layers.attention.dsa.dsa_distributed_prefill import (
        PREFILL_LOGITS_BUDGET_BYTES,
        compute_prefill_score_block_rows,
    )

    assert PREFILL_LOGITS_BUDGET_BYTES == 1 << 30
    # Short context (64K TP8 -> 8K local K): 8K queries fit in one slab.
    assert compute_prefill_score_block_rows(8192, 8192) == 8192
    # 1M TP8 (131,072 local K): bounded to 2048 rows (1 GiB peak logits).
    assert compute_prefill_score_block_rows(16384, 131072) == 2048
    # 1M TP2 (524,288 local K): bounded to 512 rows (1 GiB, avoids 256-row SM cliff & 8 GiB OOM).
    assert compute_prefill_score_block_rows(4096, 524288) == 512


def test_distributed_prefill_output_restores_dpa_padding_rows():
    backend = object.__new__(DSACacheAttentionBackend)
    backend.forward_metadata = SimpleNamespace()
    backend.coordinator = SimpleNamespace(
        num_layers=2,
        prefill_layer=lambda *_args, **_kwargs: torch.ones(2, 1, 3),
    )

    output = backend.forward_extend(
        q=torch.empty(2, 1, 3),
        k=torch.empty(4, 1, 2),
        v=torch.empty(0),
        layer=SimpleNamespace(layer_id=0, scaling=1.0, dsa_distributed_projector=None),
        forward_batch=SimpleNamespace(),
        k_rope=torch.empty(4, 1, 1),
    )

    assert output.shape == (4, 1, 3)
    assert torch.all(output[:2] == 1)
    assert torch.all(output[2:] == 0)


def test_shared_host_unlinks_before_registration_failure(monkeypatch):
    suffix = "registration-failure-test"
    path = f"/dev/shm/sglang-dsa-kv-{suffix}.kv"
    if os.path.exists(path):
        os.unlink(path)

    monkeypatch.setattr(dist, "get_rank", lambda _group: 0)
    monkeypatch.setattr(dist, "broadcast_object_list", lambda _value, **_kwargs: None)
    monkeypatch.setattr(dist, "barrier", lambda _group: None)
    monkeypatch.setattr(
        "sglang.srt.layers.attention.dsa.host_kv_store.uuid.uuid4",
        lambda: SimpleNamespace(hex=suffix),
    )
    monkeypatch.setattr(
        "sglang.srt.layers.attention.dsa.host_kv_store."
        "HOST_REGISTER_FALLBACK_CHUNK_BYTES",
        4096,
    )

    registered = []
    unregistered = []
    register_calls = 0

    class FailingOps:
        @staticmethod
        def dsa_dist_register_host_memory(tensor):
            nonlocal register_calls
            assert not os.path.exists(path)
            register_calls += 1
            if register_calls == 1:
                raise RuntimeError("injected full registration failure")
            if registered:
                raise RuntimeError("injected fallback registration failure")
            registered.append(tensor)

        @staticmethod
        def dsa_dist_host_device_pointer(tensor):
            return tensor.data_ptr()

        @staticmethod
        def dsa_dist_unregister_host_memory(tensor):
            unregistered.append(tensor)

    with pytest.raises(
        RuntimeError, match="DSA Host KV 32 MiB fallback registration failed"
    ) as exc_info:
        SharedRegisteredHostKV(
            rows=20,
            group=object(),
            ops=FailingOps(),
        )
    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert "injected fallback registration failure" in str(exc_info.value.__cause__)
    assert not os.path.exists(path)
    assert len(registered) == len(unregistered) == 1


def test_shared_host_full_registration_uses_one_populated_mapping():
    torch.cuda.set_device(0)
    dist.init_process_group("gloo", init_method=_file_store(), rank=0, world_size=1)
    from sgl_kernel import flashmla_ops as _flashmla_ops  # noqa: F401

    host = SharedRegisteredHostKV(
        rows=4096,
        group=dist.group.WORLD,
        ops=torch.ops.sgl_kernel,
    )
    try:
        assert HOST_REGISTER_FALLBACK_CHUNK_BYTES == 32 << 20
        assert os.fstat(host._fd).st_blocks * 512 >= host.size_bytes
        assert len(host._registered_tensors) == 1
        pointer = torch.ops.sgl_kernel.dsa_dist_host_device_pointer(
            host._registered_tensors[0]
        )
        assert pointer == host.device_pointer
    finally:
        host.close()
        dist.destroy_process_group()


def test_shared_host_registration_rounds_mapping_to_system_page(monkeypatch):
    suffix = "unaligned-registration-test"
    path = f"/dev/shm/sglang-dsa-kv-{suffix}.kv"
    if os.path.exists(path):
        os.unlink(path)

    broadcast_kwargs = {}

    def broadcast_path(_value, **kwargs):
        broadcast_kwargs.update(kwargs)

    monkeypatch.setattr(dist, "get_rank", lambda _group: 0)
    monkeypatch.setattr(dist, "broadcast_object_list", broadcast_path)
    monkeypatch.setattr(dist, "barrier", lambda _group: None)
    monkeypatch.setattr(
        "sglang.srt.layers.attention.dsa.host_kv_store.uuid.uuid4",
        lambda: SimpleNamespace(hex=suffix),
    )

    class AlignedOps:
        @staticmethod
        def dsa_dist_register_host_memory(tensor):
            assert tensor.numel() % mmap.PAGESIZE == 0

        @staticmethod
        def dsa_dist_host_device_pointer(tensor):
            return tensor.data_ptr()

        @staticmethod
        def dsa_dist_unregister_host_memory(_tensor):
            pass

    host = SharedRegisteredHostKV(rows=65, group=object(), ops=AlignedOps())
    try:
        assert broadcast_kwargs == {"group_src": 0, "group": host._group}
        assert host.tensor.shape == (65, 656)
        assert host.size_bytes == 65 * 656
        assert host.mapping_size_bytes % mmap.PAGESIZE == 0
        assert host.mapping_size_bytes - host.size_bytes < mmap.PAGESIZE
        assert host.identity[2] == host.mapping_size_bytes
    finally:
        host.close()


def test_shared_host_separates_full_and_fallback_registration(monkeypatch):
    suffix = "registration-phases-test"
    path = f"/dev/shm/sglang-dsa-kv-{suffix}.kv"
    if os.path.exists(path):
        os.unlink(path)

    events = []
    monkeypatch.setattr(dist, "get_rank", lambda _group: 0)
    monkeypatch.setattr(dist, "broadcast_object_list", lambda _value, **_kwargs: None)
    monkeypatch.setattr(dist, "barrier", lambda _group: events.append("barrier"))
    monkeypatch.setattr(
        "sglang.srt.layers.attention.dsa.host_kv_store.uuid.uuid4",
        lambda: SimpleNamespace(hex=suffix),
    )
    monkeypatch.setattr(
        "sglang.srt.layers.attention.dsa.host_kv_store."
        "HOST_REGISTER_FALLBACK_CHUNK_BYTES",
        4096,
    )

    class FullRegistrationFails:
        @staticmethod
        def dsa_dist_register_host_memory(tensor):
            events.append(f"register-{tensor.numel()}")
            if tensor.numel() > 4096:
                raise RuntimeError("injected full registration failure")

        @staticmethod
        def dsa_dist_host_device_pointer(tensor):
            return tensor.data_ptr()

        @staticmethod
        def dsa_dist_unregister_host_memory(_tensor):
            pass

    host = SharedRegisteredHostKV(
        rows=20,
        group=object(),
        ops=FullRegistrationFails(),
    )
    try:
        full = events.index(f"register-{host.mapping_size_bytes}")
        first_fallback = full + 2
        assert events[full + 1] == "barrier"
        assert events[first_fallback].startswith("register-")
        assert events[-1] == "barrier"
    finally:
        host.close()


def test_shared_host_fallback_registration_has_contiguous_uva(monkeypatch):
    torch.cuda.set_device(0)
    dist.init_process_group("gloo", init_method=_file_store(), rank=0, world_size=1)
    from sgl_kernel import flashmla_ops as _flashmla_ops  # noqa: F401

    fallback_bytes = 1 << 20
    monkeypatch.setattr(
        "sglang.srt.layers.attention.dsa.host_kv_store."
        "HOST_REGISTER_FALLBACK_CHUNK_BYTES",
        fallback_bytes,
    )

    class FullRegistrationFails:
        @staticmethod
        def dsa_dist_register_host_memory(tensor):
            if tensor.numel() > fallback_bytes:
                raise RuntimeError("injected full registration failure")
            torch.ops.sgl_kernel.dsa_dist_register_host_memory(tensor)

        @staticmethod
        def dsa_dist_host_device_pointer(tensor):
            return torch.ops.sgl_kernel.dsa_dist_host_device_pointer(tensor)

        @staticmethod
        def dsa_dist_unregister_host_memory(tensor):
            torch.ops.sgl_kernel.dsa_dist_unregister_host_memory(tensor)

    host = SharedRegisteredHostKV(
        rows=4096,
        group=dist.group.WORLD,
        ops=FullRegistrationFails(),
    )
    try:
        assert len(host._registered_tensors) == 3
        offset = 0
        for chunk in host._registered_tensors:
            pointer = torch.ops.sgl_kernel.dsa_dist_host_device_pointer(chunk)
            assert pointer == host.device_pointer + offset
            offset += chunk.numel()
    finally:
        host.close()
        dist.destroy_process_group()


def test_coordinator_rejects_unregistered_shared_host():
    torch.cuda.set_device(0)
    dist.init_process_group("gloo", init_method=_file_store(), rank=0, world_size=1)
    from sgl_kernel import flashmla_ops as _flashmla_ops  # noqa: F401

    host = SimpleNamespace(
        rows=4 * 64,
        tensor=torch.empty(4 * 64, 656, dtype=torch.uint8),
        device_pointer=None,
    )
    try:
        with pytest.raises(
            RuntimeError, match="Host KV must be registered before coordinator creation"
        ):
            DSACacheCoordinator(
                max_req_pool_slots=4,
                dummy_slots=2,
                host_rows=4 * 64,
                max_context=128,
                num_layers=1,
                world_size=2,
                q_heads=128,
                v_head_dim=128,
                device="cuda",
                group=dist.group.WORLD,
                collective_group=_NoopCollectiveFactory(),
                shared_host=host,
            )
    finally:
        dist.destroy_process_group()


def _make_lifecycle_coordinator(
    *,
    max_context=128,
    world_size=2,
    q_heads=128,
    host_pages=16,
    radix_enabled=False,
    logical_token_capacity=0,
):
    torch.cuda.set_device(0)
    dist.init_process_group("gloo", init_method=_file_store(), rank=0, world_size=1)
    from sgl_kernel import flashmla_ops as _flashmla_ops  # noqa: F401

    shared_host = SharedRegisteredHostKV(
        rows=2 * host_pages * 64,
        group=dist.group.WORLD,
        ops=torch.ops.sgl_kernel,
    )
    coordinator = DSACacheCoordinator(
        max_req_pool_slots=16,
        dummy_slots=4,
        host_rows=host_pages * 64,
        max_context=max_context,
        num_layers=2,
        world_size=world_size,
        q_heads=q_heads,
        v_head_dim=128,
        device="cuda",
        group=dist.group.WORLD,
        collective_group=_NoopCollectiveFactory(),
        shared_host=shared_host,
        distributed_prefill_chunk_size=8192 * world_size,
        radix_enabled=radix_enabled,
        logical_token_capacity=logical_token_capacity,
    )
    return coordinator, shared_host


@pytest.mark.parametrize("world_size", [1, 2, 4, 8])
def test_distributed_indexer_capacity_covers_shards_and_active_tails(world_size):
    assert (
        distributed_indexer_page_capacity(73_728, world_size, 128)
        == (73_728 + world_size - 1) // world_size + 128
    )


@pytest.mark.parametrize("world_size", [1, 2, 4, 8])
def test_graph_padding_shares_dummy_backing(world_size):
    coordinator, _ = _make_lifecycle_coordinator(
        world_size=world_size,
        host_pages=24,
    )
    try:
        real_host_pages = 23
        real_indexer_pages = distributed_indexer_page_capacity(
            real_host_pages, world_size, coordinator.max_running_requests
        )
        padding = slice(coordinator.dummy_slot_begin, coordinator.total_slots)

        assert coordinator.available_host_pages == real_host_pages
        assert coordinator.available_indexer_pages == real_indexer_pages
        assert coordinator.indexer_pool.size(1) == real_indexer_pages + 1
        assert torch.all(coordinator.host.host_locs[padding, 0] == real_host_pages)
        assert coordinator.resolve_host_row(coordinator.dummy_slot_begin, 0) == (
            real_host_pages * PAGE_SIZE
        )
        assert torch.all(coordinator.indexer_page_table[padding] == real_indexer_pages)
        assert torch.all(
            coordinator.decode.physical_slots[padding]
            == coordinator.decode.physical_slots[coordinator.dummy_slot_begin]
        )

        assert coordinator.decode_capacity == 4096 // world_size
        assert coordinator.decode.cache_tokens.shape[-1] == 4096 // world_size
        physical_stride = coordinator.decode_capacity + 1
        expected_rows = (
            ((coordinator.dummy_slot_begin + 1) * physical_stride + PAGE_SIZE - 1)
            // PAGE_SIZE
            * PAGE_SIZE
        )
        assert coordinator.device_pool.size(1) == expected_rows
    finally:
        coordinator.close()
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("world_size", "local_heads"), [(1, 64), (2, 32), (4, 16), (8, 8)]
)
def test_h64_decode_bucket_uses_model_head_shapes(
    world_size: int, local_heads: int
) -> None:
    coordinator, _shared_host = _make_lifecycle_coordinator(
        world_size=world_size, q_heads=64
    )
    try:
        bucket = coordinator.create_decode_bucket(4)
        state = bucket.graph_state
        assert bucket.full_q.shape == (4, 64, 576)
        assert bucket.merged_output.shape == (4, local_heads, 512)
        assert state.attention.out.shape == (4, 1, 64, 512)
        assert state.attention.lse.shape == (4, 1, 64)
        assert state.packed_shape.local_heads == local_heads
        if world_size == 1:
            assert state.attention.a2a is None
            assert (
                bucket.merged_output.data_ptr() == state.attention.out_decode.data_ptr()
            )
            assert bucket.collectives is None
        else:
            assert (
                state.attention.a2a.send_bytes.numel() == state.packed_shape.total_bytes
            )
    finally:
        coordinator.close()
        dist.destroy_process_group()


def _lifecycle_decode_batch(coordinator, batch_size=4):
    """Batch of req 5 plus padding rows, as graph buffers would present them."""
    bucket = coordinator.create_decode_bucket(batch_size)
    coordinator.num_real_reqs.fill_(1)
    forward_batch = SimpleNamespace(
        batch_size=batch_size,
        forward_mode=ForwardMode.DECODE,
        req_pool_indices=torch.tensor([5] + [0] * (batch_size - 1), device="cuda"),
        seq_lens=torch.tensor(
            [80] + [128] * (batch_size - 1), dtype=torch.int32, device="cuda"
        ),
    )
    return bucket, forward_batch


def test_decode_graph_maps_leased_rows_and_zeroes_padding():
    coordinator, _ = _make_lifecycle_coordinator()
    try:
        lease = coordinator.reserve_distributed_admission([5], [80], [128])[0]
        assert (lease.req_pool_idx, lease.epoch) == (5, 1)
        assert lease.reserved_length == 128
        assert coordinator.available_host_pages == 13
        coordinator.host.host_ready_lens[:, 5].fill_(80)

        bucket, forward_batch = _lifecycle_decode_batch(coordinator)
        outputs = bucket.graph_state.inputs
        coordinator.prepare_decode_step(forward_batch)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            coordinator.prepare_decode_step(forward_batch)
        graph.replay()
        torch.cuda.synchronize()

        assert outputs.metadata_status.item() == 0
        assert outputs.sequence_lengths.cpu().tolist() == [80, 1, 1, 1]
        assert outputs.request_indices.cpu().tolist() == [5, 17, 18, 19]
        assert bucket.graph_state.dli.local_token_counts.cpu().tolist() == [
            40,
            0,
            0,
            0,
        ]
        assert bucket.graph_state.dli.local_score_starts.cpu().tolist() == [0] * 4

        coordinator.num_real_reqs.zero_()
        coordinator.prepare_decode_step(forward_batch)
        torch.cuda.synchronize()
        assert outputs.sequence_lengths.cpu().tolist() == [1, 1, 1, 1]
        assert bucket.graph_state.dli.local_token_counts.cpu().tolist() == [0] * 4
    finally:
        coordinator.close()
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [1, 2, 4, 8])
def test_distributed_decode_graph_uses_dynamic_indexer_pages(world_size):
    radix_block_tokens = world_size * PAGE_SIZE
    coordinator, _ = _make_lifecycle_coordinator(
        max_context=2 * radix_block_tokens,
        world_size=world_size,
        host_pages=24,
    )
    try:
        coordinator.acquire(5, radix_block_tokens, radix_block_tokens)
        lease = coordinator.acquire(6, radix_block_tokens, radix_block_tokens)
        assert lease.req_pool_idx == 6
        assert lease.indexer_pages.tolist() == [1]

        forward_batch = SimpleNamespace(
            batch_size=1,
            forward_mode=ForwardMode.DECODE,
            req_pool_indices=torch.tensor([6], dtype=torch.int64, device="cuda"),
            seq_lens=torch.tensor(
                [world_size * 40 + 1], dtype=torch.int32, device="cuda"
            ),
        )
        bucket = coordinator.create_decode_bucket(1)
        coordinator.num_real_reqs.fill_(1)
        coordinator.prepare_decode_step(forward_batch)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            coordinator.prepare_decode_step(forward_batch)
        graph.replay()
        torch.cuda.synchronize()

        assert bucket.owner_page_table[0].cpu().tolist() == [1, -1]
        assert bucket.index_store_locs.item() == PAGE_SIZE + 40
    finally:
        coordinator.close()
        dist.destroy_process_group()


def test_distributed_page_counts_cover_radix_and_physical_boundaries():
    coordinator, _ = _make_lifecycle_coordinator(
        max_context=1025,
        world_size=8,
        host_pages=21,
    )
    cases = (
        (63, 1, 1),
        (64, 1, 1),
        (65, 2, 1),
        (511, 8, 1),
        (512, 8, 1),
        (513, 9, 2),
        (1023, 16, 2),
        (1024, 16, 2),
        (1025, 17, 3),
    )
    try:
        for length, host_pages, indexer_pages in cases:
            lease = coordinator.acquire(5, length, length)
            assert len(lease.host_pages) == host_pages
            assert len(lease.indexer_pages) == indexer_pages
            coordinator.release(5)
            torch.cuda.synchronize()
            coordinator.reclaim_completed_releases()
    finally:
        coordinator.close()
        dist.destroy_process_group()


def test_radix_resources_survive_slot_release_and_follow_tree_blocks():
    coordinator, _ = _make_lifecycle_coordinator(
        max_context=256,
        radix_enabled=True,
        logical_token_capacity=1024,
    )
    block_tokens = 2 * PAGE_SIZE
    canonical_locs = torch.arange(
        PAGE_SIZE,
        PAGE_SIZE + 2 * block_tokens,
        dtype=torch.int64,
        device="cuda",
    )
    try:
        first = coordinator.acquire(5, 2 * block_tokens, 2 * block_tokens)
        first_host = first.host_pages[:2].clone()
        first_indexer = first.indexer_pages[:1].clone()
        coordinator.publish_prefix(5, canonical_locs, block_tokens)
        coordinator.release(5)
        torch.cuda.synchronize()
        coordinator.reclaim_completed_releases()

        assert coordinator.available_host_pages == 13
        assert coordinator.available_indexer_pages == 22

        duplicate = coordinator.acquire(6, block_tokens, block_tokens)
        duplicate_host = duplicate.host_pages.clone()
        duplicate_indexer = duplicate.indexer_pages.clone()
        coordinator.publish_prefix(6, canonical_locs, block_tokens)
        assert torch.equal(duplicate.host_pages, first_host)
        assert torch.equal(duplicate.indexer_pages, first_indexer)
        assert not torch.equal(duplicate_host, duplicate.host_pages)
        assert not torch.equal(duplicate_indexer, duplicate.indexer_pages)
        coordinator.release(6)
        torch.cuda.synchronize()
        coordinator.reclaim_completed_releases()

        inherited = coordinator.acquire(
            7,
            block_tokens,
            2 * block_tokens,
            prefix_locs=canonical_locs[:block_tokens],
        )
        assert inherited.published_blocks == 1
        assert torch.equal(inherited.host_pages[:2], first_host)
        assert torch.equal(inherited.indexer_pages[:1], first_indexer)
        coordinator.release(7)
        torch.cuda.synchronize()
        coordinator.reclaim_completed_releases()

        coordinator.release_radix_blocks(canonical_locs[:block_tokens])
        torch.cuda.synchronize()
        coordinator.reclaim_completed_releases()
        assert coordinator.evicted_radix_blocks == 1
        assert coordinator.available_host_pages == 15
        assert coordinator.available_indexer_pages == 23
    finally:
        coordinator.close()
        dist.destroy_process_group()


def test_extend_publishes_fresh_kv_and_release_reclaims_slot():
    coordinator, _ = _make_lifecycle_coordinator()
    try:
        coordinator.reserve_distributed_admission([5], [80], [128])
        coordinator.host.host_ready_lens[:, 5].fill_(80)
        bucket, forward_batch = _lifecycle_decode_batch(coordinator)
        coordinator.prepare_decode_step(forward_batch)

        coordinator.extend(5, 81)
        assert coordinator.available_host_pages == 13
        forward_batch.seq_lens[0] = 81
        coordinator.prepare_decode_step(forward_batch)
        for layer_id in range(coordinator.num_layers):
            bucket.fresh_kv[layer_id].zero_()
            bucket.fresh_kv[layer_id, 0].copy_(
                torch.arange(656, dtype=torch.int64, device="cuda")
                .add_(layer_id)
                .remainder_(251)
                .to(torch.uint8)
            )
        coordinator.finish_decode_step(bucket)
        torch.cuda.synchronize()
        assert coordinator.host.host_ready_lens[:, 5].cpu().tolist() == [81, 81]
        final_host_row = coordinator.resolve_host_row(5, 80)
        for layer_id in range(coordinator.num_layers):
            if layer_id % coordinator.world_size == coordinator.rank:
                assert torch.equal(
                    coordinator.host_pool[layer_id, final_host_row],
                    bucket.fresh_kv[layer_id, 0].cpu(),
                )

        coordinator.record_decode_step_use()
        coordinator.release(5)
        assert coordinator.host.request_epoch[5].item() == -1

        reused = coordinator.acquire(5, 64)
        assert (reused.req_pool_idx, reused.epoch) == (5, 2)
        assert torch.all(coordinator.decode.cache_tokens[:, 5] == -1)
        coordinator.release(5)
    finally:
        coordinator.close()
        dist.destroy_process_group()


def test_unleased_request_reports_epoch_mismatch():
    coordinator, _ = _make_lifecycle_coordinator()
    try:
        bad_bucket = coordinator.create_decode_bucket(1)
        coordinator.num_real_reqs.fill_(1)
        coordinator.prepare_decode_step(
            SimpleNamespace(
                batch_size=1,
                req_pool_indices=torch.tensor([7], device="cuda"),
                seq_lens=torch.tensor([32], dtype=torch.int32, device="cuda"),
            )
        )
        torch.cuda.synchronize()
        assert bad_bucket.graph_state.inputs.metadata_status.item() == 2
        assert (
            bad_bucket.graph_state.inputs.request_indices.item()
            == coordinator.dummy_slot_begin
        )
    finally:
        coordinator.close()
        dist.destroy_process_group()


def test_decode_schedule_lens_match_graph_kernel_mapping():
    """The in-graph score schedule consumes prepare's owner lengths."""

    torch.cuda.set_device(0)
    dist.init_process_group("gloo", init_method=_file_store(), rank=0, world_size=1)
    import deep_gemm
    from sgl_kernel import flashmla_ops as _flashmla_ops  # noqa: F401

    shared_host = SharedRegisteredHostKV(
        rows=2 * 64 * 64,
        group=dist.group.WORLD,
        ops=torch.ops.sgl_kernel,
    )
    coordinator = DSACacheCoordinator(
        max_req_pool_slots=16,
        dummy_slots=4,
        host_rows=64 * 64,
        max_context=1024,
        num_layers=2,
        world_size=2,
        q_heads=128,
        v_head_dim=128,
        device="cuda",
        group=dist.group.WORLD,
        collective_group=_NoopCollectiveFactory(),
        shared_host=shared_host,
    )
    try:
        coordinator.reserve_distributed_admission(
            [1, 2, 5], [64, 1024, 1000], [1024, 1024, 1024]
        )

        bucket = coordinator.create_decode_bucket(4)
        backend = DSACacheAttentionBackend(
            SimpleNamespace(
                dsa_cache_coordinator=coordinator,
                kv_cache_dtype=torch.uint8,
                server_args=SimpleNamespace(enable_dsa_cache=True),
            )
        )
        buf_req_pool = torch.tensor([2, 5, 0, 0], device="cuda")
        buf_seq_lens = torch.tensor(
            [1024, 1000, 1, 1], dtype=torch.int32, device="cuda"
        )
        fb_view = SimpleNamespace(
            batch_size=4,
            forward_mode=ForwardMode.DECODE,
            req_pool_indices=buf_req_pool,
            seq_lens=buf_seq_lens,
        )
        backend.init_forward_metadata_out_graph(fb_view)
        assert coordinator.num_real_reqs.item() == 4
        coordinator.num_real_reqs.fill_(2)

        forward_batch = SimpleNamespace(
            batch_size=4,
            forward_mode=ForwardMode.DECODE,
            req_pool_indices=buf_req_pool,
            seq_lens=buf_seq_lens,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            coordinator.prepare_decode_step(forward_batch)
        graph.replay()
        torch.cuda.synchronize()

        owner_lengths = bucket.graph_state.dli.local_token_counts
        assert bucket.graph_state.inputs.metadata_status.item() == 0
        assert owner_lengths.cpu().tolist() == [512, 500, 0, 0]

        backend.init_forward_metadata_in_graph(forward_batch)
        torch.cuda.synchronize()
        assert backend.forward_metadata is bucket
        expected_schedule = deep_gemm.get_paged_mqa_logits_metadata(
            owner_lengths.view(-1, 1), PAGE_SIZE, coordinator.num_sms
        )
        assert torch.equal(bucket.score_schedule_metadata, expected_schedule)

        q = torch.randn(4, 1, 64, 128, device="cuda").to(torch.float8_e4m3fn)
        weights = torch.rand(4, 64, device="cuda", dtype=torch.float32)
        logits = deep_gemm.fp8_paged_mqa_logits(
            q,
            coordinator.indexer_pool[0].view(-1, 64, 1, 132),
            weights,
            owner_lengths.unsqueeze(1),
            bucket.owner_page_table,
            bucket.score_schedule_metadata,
            bucket.owner_page_table.size(1) * 64,
            clean_logits=False,
        )
        torch.cuda.synchronize()
        assert logits.shape == (4, bucket.owner_page_table.size(1) * 64)
    finally:
        coordinator.close()
        dist.destroy_process_group()


def _make_schedule_backend(coordinator):
    return DSACacheAttentionBackend(
        SimpleNamespace(
            dsa_cache_coordinator=coordinator,
            kv_cache_dtype=torch.uint8,
            server_args=SimpleNamespace(enable_dsa_cache=True),
        )
    )


def test_in_graph_score_schedule_replay_stability():
    """Prepare and schedule update replay at fixed addresses."""
    import deep_gemm

    coordinator, _ = _make_lifecycle_coordinator()
    try:
        coordinator.reserve_distributed_admission([5], [80], [128])
        bucket, forward_batch = _lifecycle_decode_batch(coordinator)
        backend = _make_schedule_backend(coordinator)

        def run_step():
            backend.init_forward_metadata_in_graph(forward_batch)
            torch.cuda.synchronize()
            fresh = deep_gemm.get_paged_mqa_logits_metadata(
                bucket.graph_state.dli.local_token_counts.view(-1, 1),
                PAGE_SIZE,
                coordinator.num_sms,
            )
            assert torch.equal(bucket.score_schedule_metadata, fresh)

        run_step()
        assert bucket.graph_state.dli.local_token_counts.cpu().tolist() == [
            40,
            0,
            0,
            0,
        ]

        coordinator.release(5)
        run_step()
        assert bucket.graph_state.dli.local_token_counts.cpu().tolist() == [0] * 4

        reused = coordinator.acquire(5, 64)
        assert (reused.req_pool_idx, reused.epoch) == (5, 2)
        forward_batch.seq_lens[0] = 64
        run_step()
        assert bucket.graph_state.dli.local_token_counts.cpu().tolist() == [
            32,
            0,
            0,
            0,
        ]

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            backend.init_forward_metadata_in_graph(forward_batch)
        torch.cuda.synchronize()
        schedule_ptr = bucket.score_schedule_metadata.data_ptr()

        forward_batch.seq_lens[0] = 96
        graph.replay()
        torch.cuda.synchronize()
        assert bucket.graph_state.inputs.metadata_status.item() == 0
        assert bucket.graph_state.dli.local_token_counts[0].item() == 48
        expected = deep_gemm.get_paged_mqa_logits_metadata(
            bucket.graph_state.dli.local_token_counts.view(-1, 1),
            PAGE_SIZE,
            coordinator.num_sms,
        )
        assert torch.equal(bucket.score_schedule_metadata, expected)

        bucket.score_schedule_metadata.fill_(-7)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(bucket.score_schedule_metadata, expected)

        backend.init_forward_metadata_in_graph(forward_batch)
        torch.cuda.synchronize()
        assert torch.equal(bucket.score_schedule_metadata, expected)

        alloc_before = torch.cuda.memory_allocated()
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == alloc_before
        assert bucket.score_schedule_metadata.data_ptr() == schedule_ptr
        assert torch.equal(bucket.score_schedule_metadata, expected)
    finally:
        coordinator.close()
        dist.destroy_process_group()


def test_decode_fresh_kv_pack_is_byte_exact_with_production_layout():
    torch.cuda.set_device(0)
    generator = torch.Generator(device="cuda").manual_seed(20260808)
    k_nope = torch.randn(
        (8, 1, 512), dtype=torch.bfloat16, device="cuda", generator=generator
    )
    k_rope = torch.randn(
        (8, 1, 64), dtype=torch.bfloat16, device="cuda", generator=generator
    )
    packed = torch.empty((8, 656), dtype=torch.uint8, device="cuda")
    quantize_k_cache_into(k_nope, k_rope, packed)
    expected_nope, expected_rope = quantize_k_cache_separate(k_nope, k_rope)
    expected = torch.cat((expected_nope.squeeze(1), expected_rope.squeeze(1)), dim=1)
    torch.testing.assert_close(packed, expected, rtol=0, atol=0)


def test_dsa_allocator_is_logical_only_with_single_free_group_radix_callback():
    torch.cuda.set_device(0)
    pool = DSACacheTokenToKVPool(
        size=64,
        page_size=64,
        kv_lora_rank=512,
        dtype=torch.uint8,
        qk_rope_head_dim=64,
        layer_num=1,
        device="cuda",
        index_head_dim=128,
        enable_memory_saver=False,
        kv_cache_dim=656,
        index_buf_size=64,
    )
    allocator = DSACacheTokenToKVPoolAllocator(
        size=1024,
        logical_size=512,
        page_size=64,
        dtype=torch.uint8,
        device="cuda",
        kvcache=pool,
        need_sort=False,
    )
    releaser_calls = []
    allocator.bind_radix_block_releaser(lambda locs: releaser_calls.append(locs.numel()))

    prefix_lens = torch.tensor([0], dtype=torch.int64, device="cuda")
    seq_lens = torch.tensor([384], dtype=torch.int64, device="cuda")
    logical = allocator.alloc_extend(
        prefix_lens,
        prefix_lens.cpu(),
        seq_lens,
        seq_lens.cpu(),
        torch.tensor([-1], dtype=torch.int64, device="cuda"),
        384,
    )
    assert logical is not None
    assert allocator.available_size() == 128
    assert torch.all(allocator.translate_loc_to_device(logical) == 0)

    allocator.free_group_begin()
    allocator.free(logical[:192])
    allocator.free(logical[192:])
    assert releaser_calls == []
    allocator.free_group_end()
    assert releaser_calls == [384]
    assert allocator.available_size() == 512

    too_big = allocator.alloc_extend(
        prefix_lens,
        prefix_lens.cpu(),
        torch.tensor([513], dtype=torch.int64, device="cuda"),
        torch.tensor([513], dtype=torch.int64),
        torch.tensor([-1], dtype=torch.int64, device="cuda"),
        513,
    )
    assert too_big is None
    assert allocator.available_size() == 512

    decode_loc = allocator.alloc_decode(
        torch.tensor([81], dtype=torch.int64, device="cuda"),
        torch.tensor([81], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64, device="cuda"),
    )
    assert decode_loc is not None


def test_postfill_admission_zero_hol_and_zero_gloo_all_reduce(monkeypatch):
    """Distributed PostfillOffloadAdmission completes short requests immediately
    while a long request still has inflight chunks, with zero dist.all_reduce."""
    all_reduce_calls = []
    monkeypatch.setattr(
        dist, "all_reduce", lambda *args, **kwargs: all_reduce_calls.append(args)
    )
    coordinator, _ = _make_lifecycle_coordinator(max_context=256, host_pages=16)
    try:
        req_to_token = torch.arange(16 * 256, dtype=torch.int32, device="cuda").view(
            16, 256
        )
        freed = []
        pool_freed = []
        admission = PostfillOffloadAdmission(
            coordinator=coordinator,
            req_to_token_pool=SimpleNamespace(
                req_to_token=req_to_token, free=lambda req: pool_freed.append(req)
            ),
            token_allocator=SimpleNamespace(
                available_size=lambda: 1024, free=lambda locs: freed.append(locs.numel())
            ),
            producer_stream=torch.cuda.current_stream(coordinator.device),
            tree_cache=None,
        )

        def make_req(slot, length):
            return SimpleNamespace(
                req_pool_idx=slot,
                fill_len=length,
                origin_input_ids=[0] * length,
                output_ids=[],
                sampling_params=SimpleNamespace(max_new_tokens=16),
                cache_protected_len=0,
                prefix_indices=torch.empty(0, dtype=torch.int64, device="cuda"),
                dsa_cache_admission_pending=False,
                dsa_cache_release_owned=False,
            )

        long_req = make_req(1, 128)
        short_req = make_req(2, 64)
        admission.on_distributed_prefill_launch([long_req, short_req])
        admission.on_prefill_chunks([(long_req, False), (short_req, True)])

        # Short request is immediately ready without waiting for long_req!
        assert admission.poll_ready() == [short_req]
        assert not short_req.dsa_cache_admission_pending
        assert long_req.dsa_cache_admission_pending
        assert all_reduce_calls == []

        # Abort long_req cleanly releases its lease and logical tokens.
        assert admission.abort(long_req) is True
        assert not admission.has_pending()
        assert 1 not in coordinator._leases
        assert freed == [128]
        assert pool_freed == [long_req]
    finally:
        coordinator.close()
        dist.destroy_process_group()


def test_backend_binds_fixed_metadata_and_finishes_after_last_layer():
    import deep_gemm

    torch.cuda.set_device(0)
    bucket = SimpleNamespace(
        score_schedule_metadata=torch.empty(
            (deep_gemm.get_num_sms() + 1, 2), dtype=torch.int32, device="cuda"
        ),
        full_q=torch.empty((4, 128, 576), dtype=torch.bfloat16, device="cuda"),
        graph_state=SimpleNamespace(
            dli=SimpleNamespace(
                local_token_counts=torch.tensor(
                    [65, 0, 0, 0], dtype=torch.int32, device="cuda"
                )
            )
        ),
    )

    class FakeCoordinator:
        world_size = 2
        rank = 0
        num_layers = 2
        finished = False
        decoded = None

        def create_decode_bucket(self, batch_size):
            assert batch_size == 4
            return bucket

        def prepare_decode_step(self, forward_batch):
            return bucket

        def decode_layer(self, decode_bucket, layer_id, q, scores, k, k_rope, **kwargs):
            assert decode_bucket is bucket
            self.decoded = (layer_id, q.clone(), scores, k, k_rope, kwargs)
            return torch.zeros((4, 64, 512), dtype=torch.bfloat16, device="cuda")

        def finish_decode_step(self, decode_bucket):
            assert decode_bucket is bucket
            self.finished = True

    coordinator = FakeCoordinator()
    coordinator.num_real_reqs = torch.zeros(1, dtype=torch.int32, device="cuda")
    backend = DSACacheAttentionBackend(
        SimpleNamespace(
            dsa_cache_coordinator=coordinator,
            kv_cache_dtype=torch.uint8,
            server_args=SimpleNamespace(enable_dsa_cache=True),
        )
    )
    forward_batch = SimpleNamespace(
        batch_size=4,
        forward_mode=ForwardMode.DECODE,
        req_pool_indices=torch.tensor([0, 1, 1, 1], device="cuda"),
        seq_lens=torch.tensor([129, 129, 129, 129], device="cuda"),
    )
    backend.init_forward_metadata_out_graph(forward_batch)
    assert coordinator.num_real_reqs.item() == 4
    backend.init_forward_metadata_out_graph(
        SimpleNamespace(batch_size=4, forward_mode=ForwardMode.IDLE)
    )
    assert coordinator.num_real_reqs.item() == 0
    backend.init_forward_metadata_out_graph(forward_batch)
    backend.init_forward_metadata_in_graph(forward_batch)
    assert backend.forward_metadata is bucket
    expected_schedule = deep_gemm.get_paged_mqa_logits_metadata(
        bucket.graph_state.dli.local_token_counts.view(-1, 1),
        PAGE_SIZE,
        deep_gemm.get_num_sms(),
    )
    assert torch.equal(bucket.score_schedule_metadata, expected_schedule)

    q = torch.randn((4, 128, 512), dtype=torch.bfloat16, device="cuda")
    q_rope = torch.randn((4, 128, 64), dtype=torch.bfloat16, device="cuda")
    k = torch.randn((4, 1, 512), dtype=torch.bfloat16, device="cuda")
    k_rope = torch.randn((4, 1, 64), dtype=torch.bfloat16, device="cuda")
    scores = torch.randn((4, 65), dtype=torch.float32, device="cuda")
    output = backend.forward_decode(
        q,
        k,
        k,
        SimpleNamespace(layer_id=1, scaling=0.1352337788608801),
        forward_batch,
        q_rope=q_rope,
        k_rope=k_rope,
        topk_indices=scores,
        reuse_selection=True,
    )
    torch.testing.assert_close(bucket.full_q[:, :, :512], q)
    torch.testing.assert_close(bucket.full_q[:, :, 512:], q_rope)
    assert output.shape == (4, 64 * 512)
    assert coordinator.decoded[0] == 1
    assert coordinator.decoded[-1]["softmax_scale"] == pytest.approx(0.1352337788608801)
    assert coordinator.decoded[-1]["reuse_selection"] is True
    assert coordinator.finished


def _shared_host_worker(rank: int, world_size: int, init_method: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=world_size
    )
    from sgl_kernel import flashmla_ops as _flashmla_ops  # noqa: F401

    coordinator = DSACacheCoordinator(
        max_req_pool_slots=4,
        dummy_slots=2,
        host_rows=8 * 64,
        max_context=128,
        num_layers=1,
        world_size=world_size,
        q_heads=128,
        v_head_dim=128,
        device=f"cuda:{rank}",
        group=dist.group.WORLD,
        collective_group=_NoopCollectiveFactory(),
    )
    identities = [None] * world_size
    dist.all_gather_object(identities, coordinator.shared_host.identity)
    assert len(set(identities)) == 1
    assert not coordinator.shared_host.path.exists()

    coordinator.reserve_distributed_admission([1], [65], [65])
    first_host_row = coordinator.resolve_host_row(1, 0)
    if rank == 0:
        coordinator.host_pool[0, first_host_row, 0] = 123
    dist.barrier()
    assert int(coordinator.host_pool[0, first_host_row, 0]) == 123
    coordinator.release(1)
    coordinator.close()
    dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")
def test_shared_host_is_one_unlinked_inode_on_all_ranks():
    mp.spawn(
        _shared_host_worker,
        args=(2, _file_store()),
        nprocs=2,
        join=True,
    )


def test_prefill_accumulates_layer0_error_and_reuses_single_workspace():
    """A1 + C2: layer-0 Host-staging error is not overwritten by layer 1, and
    the single high-water-mark PrefillWorkspace is reused across shrinking shapes."""
    coordinator, _ = _make_lifecycle_coordinator(
        max_context=512,
        world_size=1,
        host_pages=32,
    )
    try:
        coordinator.reserve_distributed_admission([1, 2], [64, 64], [128, 128])
        executor = coordinator._distributed_prefill()
        fb_big = SimpleNamespace(
            extend_prefix_lens_cpu=[0, 0],
            extend_seq_lens_cpu=[64, 64],
            req_pool_indices=torch.tensor([1, 2], dtype=torch.int64, device="cuda"),
            req_pool_indices_cpu=torch.tensor([1, 2], dtype=torch.int32),
        )
        state_big = coordinator.prepare_prefill_step(fb_big)
        ws_first = executor._cache_workspace_instance
        assert ws_first is not None

        fb_small = SimpleNamespace(
            extend_prefix_lens_cpu=[0],
            extend_seq_lens_cpu=[32],
            req_pool_indices=torch.tensor([1], dtype=torch.int64, device="cuda"),
            req_pool_indices_cpu=torch.tensor([1], dtype=torch.int32),
        )
        state_small = coordinator.prepare_prefill_step(fb_small)
        assert executor._cache_workspace_instance is ws_first

        coordinator.host.host_ready_lens[0, 1] = 16
        q_local = torch.randn((32, 128, 576), dtype=torch.bfloat16, device="cuda") * 0.1
        k_nope = torch.randn((32, 512), dtype=torch.bfloat16, device="cuda") * 0.1
        k_rope = torch.randn((32, 64), dtype=torch.bfloat16, device="cuda") * 0.1
        scores = torch.randn((32, 32), dtype=torch.float32, device="cuda")
        executor.pack_score_block(state_small, scores, 0)
        proj = lambda x: x[:, :, :128].contiguous()
        coordinator.prefill_layer(
            state_small, 0, q_local, k_nope, k_rope, proj, softmax_scale=0.135
        )
        coordinator.prefill_layer(
            state_small, 1, q_local, k_nope, k_rope, proj,
            reuse_selection=True, softmax_scale=0.135,
        )
        assert state_small.workspace.host_status.item() == 0
        assert state_small.accum_host_status.item() != 0
        with pytest.raises(RuntimeError):
            coordinator.finish_prefill_step(state_small)
    finally:
        coordinator.close()
        dist.destroy_process_group()


def test_eager_decode_bucket_exceeding_graph_max_bs_shares_backing_pool():
    """Out-of-graph eager Decode buckets (> cuda_graph_max_bs) must fit in
    reserved dummy slots and slice from the shared backing pool."""
    torch.cuda.set_device(0)
    dist.init_process_group("gloo", init_method=_file_store(), rank=0, world_size=1)
    from sgl_kernel import flashmla_ops as _flashmla_ops  # noqa: F401

    shared_host = SharedRegisteredHostKV(
        rows=2 * 16 * 64,
        group=dist.group.WORLD,
        ops=torch.ops.sgl_kernel,
    )
    coordinator = DSACacheCoordinator(
        max_req_pool_slots=9,
        dummy_slots=8,
        host_rows=16 * 64,
        max_context=128,
        num_layers=2,
        world_size=2,
        q_heads=128,
        v_head_dim=128,
        device="cuda",
        group=dist.group.WORLD,
        collective_group=_NoopCollectiveFactory(),
        shared_host=shared_host,
    )
    try:
        backend = DSACacheAttentionBackend(
            SimpleNamespace(
                dsa_cache_coordinator=coordinator,
                kv_cache_dtype=torch.uint8,
                server_args=SimpleNamespace(enable_dsa_cache=True),
            )
        )
        # Simulate CUDA Graph capture capped at bs=2 while max_running_requests=8.
        backend.init_cuda_graph_state(max_bs=2, max_num_tokens=2)
        assert coordinator._decode_bucket_pool.max_bs == 8

        graph_bucket = coordinator.create_decode_bucket(2)
        eager_bucket = coordinator.create_decode_bucket(5)
        assert eager_bucket.full_q.data_ptr() == graph_bucket.full_q.data_ptr()
        assert eager_bucket.fresh_kv.data_ptr() == graph_bucket.fresh_kv.data_ptr()
        assert (
            eager_bucket.graph_state.attention.o_accum.data_ptr()
            == graph_bucket.graph_state.attention.o_accum.data_ptr()
        )
    finally:
        coordinator.close()
        dist.destroy_process_group()


def test_lazy_decode_bucket_pool_covers_full_max_decode_batch_size():
    """Without CUDA Graph init (--disable-cuda-graph), the first small bucket
    must still size the shared pool to max_decode_batch_size."""
    coordinator, _ = _make_lifecycle_coordinator()
    try:
        small = coordinator.create_decode_bucket(1)
        large = coordinator.create_decode_bucket(4)
        assert coordinator._decode_bucket_pool.max_bs == coordinator.max_decode_batch_size
        assert large.full_q.data_ptr() == small.full_q.data_ptr()
        assert large.fresh_kv.data_ptr() == small.fresh_kv.data_ptr()
    finally:
        coordinator.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
