from __future__ import annotations

import pytest
import torch

import distributed.decode_graph as decode_graph
from flash_mla import cuda
from tests._dli_reference import mix32_reference, partition_topk_reference
from tests._packed_a2a_helper import PackedA2AShape, merge_packed_a2a, pack_a2a

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_decode_graph_state_has_an_injected_op_provider() -> None:
    class InjectedOps:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def _dsa_cache_decode_workspace_config(self, _anchor, _q_heads):
            self.calls.append("workspace_config")
            return [1, 1, 1]

        def _dsa_cache_decode_prepare_metadata(
            self, _sequence_lengths, scheduler, splits, _width, _q_heads
        ) -> None:
            self.calls.append("prepare_metadata")
            scheduler.zero_()
            splits.zero_()

    ops = InjectedOps()
    state = decode_graph.DecodeGraphState.allocate(
        batch_bucket=1,
        max_context=64,
        world_size=2,
        q_heads=128,
        rank=0,
        device=torch.device("cuda"),
        ops=ops,
    )

    assert state.ops is ops
    assert ops.calls == ["workspace_config", "prepare_metadata"]


@pytest.mark.parametrize(
    ("q_heads", "world_size"),
    [(128, 1), (128, 2), (64, 2), (64, 4), (64, 8)],
)
def test_decode_graph_buffers_follow_query_heads(q_heads: int, world_size: int) -> None:
    batch = 8
    state = decode_graph.DecodeGraphState.allocate(
        batch_bucket=batch,
        max_context=64,
        world_size=world_size,
        q_heads=q_heads,
        rank=0,
        device=torch.device("cuda"),
    )

    num_splits = state.attention.lse_accum.size(0)
    expected_sm_parts = max(
        torch.cuda.get_device_properties(0).multi_processor_count // (q_heads // 64),
        1,
    )
    assert state.attention.tile_scheduler_metadata.size(0) == expected_sm_parts
    assert num_splits == batch + expected_sm_parts
    assert state.attention.out.shape == (batch, 1, q_heads, 512)
    assert state.attention.lse.shape == (batch, 1, q_heads)
    assert state.attention.lse_accum.shape == (num_splits, 1, q_heads)
    assert state.attention.o_accum.shape == (num_splits, 1, q_heads, 512)
    assert state.packed_shape.local_heads == q_heads // world_size
    if world_size == 1:
        assert state.attention.a2a is None
        assert (
            state.dli.recv_candidates.data_ptr()
            == state.dli.send_candidates.data_ptr()
        )
        assert (
            state.dli.valid_lengths.data_ptr()
            == state.dli.query_candidate_lengths.data_ptr()
        )
        assert state.make_collective_plans(object()) is None
    else:
        assert state.attention.a2a.send_bytes.numel() == state.packed_shape.total_bytes
        assert state.attention.a2a.recv_bytes.numel() == state.packed_shape.total_bytes


def test_decode_graph_required_bindings_are_exported() -> None:
    assert hasattr(cuda, "_dsa_cache_decode_workspace_config")
    assert hasattr(cuda, "_dsa_cache_decode_prepare_metadata")
    assert hasattr(cuda, "_dsa_cache_decode_fill")
    assert hasattr(cuda, "_dsa_cache_decode_preallocated")


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_fused_selection_partition_matches_reference(world_size: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(1702)
    topk = torch.randperm(32768, generator=generator, device="cuda")[:2048]
    topk = topk.to(torch.int32).view(1, 2048)
    candidates = torch.zeros((world_size * 2048, 2), dtype=torch.int32, device="cuda")
    candidates[:2048, 1].copy_(topk[0])
    recv_offsets = (
        torch.arange(world_size, dtype=torch.int32, device="cuda") * 2048
    ).view(world_size, 1)
    source_offsets = torch.full((world_size, 1), 2048, dtype=torch.int32, device="cuda")
    source_offsets[0, 0] = 0
    candidate_lengths = torch.tensor([2048], dtype=torch.int32, device="cuda")
    width = 2048 // world_size
    payload = torch.empty((world_size, 1, width + 1), dtype=torch.int32, device="cuda")
    cuda.dsa_dist_select_partition_topk(
        candidates,
        recv_offsets,
        source_offsets,
        candidate_lengths,
        payload,
        world_size,
    )
    expected_positions, expected_lengths = partition_topk_reference(topk, world_size)
    torch.testing.assert_close(
        payload[:, :, :width], expected_positions, rtol=0, atol=0
    )
    torch.testing.assert_close(payload[:, :, width], expected_lengths, rtol=0, atol=0)


@pytest.mark.parametrize("world_size", [1, 2, 4, 8])
def test_decode_graph_uses_fixed_partition_and_cache_capacity(world_size: int) -> None:
    state = decode_graph.DecodeGraphState.allocate(
        batch_bucket=1,
        max_context=64,
        world_size=world_size,
        q_heads=128 if world_size == 2 else 64,
        rank=0,
        device=torch.device("cuda"),
    )
    assert state.partition_width == 2048 // world_size
    assert state.cache_capacity == 4096 // world_size
    assert state.cache_workspace.physical_topk.shape == (
        1,
        1,
        2048 // world_size,
    )
    assert state.dli.rank_topk.is_contiguous()
    if world_size == 1:
        assert state.dli.partitioned_payload.data_ptr() == state.dli.rank_topk.data_ptr()


@pytest.mark.parametrize("world_size", [1, 2, 4, 8])
def test_decode_metadata_is_materialized_entirely_on_gpu(world_size: int) -> None:
    device = torch.device("cuda")
    sequence_lengths_cpu = [0, 1, 17, 4097, 8192, 65_537, 9]
    batch = len(sequence_lengths_cpu)
    num_real = 6
    sequence_lengths = torch.tensor(
        sequence_lengths_cpu, dtype=torch.int32, device=device
    )
    num_real_requests = torch.tensor([num_real], dtype=torch.int32, device=device)
    base, remainder = divmod(batch, world_size)

    for rank in range(world_size):
        reducer_counts = [base + int(peer < remainder) for peer in range(world_size)]
        reducer_offset = sum(reducer_counts[:rank])
        local_reducer_queries = reducer_counts[rank]
        local_counts = torch.empty(batch, dtype=torch.int32, device=device)
        score_starts = torch.empty_like(local_counts)
        source_offsets = torch.empty(
            (world_size, local_reducer_queries), dtype=torch.int32, device=device
        )
        total_candidates = torch.empty(
            local_reducer_queries, dtype=torch.int32, device=device
        )

        cuda._dsa_dist_materialize_decode_metadata(
            sequence_lengths,
            num_real_requests,
            local_counts,
            score_starts,
            source_offsets,
            total_candidates,
            rank,
            world_size,
            reducer_offset,
        )
        torch.cuda.synchronize()

        active_lengths = sequence_lengths_cpu[:num_real] + [0] * (batch - num_real)
        expected_counts = [
            max(length + world_size - 1 - rank, 0) // world_size
            for length in active_lengths
        ]
        expected_starts: list[int] = []
        running = 0
        for count in expected_counts:
            expected_starts.append(running)
            running += count
        assert local_counts.tolist() == expected_counts
        assert score_starts.tolist() == expected_starts
        for local_query in range(local_reducer_queries):
            query = reducer_offset + local_query
            source_counts = [
                min(
                    max(active_lengths[query] + world_size - 1 - source, 0)
                    // world_size,
                    2048,
                )
                for source in range(world_size)
            ]
            running = 0
            for source, source_count in enumerate(source_counts):
                assert int(source_offsets[source, local_query]) == running
                running += source_count
            assert int(total_candidates[local_query]) == running


@pytest.mark.parametrize("world_size,rank", [(1, 0), (2, 0), (4, 2), (8, 7)])
def test_sglang_decode_step_metadata_is_one_graph_safe_gpu_op(
    world_size: int, rank: int
) -> None:
    device = torch.device("cuda")
    batch = 5
    local_queries = 1
    reducer_offset = rank if rank < batch else batch
    if reducer_offset == batch:
        local_queries = 0
    owner_pages = (65536 // world_size + 63) // 64
    req_pool_indices = torch.tensor([3, 9, 5, 0, 0], device=device)
    sequence_lengths = torch.tensor(
        [4096, 17, 65, 65536, 65536], dtype=torch.int32, device=device
    )
    num_real = torch.tensor([3], dtype=torch.int32, device=device)
    dummy_begin = 16
    epochs = torch.zeros(dummy_begin + batch, dtype=torch.int32, device=device)
    epochs[[3, 9, 5]] = torch.tensor([7, 11, 13], dtype=torch.int32, device=device)
    epochs[dummy_begin:] = 1
    indexer_page_table = torch.arange(
        (dummy_begin + batch) * owner_pages,
        dtype=torch.int32,
        device=device,
    ).view(dummy_begin + batch, owner_pages)
    indexer_page_table.add_(37)
    mapped = torch.empty(batch, dtype=torch.int32, device=device)
    request_indices = torch.empty_like(mapped)
    local_counts = torch.empty_like(mapped)
    score_starts = torch.empty_like(mapped)
    source_offsets = torch.empty(
        (world_size, local_queries), dtype=torch.int32, device=device
    )
    candidate_lengths = torch.empty(local_queries, dtype=torch.int32, device=device)
    owner_page_table = torch.empty(
        (batch, owner_pages), dtype=torch.int32, device=device
    )
    store_locs = torch.empty(batch, dtype=torch.int64, device=device)
    status = torch.empty(1, dtype=torch.int32, device=device)

    def run() -> None:
        cuda._dsa_dist_prepare_sglang_decode_step(
            req_pool_indices,
            sequence_lengths,
            num_real,
            epochs,
            indexer_page_table,
            mapped,
            request_indices,
            local_counts,
            score_starts,
            source_offsets,
            candidate_lengths,
            owner_page_table,
            store_locs,
            status,
            dummy_begin,
            rank,
            world_size,
            reducer_offset,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    graph.replay()
    torch.cuda.synchronize()

    assert status.item() == 0
    assert mapped.tolist() == [4096, 17, 65, 1, 1]
    assert request_indices.tolist() == [3, 9, 5, 19, 20]
    active_lengths = [4096, 17, 65, 0, 0]
    expected_local = [
        max(length + world_size - 1 - rank, 0) // world_size
        for length in active_lengths
    ]
    assert local_counts.tolist() == expected_local
    assert score_starts.tolist() == [0] * batch
    for query, request in enumerate(request_indices.tolist()):
        assert owner_page_table[query, 0].item() == int(indexer_page_table[request, 0])
    for query, length in enumerate(active_lengths[:3]):
        logical_position = length - 1
        expected = (
            int(
                indexer_page_table[
                    request_indices[query],
                    logical_position // world_size // 64,
                ]
            )
            * 64
            + logical_position // world_size % 64
            if logical_position % world_size == rank
            else -1
        )
        assert store_locs[query].item() == expected
    assert store_locs[3:].tolist() == [-1, -1]


@pytest.mark.parametrize(("world_size", "rank"), [(1, 0), (4, 2)])
def test_decode_candidate_pack_derives_logical_positions_without_workspace(
    world_size: int, rank: int
) -> None:
    device = torch.device("cuda")
    sequence_lengths = [17, 10_003, 5_001]
    num_real = 2
    batch = len(sequence_lengths)
    counts = [
        max(length + world_size - 1 - rank, 0) // world_size if query < num_real else 0
        for query, length in enumerate(sequence_lengths)
    ]
    starts: list[int] = []
    running = 0
    for count in counts:
        starts.append(running)
        running += count
    width = running
    generator = torch.Generator(device=device).manual_seed(20260808)
    scores = torch.full((batch, width), -torch.inf, device=device)
    logical_positions = torch.full((width,), -1, dtype=torch.int32, device=device)
    for query, (start, count) in enumerate(zip(starts, counts, strict=True)):
        scores[query, start : start + count] = torch.randn(
            count, generator=generator, device=device
        )
        logical_positions[start : start + count] = (
            torch.arange(count, dtype=torch.int32, device=device) * world_size + rank
        )

    lengths = torch.tensor(counts, dtype=torch.int32, device=device)
    score_starts = torch.tensor(starts, dtype=torch.int32, device=device)
    send_offsets = torch.arange(batch, dtype=torch.int32, device=device) * 2048
    candidate_lengths = lengths.clamp_max(2048)
    legacy = torch.full((batch * 2048, 2), -1, dtype=torch.int32, device=device)
    graph_ready = torch.full_like(legacy, -1)
    cuda.dsa_dist_pack_local_topk_candidates(
        scores,
        lengths,
        score_starts,
        logical_positions,
        send_offsets,
        candidate_lengths,
        legacy,
    )
    cuda._dsa_dist_pack_decode_topk_candidates(
        scores,
        lengths,
        score_starts,
        graph_ready,
        rank,
        world_size,
    )
    torch.cuda.synchronize()

    for query, count in enumerate(counts):
        take = min(count, 2048)
        begin = query * 2048
        legacy_slice = legacy[begin : begin + take]
        graph_slice = graph_ready[begin : begin + take]
        legacy_order = legacy_slice[:, 1].argsort()
        graph_order = graph_slice[:, 1].argsort()
        torch.testing.assert_close(
            graph_slice[graph_order], legacy_slice[legacy_order], rtol=0, atol=0
        )


def test_candidate_pack_and_exact_global_topk() -> None:
    device = torch.device("cuda")
    world_size = 2
    lengths_cpu = [0, 3000, 5000]
    num_queries = len(lengths_cpu)
    capacity = 2048
    source_buffers: list[torch.Tensor] = []
    candidate_counts: list[list[int]] = []
    for rank in range(world_size):
        positions = torch.arange(
            rank, max(lengths_cpu), world_size, dtype=torch.int32, device=device
        )
        counts = [
            max(0, (length + world_size - 1 - rank) // world_size)
            for length in lengths_cpu
        ]
        candidate_lengths = [min(count, capacity) for count in counts]
        width = positions.numel()
        scores = torch.full(
            (num_queries, width), -torch.inf, dtype=torch.float32, device=device
        )
        for query, count in enumerate(counts):
            scores[query, :count] = positions[:count].float()
        packed = torch.full(
            (num_queries * capacity, 2), -1, dtype=torch.int32, device=device
        )
        packed[:, 0].fill_(-0x800000)
        cuda.dsa_dist_pack_local_topk_candidates(
            scores,
            torch.tensor(counts, dtype=torch.int32, device=device),
            torch.zeros(num_queries, dtype=torch.int32, device=device),
            positions,
            torch.arange(num_queries, dtype=torch.int32, device=device) * capacity,
            torch.tensor(candidate_lengths, dtype=torch.int32, device=device),
            packed,
        )
        source_buffers.append(packed)
        candidate_counts.append(candidate_lengths)

    recv = torch.cat(source_buffers)
    recv_offsets = (
        torch.arange(world_size * num_queries, dtype=torch.int32, device=device).view(
            world_size, num_queries
        )
        * capacity
    )
    counts = torch.tensor(candidate_counts, dtype=torch.int32, device=device)
    source_offsets = torch.zeros_like(counts)
    source_offsets[1:] = torch.cumsum(counts[:-1], dim=0)
    total_lengths = counts.sum(dim=0, dtype=torch.int32)
    actual = torch.empty((num_queries, capacity), dtype=torch.int32, device=device)
    cuda.dsa_dist_select_global_topk(
        recv, recv_offsets, source_offsets, total_lengths, actual
    )
    torch.cuda.synchronize()
    for query, length in enumerate(lengths_cpu):
        take = min(length, capacity)
        expected = torch.arange(length - take, length, dtype=torch.int32, device=device)
        torch.testing.assert_close(
            actual[query, :take].sort().values, expected, rtol=0, atol=0
        )
        assert bool(torch.all(actual[query, take:] == -1))


def test_candidate_pack_initializes_invalid_suffix_in_one_launch() -> None:
    device = torch.device("cuda")
    width = 4096
    lengths = torch.tensor([0, 17, width], dtype=torch.int32, device=device)
    positions = torch.arange(width, dtype=torch.int32, device=device)
    scores = torch.arange(width, dtype=torch.float32, device=device).expand(3, -1)
    packed = torch.empty((3 * 2048, 2), dtype=torch.int32, device=device)

    cuda.dsa_dist_pack_local_topk_candidates(
        scores,
        lengths,
        torch.zeros(3, dtype=torch.int32, device=device),
        positions,
        torch.arange(3, dtype=torch.int32, device=device) * 2048,
        lengths.clamp_max(2048),
        packed,
    )
    torch.cuda.synchronize()

    rows = packed.view(3, 2048, 2)
    assert bool(torch.all(rows[0, :, 0] == -0x800000))
    assert bool(torch.all(rows[0, :, 1] == -1))
    torch.testing.assert_close(
        rows[1, :17, 1], torch.arange(17, dtype=torch.int32, device=device)
    )
    assert bool(torch.all(rows[1, 17:, 0] == -0x800000))
    assert bool(torch.all(rows[1, 17:, 1] == -1))
    assert bool(torch.all(rows[2, :, 1] >= 0))
    assert rows[2, :, 1].unique().numel() == 2048


@pytest.mark.parametrize("length", [16_384, 524_288])
def test_candidate_pack_handles_large_coarse_threshold_bucket(length: int) -> None:
    device = torch.device("cuda")
    positions = torch.arange(length, dtype=torch.int32, device=device)
    scores = (1.0 + positions.to(torch.float32) * torch.finfo(torch.float32).eps).view(
        1, length
    )
    packed = torch.empty((2048, 2), dtype=torch.int32, device=device)
    cuda.dsa_dist_pack_local_topk_candidates(
        scores,
        torch.tensor([length], dtype=torch.int32, device=device),
        torch.zeros(1, dtype=torch.int32, device=device),
        positions,
        torch.zeros(1, dtype=torch.int32, device=device),
        torch.tensor([2048], dtype=torch.int32, device=device),
        packed,
    )
    torch.cuda.synchronize()
    expected = torch.arange(length - 2048, length, dtype=torch.int32, device=device)
    torch.testing.assert_close(packed[:, 1].sort().values, expected, rtol=0, atol=0)


def test_candidate_pack_uses_independent_request_local_ranges() -> None:
    device = torch.device("cuda")
    width = 10
    scores = torch.full((2, width), -torch.inf, dtype=torch.float32, device=device)
    scores[0, :4] = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device)
    scores[1, 4:10] = torch.tensor([6.0, 5.0, 4.0, 3.0, 2.0, 1.0], device=device)
    logical = torch.tensor(
        [0, 2, 4, 6, 0, 2, 4, 6, 8, 10], dtype=torch.int32, device=device
    )
    packed = torch.empty((2 * 2048, 2), dtype=torch.int32, device=device)
    packed[:, 0].fill_(-0x800000)
    packed[:, 1].fill_(-1)
    cuda.dsa_dist_pack_local_topk_candidates(
        scores,
        torch.tensor([4, 6], dtype=torch.int32, device=device),
        torch.tensor([0, 4], dtype=torch.int32, device=device),
        logical,
        torch.tensor([0, 2048], dtype=torch.int32, device=device),
        torch.tensor([4, 6], dtype=torch.int32, device=device),
        packed,
    )
    torch.cuda.synchronize()
    assert packed[:4, 1].tolist() == [0, 2, 4, 6]
    assert packed[2048:2054, 1].tolist() == [0, 2, 4, 6, 8, 10]


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_global_topk_handles_large_coarse_threshold_bucket(world_size: int) -> None:
    device = torch.device("cuda")
    source_width = 2048
    total = world_size * source_width
    positions = torch.arange(total, dtype=torch.int32, device=device)
    scores = 1.0 + positions.to(torch.float32) * torch.finfo(torch.float32).eps
    candidates = torch.stack((scores.view(torch.int32), positions), dim=1)
    offsets = (
        torch.arange(world_size, dtype=torch.int32, device=device).view(world_size, 1)
        * source_width
    )
    candidate_lengths = torch.full((1,), total, dtype=torch.int32, device=device)
    output = torch.empty((1, 2048), dtype=torch.int32, device=device)
    cuda.dsa_dist_select_global_topk(
        candidates,
        offsets,
        offsets.clone(),
        candidate_lengths,
        output,
    )
    torch.cuda.synchronize()
    expected = torch.arange(total - 2048, total, dtype=torch.int32, device=device)
    torch.testing.assert_close(output[0].sort().values, expected, rtol=0, atol=0)


def test_global_topk_cutoff_fill_cannot_displace_strictly_greater_score() -> None:
    """Cutoff-bin fill must not race a greater score for the last slot."""
    device = torch.device("cuda")
    source_width = 2048
    # Reproduce the W2 sharding at global length 81903. All candidates overflow
    # FP16, and the exact cutoff falls between an even and an odd source rank.
    even = torch.arange(77808, 81903, 2, dtype=torch.int32, device=device)
    odd = torch.arange(77807, 81903, 2, dtype=torch.int32, device=device)
    assert even.numel() == source_width and odd.numel() == source_width
    positions = torch.cat((even, odd))
    candidates = torch.stack((positions.float().view(torch.int32), positions), dim=1)
    offsets = torch.tensor([[0], [source_width]], dtype=torch.int32, device=device)
    output = torch.empty((1, source_width), dtype=torch.int32, device=device)
    cuda.dsa_dist_select_global_topk(
        candidates,
        offsets,
        offsets.clone(),
        torch.tensor([positions.numel()], dtype=torch.int32, device=device),
        output,
    )
    torch.cuda.synchronize()
    expected = torch.arange(79855, 81903, dtype=torch.int32, device=device)
    torch.testing.assert_close(output[0].sort().values, expected, rtol=0, atol=0)


@pytest.mark.parametrize("score_kind", ["random", "repeated"])
def test_global_topk_large_candidate_score_distributions(score_kind: str) -> None:
    device = torch.device("cuda")
    world_size = 8
    source_width = 2048
    total = world_size * source_width
    positions = torch.arange(total, dtype=torch.int32, device=device)
    if score_kind == "random":
        generator = torch.Generator(device=device).manual_seed(20260810)
        scores = torch.randn(
            total, dtype=torch.float32, device=device, generator=generator
        )
    else:
        scores = (positions % 17).to(torch.float32)
    candidates = torch.stack((scores.view(torch.int32), positions), dim=1)
    offsets = (
        torch.arange(world_size, dtype=torch.int32, device=device).view(world_size, 1)
        * source_width
    )
    output = torch.empty((1, 2048), dtype=torch.int32, device=device)
    cuda.dsa_dist_select_global_topk(
        candidates,
        offsets,
        offsets.clone(),
        torch.tensor([total], dtype=torch.int32, device=device),
        output,
    )
    torch.cuda.synchronize()
    selected_positions = output[0].long()
    assert bool(torch.all((selected_positions >= 0) & (selected_positions < total)))
    assert selected_positions.unique().numel() == 2048
    expected_scores = torch.topk(scores, 2048, sorted=True).values
    actual_scores = scores[selected_positions].sort(descending=True).values
    torch.testing.assert_close(actual_scores, expected_scores, rtol=0, atol=0)


def test_select_partition_topk_rebalances_adversarial_single_bucket() -> None:
    world_size = 8
    # Adversarial single bucket: every selected token hashes to owner 0 under
    # the kernel's mix32 owner hash, forcing maximum overflow rebalancing.
    candidates_list: list[int] = []
    token = 0
    while len(candidates_list) < 2048:
        block = torch.arange(token, token + 256, dtype=torch.int32)
        keep = block[mix32_reference(block) & (world_size - 1) == 0]
        candidates_list.extend(keep.tolist())
        token += 256
    topk = torch.tensor(candidates_list[:2048], dtype=torch.int32, device="cuda").view(
        1, 2048
    )
    candidates = torch.zeros((world_size * 2048, 2), dtype=torch.int32, device="cuda")
    candidates[:2048, 1].copy_(topk[0])
    recv_offsets = (
        torch.arange(world_size, dtype=torch.int32, device="cuda").view(world_size, 1)
        * 2048
    )
    source_offsets = torch.full(
        (world_size, 1), 2048, dtype=torch.int32, device="cuda"
    )
    source_offsets[0, 0] = 0
    candidate_lengths = torch.tensor([2048], dtype=torch.int32, device="cuda")
    width = 2048 // world_size
    payload = torch.empty((world_size, 1, width + 1), dtype=torch.int32, device="cuda")
    cuda.dsa_dist_select_partition_topk(
        candidates,
        recv_offsets,
        source_offsets,
        candidate_lengths,
        payload,
        world_size,
    )
    torch.cuda.synchronize()
    expected, lengths = partition_topk_reference(topk, world_size)
    actual = payload[:, :, :width]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(payload[:, :, width], lengths, rtol=0, atol=0)
    assert lengths.tolist() == [[256]] * world_size
    union = actual[actual >= 0]
    assert union.unique().numel() == 2048


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_packed_a2a_merge_matches_fp32_lse_oracle(world_size: int) -> None:
    device = torch.device("cuda")
    queries, total_heads, value_dim = 3, 128, 512
    local_heads = total_heads // world_size
    generator = torch.Generator(device=device).manual_seed(20260808)
    source_out = [
        torch.randn(
            (queries, total_heads, value_dim),
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
        )
        for _ in range(world_size)
    ]
    source_lse = [
        torch.randn(
            (queries, total_heads),
            dtype=torch.float32,
            device=device,
            generator=generator,
        )
        for _ in range(world_size)
    ]
    source_lse[0][0, 0] = torch.inf
    packed = [
        pack_a2a(out, lse, world_size)[0]
        for out, lse in zip(source_out, source_lse, strict=True)
    ]
    shape = PackedA2AShape(world_size, queries, local_heads, value_dim)
    for receiver in range(world_size):
        recv = torch.cat(
            [buffer.view(world_size, shape.chunk_bytes)[receiver] for buffer in packed]
        )
        actual = merge_packed_a2a(recv, shape)
        head_slice = slice(receiver * local_heads, (receiver + 1) * local_heads)
        lses = torch.stack([lse[:, head_slice] for lse in source_lse])
        canonical = torch.where(torch.isinf(lses), -torch.inf, lses)
        weights = torch.softmax(canonical, dim=0)
        weights = torch.nan_to_num(weights, nan=0.0)
        expected = sum(
            weights[source].unsqueeze(-1) * source_out[source][:, head_slice].float()
            for source in range(world_size)
        ).to(torch.bfloat16)
        torch.testing.assert_close(actual, expected, rtol=0, atol=2e-2)
