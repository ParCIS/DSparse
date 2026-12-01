"""Native DSA Cache Decode fill correctness and Graph tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from distributed.decode_graph import DecodeGraphState
from flash_mla import cuda
from tests._dsa_cache_reference import DecodeCacheReference

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
DEVICE = torch.device("cuda")
BYTES_PER_TOKEN = 656


def _graph_node_counts(graph: torch.cuda.CUDAGraph) -> tuple[int, int]:
    from cuda.bindings import runtime

    error, _nodes, count = runtime.cudaGraphGetNodes(graph.raw_cuda_graph())
    assert error == runtime.cudaError_t.cudaSuccess
    error, nodes, count = runtime.cudaGraphGetNodes(graph.raw_cuda_graph(), count)
    assert error == runtime.cudaError_t.cudaSuccess
    kernel_nodes = 0
    for node in nodes:
        error, node_type = runtime.cudaGraphNodeGetType(node)
        assert error == runtime.cudaError_t.cudaSuccess
        kernel_nodes += int(
            node_type == runtime.cudaGraphNodeType.cudaGraphNodeTypeKernel
        )
    return int(count), kernel_nodes


def _host_pool(rows: int) -> torch.Tensor:
    values = torch.arange(rows * BYTES_PER_TOKEN, dtype=torch.int64)
    return (
        values.remainder(251).to(torch.uint8).view(rows, BYTES_PER_TOKEN).pin_memory()
    )


def _run_fill(
    *,
    topk: torch.Tensor,
    valid_lengths: torch.Tensor,
    host_pool: torch.Tensor,
    device_pool: torch.Tensor,
    fresh_kv: torch.Tensor,
    host_locs: torch.Tensor,
    num_real: torch.Tensor,
    metadata_status: torch.Tensor,
    request_indices: torch.Tensor,
    sequence_lengths: torch.Tensor,
    cache_tokens: torch.Tensor,
    lru_slots: torch.Tensor,
    physical_slots: torch.Tensor,
    physical_topk: torch.Tensor,
    metrics: torch.Tensor,
    status: torch.Tensor,
) -> None:
    cuda._dsa_cache_decode_fill(
        topk,
        valid_lengths,
        host_pool,
        device_pool,
        fresh_kv,
        host_locs,
        num_real,
        metadata_status,
        request_indices,
        sequence_lengths,
        cache_tokens,
        lru_slots,
        physical_slots,
        physical_topk,
        metrics,
        status,
        0,
    )


@pytest.mark.parametrize(
    ("topk_width", "capacity"),
    [
        (2048, 4096),
        (1024, 2048),
        (512, 1024),
        (256, 512),
    ],
)
def test_all_aot_shapes_match_reference(topk_width: int, capacity: int) -> None:
    context = topk_width + 97
    newest = context - 1
    valid = topk_width - 7
    logical = np.full(topk_width, -1, dtype=np.int32)
    logical[:valid] = np.arange(valid, dtype=np.int32)
    logical[3] = newest
    physical_cpu = np.arange(capacity + 1, dtype=np.int32)[::-1].copy()
    reference = DecodeCacheReference(capacity, physical_cpu)
    expected = reference.step(
        logical,
        valid_length=valid,
        sequence_length=context,
    )

    host_pool = _host_pool(context)
    host_locs = torch.arange(
        context - 1, -1, -1, dtype=torch.int64, device=DEVICE
    ).view(1, context)
    device_pool = torch.zeros(
        (capacity + 1, BYTES_PER_TOKEN), dtype=torch.uint8, device=DEVICE
    )
    fresh = torch.full((1, BYTES_PER_TOKEN), 197, dtype=torch.uint8, device=DEVICE)
    cache_tokens = torch.full((1, 1, capacity), -1, dtype=torch.int32, device=DEVICE)
    lru = torch.arange(capacity, dtype=torch.int16, device=DEVICE).view(1, 1, capacity)
    physical = torch.from_numpy(physical_cpu).to(DEVICE).view(1, capacity + 1)
    physical_topk = torch.empty((1, 1, topk_width), dtype=torch.int32, device=DEVICE)
    metrics = torch.empty((1, 3), dtype=torch.int32, device=DEVICE)
    status = torch.empty(1, dtype=torch.int32, device=DEVICE)
    _run_fill(
        topk=torch.from_numpy(logical).to(DEVICE).view(1, 1, topk_width),
        valid_lengths=torch.tensor([valid], dtype=torch.int32, device=DEVICE),
        host_pool=host_pool,
        device_pool=device_pool,
        fresh_kv=fresh,
        host_locs=host_locs,
        num_real=torch.tensor([1], dtype=torch.int32, device=DEVICE),
        metadata_status=torch.zeros(1, dtype=torch.int32, device=DEVICE),
        request_indices=torch.zeros(1, dtype=torch.int32, device=DEVICE),
        sequence_lengths=torch.tensor([context], dtype=torch.int32, device=DEVICE),
        cache_tokens=cache_tokens,
        lru_slots=lru,
        physical_slots=physical,
        physical_topk=physical_topk,
        metrics=metrics,
        status=status,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(
        physical_topk.cpu().view(-1), torch.from_numpy(expected.physical_topk)
    )
    torch.testing.assert_close(
        cache_tokens.cpu().view(-1), torch.from_numpy(expected.cache_tokens)
    )
    torch.testing.assert_close(lru.cpu().view(-1), torch.from_numpy(expected.lru_slots))
    torch.testing.assert_close(
        metrics.cpu().view(-1), torch.from_numpy(expected.cache_metrics)
    )
    assert status.item() == 0
    newest_row = int(physical_cpu[capacity])
    torch.testing.assert_close(device_pool[newest_row], fresh[0])
    sample_token = 0
    sample_slot = int(np.flatnonzero(expected.cache_tokens == sample_token)[0])
    destination = int(physical_cpu[sample_slot])
    source = int(host_locs[0, sample_token])
    torch.testing.assert_close(device_pool[destination].cpu(), host_pool[source])


def test_padding_and_invalid_metadata_preserve_state_and_clear_outputs() -> None:
    width, capacity, batch = 256, 512, 2
    host_pool = _host_pool(512)
    cache_tokens = torch.randint(
        0, 511, (1, 2, capacity), dtype=torch.int32, device=DEVICE
    )
    lru = (
        torch.arange(capacity, dtype=torch.int16, device=DEVICE)
        .view(1, 1, -1)
        .repeat(1, 2, 1)
    )
    before_tokens = cache_tokens.clone()
    before_lru = lru.clone()
    physical_topk = torch.full((batch, 1, width), 7, dtype=torch.int32, device=DEVICE)
    metrics = torch.full((batch, 3), 7, dtype=torch.int32, device=DEVICE)
    status = torch.full((batch,), 7, dtype=torch.int32, device=DEVICE)
    _run_fill(
        topk=torch.full((batch, 1, width), -1, dtype=torch.int32, device=DEVICE),
        valid_lengths=torch.zeros(batch, dtype=torch.int32, device=DEVICE),
        host_pool=host_pool,
        device_pool=torch.empty(
            (2 * (capacity + 1), BYTES_PER_TOKEN), dtype=torch.uint8, device=DEVICE
        ),
        fresh_kv=torch.empty(
            (batch, BYTES_PER_TOKEN), dtype=torch.uint8, device=DEVICE
        ),
        host_locs=torch.arange(1024, dtype=torch.int64, device=DEVICE).view(2, 512),
        num_real=torch.tensor([1], dtype=torch.int32, device=DEVICE),
        metadata_status=torch.tensor([5], dtype=torch.int32, device=DEVICE),
        request_indices=torch.tensor([0, 1], dtype=torch.int32, device=DEVICE),
        sequence_lengths=torch.tensor([512, 512], dtype=torch.int32, device=DEVICE),
        cache_tokens=cache_tokens,
        lru_slots=lru,
        physical_slots=torch.arange(
            2 * (capacity + 1), dtype=torch.int32, device=DEVICE
        ).view(2, capacity + 1),
        physical_topk=physical_topk,
        metrics=metrics,
        status=status,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(cache_tokens, before_tokens)
    torch.testing.assert_close(lru, before_lru)
    assert torch.all(physical_topk == -1)
    assert torch.all(metrics == 0)
    assert status.tolist() == [5, 5]


@pytest.mark.parametrize(
    ("width", "capacity"),
    [(256, 512), (512, 1024), (1024, 2048), (2048, 4096)],
)
def test_continuous_full_cache_eviction_and_request_reset_match_reference(
    width: int, capacity: int
) -> None:
    context = capacity + 2 * width
    reference = DecodeCacheReference(capacity)
    host_pool = _host_pool(context)
    cache_tokens = torch.full((1, 1, capacity), -1, dtype=torch.int32, device=DEVICE)
    lru = torch.arange(capacity, dtype=torch.int16, device=DEVICE).view(1, 1, capacity)
    physical = torch.arange(capacity + 1, dtype=torch.int32, device=DEVICE).view(
        1, capacity + 1
    )
    physical_topk = torch.empty((1, 1, width), dtype=torch.int32, device=DEVICE)
    metrics = torch.empty((1, 3), dtype=torch.int32, device=DEVICE)
    status = torch.empty(1, dtype=torch.int32, device=DEVICE)
    common = dict(
        valid_lengths=torch.tensor([width], dtype=torch.int32, device=DEVICE),
        host_pool=host_pool,
        device_pool=torch.empty(
            (capacity + 1, BYTES_PER_TOKEN), dtype=torch.uint8, device=DEVICE
        ),
        fresh_kv=torch.empty((1, BYTES_PER_TOKEN), dtype=torch.uint8, device=DEVICE),
        host_locs=torch.arange(context, dtype=torch.int64, device=DEVICE).view(
            1, context
        ),
        num_real=torch.ones(1, dtype=torch.int32, device=DEVICE),
        metadata_status=torch.zeros(1, dtype=torch.int32, device=DEVICE),
        request_indices=torch.zeros(1, dtype=torch.int32, device=DEVICE),
        sequence_lengths=torch.tensor([context], dtype=torch.int32, device=DEVICE),
        cache_tokens=cache_tokens,
        lru_slots=lru,
        physical_slots=physical,
        physical_topk=physical_topk,
        metrics=metrics,
        status=status,
    )
    for begin in range(0, capacity + width, width):
        logical_cpu = np.arange(begin, begin + width, dtype=np.int32)
        expected = reference.step(
            logical_cpu, valid_length=width, sequence_length=context
        )
        _run_fill(
            topk=torch.from_numpy(logical_cpu).to(DEVICE).view(1, 1, width),
            **common,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(
            cache_tokens.cpu().view(-1), torch.from_numpy(expected.cache_tokens)
        )
        torch.testing.assert_close(
            lru.cpu().view(-1), torch.from_numpy(expected.lru_slots)
        )
        torch.testing.assert_close(
            metrics.cpu().view(-1), torch.from_numpy(expected.cache_metrics)
        )
    assert int((cache_tokens >= 0).sum()) == capacity

    reference.reset()
    cache_tokens.fill_(-1)
    lru.copy_(
        torch.arange(capacity, dtype=torch.int16, device=DEVICE).view(1, 1, capacity)
    )
    logical_cpu = np.arange(width, dtype=np.int32)
    expected = reference.step(logical_cpu, valid_length=width, sequence_length=context)
    _run_fill(
        topk=torch.from_numpy(logical_cpu).to(DEVICE).view(1, 1, width),
        **common,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(
        cache_tokens.cpu().view(-1), torch.from_numpy(expected.cache_tokens)
    )
    torch.testing.assert_close(lru.cpu().view(-1), torch.from_numpy(expected.lru_slots))


@pytest.mark.parametrize(
    ("width", "capacity"),
    [(256, 512), (512, 1024), (1024, 2048), (2048, 4096)],
)
def test_fill_is_cuda_graph_replay_safe(width: int, capacity: int) -> None:
    context = capacity
    logical = torch.arange(width, dtype=torch.int32, device=DEVICE).view(1, 1, width)
    host_pool = _host_pool(context)
    arguments = dict(
        topk=logical,
        valid_lengths=torch.tensor([width], dtype=torch.int32, device=DEVICE),
        host_pool=host_pool,
        device_pool=torch.empty(
            (capacity + 1, BYTES_PER_TOKEN), dtype=torch.uint8, device=DEVICE
        ),
        fresh_kv=torch.empty((1, BYTES_PER_TOKEN), dtype=torch.uint8, device=DEVICE),
        host_locs=torch.arange(context, dtype=torch.int64, device=DEVICE).view(
            1, context
        ),
        num_real=torch.tensor([1], dtype=torch.int32, device=DEVICE),
        metadata_status=torch.zeros(1, dtype=torch.int32, device=DEVICE),
        request_indices=torch.zeros(1, dtype=torch.int32, device=DEVICE),
        sequence_lengths=torch.tensor([context], dtype=torch.int32, device=DEVICE),
        cache_tokens=torch.full((1, 1, capacity), -1, dtype=torch.int32, device=DEVICE),
        lru_slots=torch.arange(capacity, dtype=torch.int16, device=DEVICE).view(
            1, 1, capacity
        ),
        physical_slots=torch.arange(
            capacity + 1, dtype=torch.int32, device=DEVICE
        ).view(1, capacity + 1),
        physical_topk=torch.empty((1, 1, width), dtype=torch.int32, device=DEVICE),
        metrics=torch.empty((1, 3), dtype=torch.int32, device=DEVICE),
        status=torch.empty(1, dtype=torch.int32, device=DEVICE),
    )
    _run_fill(**arguments)
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        _run_fill(**arguments)
    graph.replay()
    torch.cuda.synchronize()
    assert arguments["status"].item() == 0
    assert arguments["metrics"].tolist() == [[width, 0, 0]]
    assert torch.all(arguments["physical_topk"] >= 0)
    assert _graph_node_counts(graph) == (1, 1)


def test_w1_combined_cuda_graph_matches_full_resident_reference() -> None:
    from flash_mla import flash_mla_with_kvcache, get_mla_metadata

    from tests._dsa_test_helpers import random_packed_kv

    width, capacity, q_heads = 2048, 4096, 128
    context = width + 64
    rows = ((capacity + 1 + 63) // 64) * 64
    anchor = torch.tensor([context], dtype=torch.int32, device=DEVICE)
    num_sm_parts, scheduler_words, total_splits = (
        cuda._dsa_cache_decode_workspace_config(anchor, q_heads)
    )
    scheduler = torch.empty(
        (num_sm_parts, scheduler_words), dtype=torch.int32, device=DEVICE
    )
    num_splits = torch.empty(2, dtype=torch.int32, device=DEVICE)
    cuda._dsa_cache_decode_prepare_metadata(
        anchor, scheduler, num_splits, width, q_heads
    )
    packed = random_packed_kv(context, DEVICE, seed=7501)
    host_pool = torch.empty(
        (context, BYTES_PER_TOKEN), dtype=torch.uint8, pin_memory=True
    )
    host_pool.copy_(packed.view(-1, BYTES_PER_TOKEN)[:context].cpu())
    q = torch.randn(
        (1, 1, q_heads, 576),
        dtype=torch.bfloat16,
        device=DEVICE,
        generator=torch.Generator(device=DEVICE).manual_seed(7502),
    )
    arguments = dict(
        q=q,
        logical_topk=torch.arange(width, dtype=torch.int32, device=DEVICE).view(
            1, 1, width
        ),
        valid_lengths=torch.tensor([width], dtype=torch.int32, device=DEVICE),
        host_pool=host_pool,
        device_pool=torch.empty(
            (rows, BYTES_PER_TOKEN), dtype=torch.uint8, device=DEVICE
        ),
        fresh_kv=torch.empty((1, BYTES_PER_TOKEN), dtype=torch.uint8, device=DEVICE),
        host_locs=torch.arange(context, dtype=torch.int64, device=DEVICE).view(
            1, context
        ),
        num_real_requests=torch.ones(1, dtype=torch.int32, device=DEVICE),
        metadata_status=torch.zeros(1, dtype=torch.int32, device=DEVICE),
        request_indices=torch.zeros(1, dtype=torch.int32, device=DEVICE),
        sequence_lengths=anchor,
        cache_tokens=torch.full((1, 1, capacity), -1, dtype=torch.int32, device=DEVICE),
        lru_slots=torch.arange(capacity, dtype=torch.int16, device=DEVICE).view(
            1, 1, capacity
        ),
        physical_slots=torch.arange(
            capacity + 1, dtype=torch.int32, device=DEVICE
        ).view(1, capacity + 1),
        physical_topk=torch.empty((1, 1, width), dtype=torch.int32, device=DEVICE),
        cache_metrics=torch.empty((1, 3), dtype=torch.int32, device=DEVICE),
        status=torch.empty(1, dtype=torch.int32, device=DEVICE),
        out=torch.empty((1, 1, q_heads, 512), dtype=torch.bfloat16, device=DEVICE),
        lse=torch.empty((1, 1, q_heads), dtype=torch.float32, device=DEVICE),
        tile_scheduler_metadata=scheduler,
        num_splits=num_splits,
        lse_accum=torch.empty(
            (total_splits, 1, q_heads), dtype=torch.float32, device=DEVICE
        ),
        o_accum=torch.empty(
            (total_splits, 1, q_heads, 512), dtype=torch.float32, device=DEVICE
        ),
    )

    def run() -> None:
        cuda._dsa_cache_decode_preallocated(*arguments.values(), 0, 576**-0.5)

    run()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        run()
    allocated_before = torch.cuda.memory_allocated()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == allocated_before
    expected_out, expected_lse = flash_mla_with_kvcache(
        q,
        arguments["device_pool"].view(-1, 64, 1, BYTES_PER_TOKEN),
        None,
        None,
        512,
        get_mla_metadata()[0],
        softmax_scale=576**-0.5,
        causal=False,
        is_fp8_kvcache=True,
        indices=arguments["physical_topk"],
    )
    torch.testing.assert_close(arguments["out"], expected_out, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(
        arguments["lse"], expected_lse.transpose(1, 2), rtol=2e-2, atol=2e-2
    )
    total_nodes, kernel_nodes = _graph_node_counts(graph)
    assert total_nodes == kernel_nodes
    assert kernel_nodes >= 3


@pytest.mark.parametrize(
    ("world_size", "q_heads"),
    [(2, 128), (8, 64)],
)
def test_combined_attention_matches_full_resident_reference(
    world_size: int, q_heads: int
) -> None:
    from flash_mla import flash_mla_with_kvcache, get_mla_metadata

    from tests._dsa_test_helpers import random_packed_kv

    state = DecodeGraphState.allocate(
        batch_bucket=1,
        max_context=4096,
        world_size=world_size,
        q_heads=q_heads,
        rank=0,
        device=DEVICE,
    )
    width = state.partition_width
    capacity = state.cache_capacity
    context = width + 64
    rows = ((capacity + 1 + 63) // 64) * 64
    packed = random_packed_kv(context, DEVICE, seed=7441 + q_heads)
    host_pool = torch.empty(
        (context, BYTES_PER_TOKEN), dtype=torch.uint8, pin_memory=True
    )
    host_pool.copy_(packed.view(-1, BYTES_PER_TOKEN)[:context].cpu())
    device_pool = torch.empty((rows, BYTES_PER_TOKEN), dtype=torch.uint8, device=DEVICE)
    fresh = torch.empty((1, BYTES_PER_TOKEN), dtype=torch.uint8, device=DEVICE)
    logical = torch.arange(width, dtype=torch.int32, device=DEVICE).view(1, 1, width)
    state.dli.rank_topk.copy_(logical)
    state.dli.valid_lengths.fill_(width)
    state.inputs.sequence_lengths.fill_(context)
    state.inputs.request_indices.zero_()
    state.inputs.num_real_requests.fill_(1)
    state.inputs.metadata_status.zero_()
    cache_tokens = torch.full((1, 1, capacity), -1, dtype=torch.int32, device=DEVICE)
    lru = torch.arange(capacity, dtype=torch.int16, device=DEVICE).view(1, 1, capacity)
    physical = torch.arange(capacity + 1, dtype=torch.int32, device=DEVICE).view(
        1, capacity + 1
    )
    host_locs = torch.arange(context, dtype=torch.int64, device=DEVICE).view(1, context)
    q = torch.randn(
        (1, 1, q_heads, 576),
        dtype=torch.bfloat16,
        device=DEVICE,
        generator=torch.Generator(device=DEVICE).manual_seed(7442 + q_heads),
    )
    workspace = state.cache_workspace
    attention = state.attention
    scale = 576**-0.5
    cuda._dsa_cache_decode_preallocated(
        q,
        state.dli.rank_topk,
        state.dli.valid_lengths,
        host_pool,
        device_pool,
        fresh,
        host_locs,
        state.inputs.num_real_requests,
        state.inputs.metadata_status,
        state.inputs.request_indices,
        state.inputs.sequence_lengths,
        cache_tokens,
        lru,
        physical,
        workspace.physical_topk,
        workspace.cache_metrics,
        workspace.status,
        attention.out,
        attention.lse,
        attention.tile_scheduler_metadata,
        attention.num_splits,
        attention.lse_accum,
        attention.o_accum,
        0,
        scale,
    )
    expected_out, expected_lse = flash_mla_with_kvcache(
        q,
        device_pool.view(-1, 64, 1, BYTES_PER_TOKEN),
        None,
        None,
        512,
        get_mla_metadata()[0],
        softmax_scale=scale,
        causal=False,
        is_fp8_kvcache=True,
        indices=workspace.physical_topk,
    )
    torch.cuda.synchronize()
    assert not torch.any(workspace.status)
    torch.testing.assert_close(attention.out, expected_out, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(
        attention.lse, expected_lse.transpose(1, 2), rtol=2e-2, atol=2e-2
    )
