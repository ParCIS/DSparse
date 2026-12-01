import sys

import pytest
import torch


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="DSA Decode requires SM90",
)


def test_decode_graph_state_uses_sgl_kernel_provider():
    from sgl_kernel.dsa_decode import DecodeGraphState

    state = DecodeGraphState.allocate(
        batch_bucket=1,
        max_context=65536,
        world_size=2,
        q_heads=128,
        device="cuda",
        rank=0,
    )
    state.inputs.sequence_lengths.fill_(65536)
    state.inputs.request_indices.zero_()
    state.inputs.num_real_requests.fill_(1)
    state.prepare_step_()
    torch.cuda.synchronize()

    assert state.ops is torch.ops.sgl_kernel
    assert state.dli.local_token_counts.cpu().tolist() == [32768]
    assert state.dli.query_candidate_lengths.cpu().tolist() == [4096]
    assert not any(
        name == "flash_mla" or name.startswith("flash_mla.") for name in sys.modules
    )


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_decode_uses_fixed_topk_quota(world_size: int):
    from sgl_kernel.dsa_decode import DecodeGraphState

    state = DecodeGraphState.allocate(
        batch_bucket=1,
        max_context=65536,
        world_size=world_size,
        q_heads=128,
        device="cuda",
        rank=0,
    )

    assert state.ops is torch.ops.sgl_kernel
    assert state.partition_width == 2048 // world_size
    assert state.cache_capacity == 4096 // world_size
    assert state.cache_workspace.physical_topk.shape == (
        1,
        1,
        2048 // world_size,
    )


def test_feature_off_sparse_decode_cuda_graph_smoke():
    from sgl_kernel.flash_mla import flash_mla_with_kvcache, get_mla_metadata

    batch = 1
    context = 128
    block_size = 64
    q = torch.randn(
        (batch, 1, 128, 576), dtype=torch.bfloat16, device="cuda"
    ).clamp_(-1, 1)
    cache_seqlens = torch.full(
        (batch,), context, dtype=torch.int32, device="cuda"
    )
    block_table = torch.arange(
        context // block_size, dtype=torch.int32, device="cuda"
    ).view(batch, -1)
    kv = torch.zeros(
        (context // block_size, block_size, 1, 656),
        dtype=torch.float8_e4m3fn,
        device="cuda",
    )
    indices = torch.arange(context, dtype=torch.int32, device="cuda").view(
        batch, 1, context
    )
    scheduler, splits = get_mla_metadata(
        cache_seqlens,
        128,
        1,
        128,
        True,
        context,
    )

    def run():
        return flash_mla_with_kvcache(
            q,
            kv,
            block_table,
            cache_seqlens,
            512,
            scheduler,
            splits,
            causal=False,
            is_fp8_kvcache=True,
            indices=indices,
        )

    warmup_stream = torch.cuda.Stream()
    warmup_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup_stream):
        run()
    torch.cuda.current_stream().wait_stream(warmup_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_out, captured_lse = run()
    graph.replay()
    torch.cuda.synchronize()

    assert torch.isfinite(captured_out).all()
    assert torch.isfinite(captured_lse).all()
