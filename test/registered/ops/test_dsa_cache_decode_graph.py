import os
import sys
import tempfile
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.test.ci.ci_register import register_cuda_ci

# DSA Cache kernels require SM90 (H100-class) runners.
register_cuda_ci(est_time=90, stage="extra-a", runner_config="2-gpu-large")


def _file_store() -> str:
    fd, path = tempfile.mkstemp(prefix="sglang-dsa-graph-")
    os.close(fd)
    os.unlink(path)
    return f"file://{path}"


def _worker(rank: int, world_size: int, q_heads: int, init_method: str) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=init_method, rank=rank, world_size=world_size
    )
    from sglang.srt.distributed.parallel_state import init_model_parallel_group
    from sglang.srt.layers.attention.dsa.dsa_cache_coordinator import (
        DSACacheCoordinator,
    )
    from sglang.srt.layers.attention.dsa.quant_k_cache import quantize_k_cache_into

    tp_group = init_model_parallel_group(
        [list(range(world_size))],
        rank,
        "nccl",
        use_pynccl=True,
        use_custom_allreduce=False,
        use_mscclpp_allreduce=False,
        use_torch_symm_mem_allreduce=False,
        group_name="dsa-cache-sglang-graph-test",
    )
    batch = 2
    layers = 4
    prefill_length = 128
    coordinator = DSACacheCoordinator(
        max_req_pool_slots=8,
        dummy_slots=batch,
        host_rows=12 * 64,
        max_context=256,
        num_layers=layers,
        world_size=world_size,
        q_heads=q_heads,
        v_head_dim=128,
        device=device,
        group=tp_group.cpu_group,
        collective_group=tp_group,
    )
    try:
        token_rows = batch * prefill_length
        source_locs = torch.arange(token_rows, dtype=torch.int32, device=device).view(
            batch, prefill_length
        )
        source_kv = []
        source_indexer = []
        for layer in range(layers):
            layer_generator = torch.Generator(device=device).manual_seed(
                20260808 + layer
            )
            packed = torch.empty((token_rows, 656), dtype=torch.uint8, device=device)
            quantize_k_cache_into(
                torch.randn(
                    (token_rows, 512),
                    dtype=torch.bfloat16,
                    device=device,
                    generator=layer_generator,
                ),
                torch.randn(
                    (token_rows, 64),
                    dtype=torch.bfloat16,
                    device=device,
                    generator=layer_generator,
                ),
                packed,
            )
            source_kv.append(packed)
            source_indexer.append(
                torch.zeros(
                    (token_rows // 64, 64 * 132),
                    dtype=torch.uint8,
                    device=device,
                )
            )
        requests = list(range(1, batch + 1))
        coordinator.reserve_distributed_admission(
            requests,
            [prefill_length] * batch,
            [prefill_length + 1] * batch,
        )
        if rank == 0:
            for layer in range(layers):
                for row_index, req_id in enumerate(requests):
                    host_rows = coordinator.resolve_host_rows(req_id, 0, prefill_length)
                    start = row_index * prefill_length
                    coordinator.host_pool[layer, host_rows] = source_kv[layer][
                        start : start + prefill_length
                    ].cpu()
        dist.barrier()
        coordinator.host.host_ready_lens[:, requests] = prefill_length
        for request in requests:
            coordinator.extend(request, prefill_length + 1)

        bucket = coordinator.create_decode_bucket(batch)
        reqs = torch.tensor(requests, dtype=torch.int64, device=device)
        final_lengths = torch.full(
            (batch,), prefill_length + 1, dtype=torch.int32, device=device
        )
        forward_batch = SimpleNamespace(
            batch_size=batch,
            req_pool_indices=reqs,
            seq_lens=final_lengths,
        )
        coordinator.num_real_reqs.fill_(batch)
        generator = torch.Generator(device=device).manual_seed(20260808)
        q = torch.randn(
            (batch, q_heads, 576),
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
        )
        k_nope = torch.randn(
            (batch, 1, 512),
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
        )
        k_rope = torch.randn(
            (batch, 1, 64),
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
        )
        local_length = (prefill_length + 1 + world_size - 1 - rank) // world_size
        scores = torch.full(
            (batch, batch * local_length),
            -torch.inf,
            dtype=torch.float32,
            device=device,
        )
        for request in range(batch):
            scores[request, request * local_length : (request + 1) * local_length] = (
                torch.rand(local_length, generator=generator, device=device)
            )

        def reset_state() -> None:
            coordinator.decode.cache_tokens.fill_(-1)
            coordinator.decode.lru_slots.copy_(
                coordinator._lru_order.expand_as(coordinator.decode.lru_slots)
            )
            coordinator.host.host_ready_lens.index_fill_(
                1,
                torch.tensor(requests, dtype=torch.int64, device=device),
                prefill_length,
            )

        def run_step() -> None:
            coordinator.prepare_decode_step(forward_batch)
            for layer in range(layers):
                coordinator.decode_layer(
                    bucket,
                    layer,
                    q,
                    scores if layer % 2 == 0 else None,
                    k_nope,
                    k_rope,
                    softmax_scale=0.1352337788608801,
                    reuse_selection=layer % 2 == 1,
                )
            coordinator.finish_decode_step(bucket)

        reset_state()
        run_step()
        torch.cuda.synchronize(device)
        eager_output = bucket.merged_output.clone()
        assert not torch.any(bucket.graph_state.cache_workspace.status)

        reset_state()
        graph = torch.cuda.CUDAGraph()
        capture_stream = torch.cuda.Stream(device=device)
        with (
            tp_group.graph_capture(stream=capture_stream) as capture_context,
            torch.cuda.graph(graph, stream=capture_context.stream),
        ):
            run_step()
        torch.cuda.synchronize(device)

        reset_state()
        graph.replay()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(
            bucket.merged_output, eager_output, rtol=2e-2, atol=2e-2
        )
        assert not torch.any(bucket.graph_state.cache_workspace.status)
        assert torch.all(
            coordinator.host.host_ready_lens[:, requests] == prefill_length + 1
        )
        dist.barrier()
        for row_index, request in enumerate(requests):
            row = coordinator.resolve_host_row(request, prefill_length)
            for layer in range(layers):
                assert torch.equal(
                    coordinator.host_pool[layer, row],
                    bucket.fresh_kv[layer, row_index].cpu(),
                )
    finally:
        coordinator.close()
        tp_group.destroy()
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.cuda.device_count() < 2 or torch.cuda.get_device_capability()[0] != 9,
    reason="requires two SM90 GPUs",
)
@pytest.mark.parametrize("q_heads", [128, 64])
def test_sglang_coordinator_whole_layer_loop_capture_and_replay(
    q_heads: int,
) -> None:
    mp.spawn(_worker, args=(2, q_heads, _file_store()), nprocs=2, join=True)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
