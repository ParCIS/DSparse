"""Selection correctness across full, ragged and padded candidate rows."""

import pytest
import torch
from sgl_kernel import flashmla_ops  # Registers the production operator.


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("world_size", [2, 4, 8])
@pytest.mark.parametrize("ties", [False, True])
def test_mixed_candidate_layout_graph_replay(world_size, ties):
    k, queries = 2048, 4
    generator = torch.Generator().manual_seed(731)
    scores = torch.randn((world_size, queries, k), generator=generator)
    if ties:
        scores = scores.round()
    positions = torch.arange(world_size * queries * k, dtype=torch.int32).reshape(
        world_size, queries, k
    )
    counts = torch.zeros((world_size, queries), dtype=torch.int32)
    counts[:, 0] = k
    counts[:, 1] = torch.arange(world_size) * 13 + 1
    counts[:, 2] = k
    counts[-1, 2] -= 1
    starts = counts.cumsum(0).to(torch.int32) - counts
    offsets = (
        torch.arange(world_size * queries, dtype=torch.int32).reshape(
            world_size, queries
        )
        * k
    )
    candidates = torch.stack((scores.view(torch.int32), positions), dim=-1).reshape(
        -1, 2
    )
    args = [
        v.cuda() for v in (candidates, offsets, starts, counts.sum(0).to(torch.int32))
    ]
    output = torch.empty(
        (world_size, queries, k // world_size + 1), dtype=torch.int32, device="cuda"
    )

    def check():
        actual = output.cpu()
        for query in range(queries):
            chosen = []
            for rank in range(world_size):
                length = int(actual[rank, query, -1])
                assert 0 <= length <= k // world_size
                chosen.extend(actual[rank, query, :length].tolist())
                assert (actual[rank, query, length:-1] == -1).all()
            pool = {
                int(positions[rank, query, j]): float(scores[rank, query, j])
                for rank in range(world_size)
                for j in range(int(counts[rank, query]))
            }
            assert len(chosen) == min(k, len(pool))
            assert len(set(chosen)) == len(chosen)
            # Tied score positions have no prescribed atomic output ordering.
            assert sorted(pool[pos] for pos in chosen) == sorted(
                sorted(pool.values(), reverse=True)[:k]
            )

    op = torch.ops.sgl_kernel.dsa_dist_select_partition_topk
    op(*args, output, world_size)
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op(*args, output, world_size)
    for _ in range(2):
        output.fill_(-777)
        graph.replay()
        check()
