import deep_gemm
import sys
import pytest
import torch

from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer


from sglang.test.ci.ci_register import register_cuda_ci

# DSA Cache kernels require SM90 (H100-class) runners.
register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-large")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="DSA Cache requires SM90",
)


def _analytic_query_and_weights(batch: int) -> tuple[torch.Tensor, torch.Tensor]:
    query = torch.zeros((batch, 64, 128), dtype=torch.float32, device="cuda")
    weights = torch.zeros((batch, 64, 1), dtype=torch.float32, device="cuda")
    for digit in range(7):
        query[:, digit, digit] = 1
        weights[:, digit, 0] = -(8**digit)
    return query.to(torch.float8_e4m3fn), weights


def _pack_owner_cache(
    global_lengths: list[int], rank: int, world_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    owner_lengths = torch.tensor(
        [(length + world_size - 1 - rank) // world_size for length in global_lengths],
        dtype=torch.int32,
        device="cuda",
    )
    max_owner_length = max(
        (length + world_size - 1 - rank) // world_size for length in global_lengths
    )
    pages_per_request = max(2, (max_owner_length + 63) // 64)
    cache = torch.zeros(
        (len(global_lengths) * pages_per_request, 64 * 132),
        dtype=torch.uint8,
        device="cuda",
    )
    page_table = torch.arange(
        cache.size(0), dtype=torch.int32, device="cuda"
    ).view(len(global_lengths), pages_per_request)
    expected = []
    for request, length in enumerate(global_lengths):
        positions = torch.arange(rank, length, world_size, device="cuda")
        expected.append(-positions.to(torch.float32))
        padded = torch.zeros(
            (pages_per_request * 64, 128), dtype=torch.float32, device="cuda"
        )
        for digit in range(7):
            padded[: positions.numel(), digit] = (
                (positions // (8**digit)) % 8
            ).to(torch.float32)
        pages = padded.to(torch.float8_e4m3fn).view(pages_per_request, 64, 128)
        begin = request * pages_per_request
        cache[begin : begin + pages_per_request, : 64 * 128].copy_(
            pages.reshape(pages_per_request, -1).view(torch.uint8)
        )
        scales = torch.ones(
            (pages_per_request, 64), dtype=torch.float32, device="cuda"
        )
        cache[begin : begin + pages_per_request, 64 * 128 :].copy_(
            scales.view(torch.uint8)
        )
    return cache, page_table, owner_lengths, expected


@pytest.mark.parametrize("world_size,rank", [(2, 0), (2, 1), (8, 0), (8, 7)])
def test_production_deepgemm_scores_owner_local_rows(world_size: int, rank: int) -> None:
    global_lengths = [130, 97] if world_size == 2 else [65536, 65722]
    cache, page_table, owner_lengths, expected = _pack_owner_cache(
        global_lengths, rank, world_size
    )
    query, weights = _analytic_query_and_weights(len(global_lengths))
    context_lens = owner_lengths.unsqueeze(1)
    schedule = deep_gemm.get_paged_mqa_logits_metadata(
        context_lens, 64, deep_gemm.get_num_sms()
    )
    scores = Indexer._get_dsa_cache_owner_scores(
        None,
        query,
        weights,
        cache,
        page_table,
        owner_lengths,
        schedule,
    )
    for request, length in enumerate(owner_lengths.cpu().tolist()):
        torch.testing.assert_close(
            scores[request, :length], expected[request], rtol=0, atol=0
        )

if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
