"""Ragged call-local Prefill tests."""

from __future__ import annotations

import pytest
import torch

from tests._dsa_test_helpers import (
    ResidentAttention,
    make_q,
    make_test_environment,
    synthetic_logical_topk,
)
from dsa_cache.layout import D_V, H_Q
from dsa_cache.prefill import dsa_cache_prefill

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
DEVICE = torch.device("cuda:0")
S_KV = 4096
TOPK = 2048


def _environment(lengths: list[int]):
    return make_test_environment(
        device=DEVICE,
        s_kv=S_KV,
        batch=len(lengths),
        decode_capacity=640,
        seed=8307 + sum(lengths),
        max_q_rows=sum(lengths),
        max_rounds=(max(lengths) + 7) // 8,
        topk=TOPK,
    )


def _outputs(rows: int, q_heads: int = H_Q):
    return (
        torch.empty((rows, 1, q_heads, D_V), dtype=torch.bfloat16, device=DEVICE),
        torch.empty((rows, 1, q_heads), dtype=torch.float32, device=DEVICE),
    )


@pytest.mark.parametrize("lengths", [[9, 17], [1, 17], [8, 8, 3]])
def test_ragged_prefill_matches_resident_and_exact_row_reorder(lengths: list[int]) -> None:
    env = _environment(lengths)
    fixture = env.fixture
    total = sum(lengths)
    logical = synthetic_logical_topk(
        total, topk=TOPK, modulus=3000, row_stride=89, offset=64, device=DEVICE
    )
    q = make_q(total, DEVICE, 6200 + total)
    cu = torch.tensor(
        [0, *torch.tensor(lengths).cumsum(0).tolist()],
        dtype=torch.int32,
        device=DEVICE,
    )
    kv_lens = torch.full((len(lengths),), S_KV, dtype=torch.int32, device=DEVICE)
    before = fixture.harness.decode.cache_tokens.clone()
    out, lse = _outputs(total)
    result = dsa_cache_prefill(
        fixture.harness.host,
        fixture.prefill_workspace,
        logical,
        q,
        fixture.host_pool.buf,
        cu,
        fixture.requests,
        fixture.epochs,
        kv_lens,
        out,
        lse,
        max_seqlen_q=max(lengths),
        max_seqlen_k=S_KV,
        layer_id=0,
    ).raise_for_error()
    expected = ResidentAttention(env.packed, lengths)(q, logical)
    torch.testing.assert_close(result.out, expected[0], rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(result.lse, expected[1].transpose(1, 2), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(fixture.harness.decode.cache_tokens, before)


def test_incremental_prefill_preserves_existing_decode_cache_bitwise() -> None:
    env = _environment([9, 7])
    fixture = env.fixture
    fixture.harness.decode.cache_tokens.random_(-1, 3000)
    fixture.harness.decode.lru_slots.copy_(
        torch.arange(640, dtype=torch.int16, device=DEVICE).view(1, 1, -1).expand_as(
            fixture.harness.decode.lru_slots
        )
    )
    snapshots = tuple(
        value.clone()
        for value in (
            fixture.harness.decode.cache_tokens,
            fixture.harness.decode.lru_slots,
        )
    )
    lengths = [9, 7]
    total = sum(lengths)
    cu = torch.tensor([0, 9, 16], dtype=torch.int32, device=DEVICE)
    logical = synthetic_logical_topk(
        total, topk=TOPK, modulus=3000, row_stride=3, device=DEVICE
    )
    q = make_q(total, DEVICE, 44)
    out, lse = _outputs(total)
    dsa_cache_prefill(
        fixture.harness.host,
        fixture.prefill_workspace,
        logical,
        q,
        fixture.host_pool.buf,
        cu,
        fixture.requests,
        fixture.epochs,
        torch.full((2,), S_KV, dtype=torch.int32, device=DEVICE),
        out,
        lse,
        max_seqlen_q=9,
        max_seqlen_k=S_KV,
        layer_id=0,
    ).raise_for_error()
    for actual, expected in zip(
        (
            fixture.harness.decode.cache_tokens,
            fixture.harness.decode.lru_slots,
        ), snapshots, strict=True,
    ):
        torch.testing.assert_close(actual, expected)


def test_ragged_stale_epoch_invalidates_only_stale_request() -> None:
    lengths = [1, 9]
    env = _environment(lengths)
    fixture = env.fixture
    logical = synthetic_logical_topk(
        10, topk=TOPK, modulus=3000, row_stride=5, device=DEVICE
    )
    cu = torch.tensor([0, 1, 10], dtype=torch.int32, device=DEVICE)
    q = make_q(10, DEVICE, 55)
    out, lse = _outputs(10)
    fixture.harness.reset(fixture.requests[:1], fixture.epochs[:1]).raise_for_error()
    with pytest.raises(RuntimeError, match="epoch is stale"):
        dsa_cache_prefill(
            fixture.harness.host,
            fixture.prefill_workspace,
            logical,
            q,
            fixture.host_pool.buf,
            cu,
            fixture.requests,
            fixture.epochs,
            torch.full((2,), S_KV, dtype=torch.int32, device=DEVICE),
            out,
            lse,
            max_seqlen_q=9,
            max_seqlen_k=S_KV,
            layer_id=0,
        ).raise_for_error()


def test_ragged_multi_round_requests_are_aligned_to_global_round_tail() -> None:
    """A short request joins the final global round of a longer request.

    Every eight-row chunk below contains 16K distinct tokens.  Combining two
    chunks would exceed one Prefill bank, so request 0 has one round while
    request 1 has three.  This exercises the global/local round conversion
    rather than the common single-round ragged path.
    """
    lengths = [8, 24]
    s_kv = 65536
    env = make_test_environment(
        device=DEVICE,
        s_kv=s_kv,
        batch=2,
        decode_capacity=640,
        seed=9917,
        max_q_rows=sum(lengths),
        max_rounds=3,
        topk=TOPK,
    )
    fixture = env.fixture
    total = sum(lengths)
    logical = torch.empty((total, 1, TOPK), dtype=torch.int32, device=DEVICE)
    row_tokens = torch.arange(TOPK, dtype=torch.int32, device=DEVICE)
    for row in range(lengths[0]):
        logical[row, 0] = row_tokens + row * TOPK
    request_one_begin = lengths[0]
    for local_row in range(lengths[1]):
        logical[request_one_begin + local_row, 0] = (
            row_tokens + local_row * TOPK
        )
    q = make_q(total, DEVICE, 9921, 64)
    cu = torch.tensor([0, lengths[0], total], dtype=torch.int32, device=DEVICE)
    kv_lens = torch.full((2,), s_kv, dtype=torch.int32, device=DEVICE)
    out, lse = _outputs(total, 64)

    result = dsa_cache_prefill(
        fixture.harness.host,
        fixture.prefill_workspace,
        logical,
        q,
        fixture.host_pool.buf,
        cu,
        fixture.requests,
        fixture.epochs,
        kv_lens,
        out,
        lse,
        max_seqlen_q=max(lengths),
        max_seqlen_k=s_kv,
        layer_id=0,
    ).raise_for_error()

    workspace = fixture.prefill_workspace
    assert workspace.request_round_counts[:2].cpu().tolist() == [1, 3]
    assert int(workspace.actual_rounds.cpu()[0]) == 3
    assert workspace.execution_round_offsets[:4].cpu().tolist() == [0, 8, 16, 32]
    assert workspace.execution_row_ids[:total].cpu().tolist() == [
        *range(8, 16),
        *range(16, 24),
        *range(0, 8),
        *range(24, 32),
    ]
    expected = ResidentAttention(env.packed, lengths)(q, logical)
    torch.testing.assert_close(result.out, expected[0], rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(
        result.lse, expected[1].transpose(1, 2), rtol=2e-2, atol=2e-2
    )
