"""Lifecycle coverage: Host write-through, harness status codes, plan guards."""

from __future__ import annotations

import pytest
import torch

from tests._dsa_test_helpers import (
    DSACacheHarness,
    enqueue_prefill_write_through,
    make_q,
    make_test_environment,
    synthetic_logical_topk,
)
from dsa_cache.errors import raise_for_status
from dsa_cache.host import publish_host_ready_batch, stage_fresh_kv_to_host_batch
from dsa_cache.layout import BYTES_PER_TOKEN, D_V, H_Q
from dsa_cache.prefill import (
    _run_dsa_cache_prefill_executor,
    _run_dsa_cache_prefill_planner,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
DEVICE = torch.device("cuda:0")
S_KV = 4096
TOPK = 2048


def _write_through_env(ready: int):
    return make_test_environment(
        device=DEVICE,
        s_kv=S_KV,
        batch=1,
        decode_capacity=640,
        seed=5150,
        initial_host_ready=ready,
        max_q_rows=8,
        max_rounds=1,
        topk=TOPK,
    )


def test_write_through_publishes_host_readiness() -> None:
    ready = S_KV - 4
    env = _write_through_env(ready)
    fixture = env.fixture
    harness = fixture.harness
    host_rows = fixture.host_pool.buf
    # Corrupt the not-yet-ready Host rows so the copy is observable.
    host_rows[ready:S_KV].fill_(0xAB)
    fresh = env.packed_rows[ready:].clone()
    backup_stream = torch.cuda.Stream()
    ticket = enqueue_prefill_write_through(
        harness,
        fresh,
        host_rows,
        request_index=0,
        layer_id=0,
        expected_epoch=1,
        fresh_begin=ready,
        backup_stream=backup_stream,
    )
    ticket.synchronize()
    torch.testing.assert_close(host_rows[ready:S_KV], fresh.cpu())
    assert int(harness.host.host_ready_lens[0, 0].cpu()) == S_KV


def test_write_through_rejects_stale_epoch() -> None:
    ready = S_KV - 4
    env = _write_through_env(ready)
    fixture = env.fixture
    fresh = env.packed_rows[ready:].clone()
    backup_stream = torch.cuda.Stream()
    ticket = enqueue_prefill_write_through(
        fixture.harness,
        fresh,
        fixture.host_pool.buf,
        request_index=0,
        layer_id=0,
        expected_epoch=999,
        fresh_begin=ready,
        backup_stream=backup_stream,
    )
    with pytest.raises(RuntimeError, match="epoch is stale"):
        ticket.synchronize()
    # Readiness must not advance after a rejected write-back.
    assert int(fixture.harness.host.host_ready_lens[0, 0].cpu()) == ready


def test_batched_stage_then_publish_reports_status_directly() -> None:
    ready = S_KV - 2
    env = _write_through_env(ready)
    fixture = env.fixture
    status = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    requests = torch.tensor([0], dtype=torch.int32, device=DEVICE)
    epochs = torch.tensor([1], dtype=torch.int32, device=DEVICE)
    prefix_lens = torch.tensor([ready], dtype=torch.int32, device=DEVICE)
    final_lens = torch.tensor([S_KV], dtype=torch.int32, device=DEVICE)
    cu = torch.tensor([0, S_KV - ready], dtype=torch.int32, device=DEVICE)
    stage_fresh_kv_to_host_batch(
        fixture.harness.host,
        env.packed_rows[ready:].clone(),
        fixture.host_pool.buf,
        status,
        requests,
        epochs,
        prefix_lens,
        final_lens,
        cu,
        requests,
        epochs,
        final_lens,
        layer_id=0,
    )
    publish_host_ready_batch(
        fixture.harness.host, status, requests, final_lens, layer_id=0
    )
    raise_for_status(status)
    assert int(fixture.harness.host.host_ready_lens[0, 0].cpu()) == S_KV


def test_ragged_batch_stage_is_invisible_until_one_batch_publish() -> None:
    env = make_test_environment(
        device=DEVICE,
        s_kv=64,
        batch=3,
        decode_capacity=640,
        seed=9101,
        initial_host_ready=0,
        max_q_rows=9,
        max_rounds=1,
        topk=TOPK,
    )
    fixture = env.fixture
    prefixes = _i32([0, 5, 9])
    finals = _i32([3, 9, 11])
    fixture.harness.host.host_ready_lens[0].copy_(prefixes)
    cu = _i32([0, 3, 7, 9])
    fresh = torch.arange(
        9 * BYTES_PER_TOKEN, dtype=torch.int64, device=DEVICE
    ).remainder_(251).to(torch.uint8).view(9, BYTES_PER_TOKEN)
    fixture.host_pool.buf.fill_(0xAB)
    status = torch.empty(1, dtype=torch.int32, device=DEVICE)

    stage_fresh_kv_to_host_batch(
        fixture.harness.host,
        fresh,
        fixture.host_pool.buf,
        status,
        fixture.requests,
        fixture.epochs,
        prefixes,
        finals,
        cu,
        fixture.requests,
        fixture.epochs,
        finals,
        layer_id=0,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(
        fixture.harness.host.host_ready_lens[0], prefixes, rtol=0, atol=0
    )
    for request, (begin, end) in enumerate(zip(cu[:-1], cu[1:], strict=True)):
        count = int(end - begin)
        logical_begin = int(finals[request]) - count
        host_begin = request * 64 + logical_begin
        torch.testing.assert_close(
            fixture.host_pool.buf[host_begin : host_begin + count],
            fresh[int(begin) : int(end)].cpu(),
            rtol=0,
            atol=0,
        )

    publish_host_ready_batch(
        fixture.harness.host,
        status,
        fixture.requests,
        finals,
        layer_id=0,
    )
    raise_for_status(status)
    torch.testing.assert_close(
        fixture.harness.host.host_ready_lens[0], finals, rtol=0, atol=0
    )

    # A second chunk reuses the published endpoints as its exact old prefix;
    # no old Host rows are copied again.
    second_finals = finals + _i32([1, 2, 1])
    second_cu = _i32([0, 1, 3, 4])
    second_fresh = torch.arange(
        4 * BYTES_PER_TOKEN, dtype=torch.int64, device=DEVICE
    ).remainder_(239).to(torch.uint8).view(4, BYTES_PER_TOKEN)
    stage_fresh_kv_to_host_batch(
        fixture.harness.host,
        second_fresh,
        fixture.host_pool.buf,
        status,
        fixture.requests,
        fixture.epochs,
        finals,
        second_finals,
        second_cu,
        fixture.requests,
        fixture.epochs,
        second_finals,
        layer_id=0,
    )
    publish_host_ready_batch(
        fixture.harness.host,
        status,
        fixture.requests,
        second_finals,
        layer_id=0,
    )
    raise_for_status(status)
    torch.testing.assert_close(
        fixture.harness.host.host_ready_lens[0], second_finals, rtol=0, atol=0
    )


def test_invalid_host_row_rejects_entire_batch_publication() -> None:
    env = make_test_environment(
        device=DEVICE,
        s_kv=64,
        batch=2,
        decode_capacity=640,
        seed=9102,
        initial_host_ready=0,
        max_q_rows=4,
        max_rounds=1,
        topk=TOPK,
    )
    fixture = env.fixture
    prefixes = _i32([0, 0])
    finals = _i32([2, 2])
    cu = _i32([0, 2, 4])
    fresh = torch.zeros((4, BYTES_PER_TOKEN), dtype=torch.uint8, device=DEVICE)
    fixture.harness.host.host_locs[1, 1] = -1
    status = torch.empty(1, dtype=torch.int32, device=DEVICE)
    stage_fresh_kv_to_host_batch(
        fixture.harness.host,
        fresh,
        fixture.host_pool.buf,
        status,
        fixture.requests,
        fixture.epochs,
        prefixes,
        finals,
        cu,
        fixture.requests,
        fixture.epochs,
        finals,
        layer_id=0,
    )
    publish_host_ready_batch(
        fixture.harness.host,
        status,
        fixture.requests,
        finals,
        layer_id=0,
    )
    with pytest.raises(RuntimeError, match="Host location"):
        raise_for_status(status)
    torch.testing.assert_close(
        fixture.harness.host.host_ready_lens[0], prefixes, rtol=0, atol=0
    )


def test_local_fragment_must_belong_to_the_published_batch() -> None:
    env = make_test_environment(
        device=DEVICE,
        s_kv=64,
        batch=2,
        decode_capacity=640,
        seed=9103,
        initial_host_ready=0,
        max_q_rows=1,
        max_rounds=1,
        topk=TOPK,
    )
    fixture = env.fixture
    status = torch.empty(1, dtype=torch.int32, device=DEVICE)
    batch_requests = _i32([0])
    batch_epochs = _i32([1])
    prefix = _i32([0])
    final = _i32([1])
    stage_fresh_kv_to_host_batch(
        fixture.harness.host,
        torch.zeros((1, BYTES_PER_TOKEN), dtype=torch.uint8, device=DEVICE),
        fixture.host_pool.buf,
        status,
        batch_requests,
        batch_epochs,
        prefix,
        final,
        _i32([0, 1]),
        _i32([1]),
        _i32([1]),
        _i32([1]),
        layer_id=0,
    )
    publish_host_ready_batch(
        fixture.harness.host, status, batch_requests, final, layer_id=0
    )
    with pytest.raises(RuntimeError):
        raise_for_status(status)
    assert int(fixture.harness.host.host_ready_lens[0, 0].cpu()) == 0


def _transition_harness() -> DSACacheHarness:
    requests, capacity, context = 2, 64, 128
    physical = torch.arange(
        requests * (capacity + 1), dtype=torch.int32, device=DEVICE
    ).reshape(requests, capacity + 1)
    host_locs = torch.arange(
        requests * context, dtype=torch.int64, device=DEVICE
    ).reshape(requests, context)
    return DSACacheHarness.create(
        physical, host_locs, num_layers=1, max_context=context
    )


def _i32(values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int32, device=DEVICE)


def _prefill_plan(fixture, logical: torch.Tensor):
    rows = logical.size(0)
    workspace = fixture.prefill_workspace
    return _run_dsa_cache_prefill_planner(
        fixture.harness.host,
        workspace,
        logical,
        _i32([0, rows]),
        fixture.requests[:1],
        fixture.epochs[:1],
        _i32([S_KV]),
        max_seqlen_q=rows,
        max_seqlen_k=S_KV,
        layer_id=0,
    )


def _execute_prefill(plan, q: torch.Tensor, host_pool: torch.Tensor):
    rows = q.size(0)
    out = torch.empty((rows, 1, H_Q, D_V), dtype=torch.bfloat16, device=DEVICE)
    lse = torch.empty((rows, 1, H_Q), dtype=torch.float32, device=DEVICE)
    return _run_dsa_cache_prefill_executor(plan, q, host_pool, out, lse)


def test_harness_transition_status_codes() -> None:
    harness = _transition_harness()
    # 1: request index out of range; 2: duplicate indices in one call.
    status = harness.acquire(_i32([2]), _i32([[0]])).status
    assert status.cpu().tolist() == [1]
    status = harness.acquire(_i32([0, 0]), _i32([[0], [0]])).status
    assert status.cpu().tolist() == [2, 2]
    # 7: initial Host-ready length exceeds max_context.
    status = harness.acquire(_i32([0]), _i32([[129]])).status
    assert status.cpu().tolist() == [7]

    assert harness.acquire(_i32([0]), _i32([[8]])).status.cpu().tolist() == [0]
    # 3: request already active; 5: epoch mismatch; 4: inactive request.
    assert harness.acquire(_i32([0]), _i32([[0]])).status.cpu().tolist() == [3]
    assert harness.reset(_i32([0]), _i32([999])).status.cpu().tolist() == [5]
    assert harness.release(_i32([1]), _i32([1])).status.cpu().tolist() == [4]
    # Happy-path release and re-acquire bump the epoch through the inactive sign.
    assert harness.release(_i32([0]), _i32([1])).status.cpu().tolist() == [0]
    transition = harness.acquire(_i32([0]), _i32([[16]]))
    assert transition.status.cpu().tolist() == [0]
    assert transition.epochs.cpu().tolist() == [2]
    assert int(harness.host.host_ready_lens[0, 0].cpu()) == 16


def test_workspace_generation_guard() -> None:
    rows = 8
    env = make_test_environment(
        device=DEVICE,
        s_kv=S_KV,
        batch=1,
        decode_capacity=640,
        seed=617,
        max_q_rows=rows,
        max_rounds=1,
        topk=TOPK,
    )
    fixture = env.fixture
    logical = synthetic_logical_topk(
        rows, topk=TOPK, modulus=3000, row_stride=37, offset=64, device=DEVICE
    )
    first = _prefill_plan(fixture, logical.clone())
    second = _prefill_plan(fixture, logical.clone())
    with pytest.raises(RuntimeError, match="workspace was reused"):
        _execute_prefill(first, make_q(rows, DEVICE, 41), fixture.host_pool.buf)
    # The newest plan remains executable.
    _execute_prefill(
        second, make_q(rows, DEVICE, 41), fixture.host_pool.buf
    ).raise_for_error()

def test_private_prefill_executor_validates_output_shapes() -> None:
    rows = 8
    env = make_test_environment(
        device=DEVICE,
        s_kv=S_KV,
        batch=1,
        decode_capacity=640,
        seed=918,
        max_q_rows=rows,
        max_rounds=1,
        topk=TOPK,
    )
    fixture = env.fixture
    logical = synthetic_logical_topk(
        rows, topk=TOPK, modulus=3000, row_stride=37, offset=64, device=DEVICE
    )
    plan = _prefill_plan(fixture, logical)
    q = make_q(rows, DEVICE, 77)
    bad_out = torch.empty((rows, 1, 128, 256), dtype=torch.bfloat16, device=DEVICE)
    lse = torch.empty((rows, 1, 128), dtype=torch.float32, device=DEVICE)
    with pytest.raises(ValueError, match="out must"):
        _run_dsa_cache_prefill_executor(
            plan, q, fixture.host_pool.buf, bad_out, lse
        )
