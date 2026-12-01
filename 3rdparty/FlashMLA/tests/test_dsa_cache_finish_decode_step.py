"""Step-level FreshKV publication for the SGLang Decode contract."""

from __future__ import annotations

import pytest
import torch

from flash_mla import cuda

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

DEVICE = torch.device("cuda:0")
NUM_LAYERS = 3
BATCH = 4
NUM_REQUESTS = 8
MAX_CONTEXT = 160
HOST_ROWS = NUM_REQUESTS * MAX_CONTEXT
BYTES_PER_TOKEN = 656
POISON = 0xAB
REAL_REQUESTS = (2, 5)
SEQUENCE_LENGTHS = (80, 96)


class FinishState:
    def __init__(self, seed: int) -> None:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        self.fresh_kv = (
            torch.randint(
                0,
                256,
                (NUM_LAYERS, BATCH, BYTES_PER_TOKEN),
                dtype=torch.int32,
                generator=generator,
            )
            .to(torch.uint8)
            .to(DEVICE)
        )
        self.host_pool = torch.full(
            (NUM_LAYERS, HOST_ROWS, BYTES_PER_TOKEN),
            POISON,
            dtype=torch.uint8,
            pin_memory=True,
        )
        self.host_locs = torch.arange(HOST_ROWS, dtype=torch.int64, device=DEVICE).view(
            NUM_REQUESTS, MAX_CONTEXT
        )
        self.host_ready_lens = torch.zeros(
            (NUM_LAYERS, NUM_REQUESTS), dtype=torch.int32, device=DEVICE
        )
        self.request_indices = torch.tensor(
            [*REAL_REQUESTS, 0, 0], dtype=torch.int32, device=DEVICE
        )
        self.sequence_lengths = torch.tensor(
            [*SEQUENCE_LENGTHS, 1, 1], dtype=torch.int32, device=DEVICE
        )
        self.num_real_requests = torch.tensor([2], dtype=torch.int32, device=DEVICE)
        self.metadata_status = torch.zeros(1, dtype=torch.int32, device=DEVICE)

    def host_row(self, request: int, position: int) -> int:
        return request * MAX_CONTEXT + position


def run_finish(state: FinishState, *, stage_host: bool = True) -> None:
    cuda._dsa_cache_finish_decode_step(
        state.fresh_kv,
        state.host_pool,
        state.host_locs,
        state.host_ready_lens,
        state.request_indices,
        state.sequence_lengths,
        state.num_real_requests,
        state.metadata_status,
        stage_host,
    )


def assert_real_rows_published(state: FinishState) -> None:
    for layer in range(NUM_LAYERS):
        for row, (request, length) in enumerate(
            zip(REAL_REQUESTS, SEQUENCE_LENGTHS, strict=True)
        ):
            assert int(state.host_ready_lens[layer, request]) == length
            torch.testing.assert_close(
                state.host_pool[layer, state.host_row(request, length - 1)],
                state.fresh_kv[layer, row].cpu(),
                rtol=0,
                atol=0,
            )


def test_finish_stages_and_publishes_only_real_requests() -> None:
    state = FinishState(seed=20260830)
    run_finish(state)
    torch.cuda.synchronize()

    assert_real_rows_published(state)
    assert int(state.host_ready_lens[:, 0].max()) == 0


def test_nonzero_step_status_is_state_preserving() -> None:
    state = FinishState(seed=5150)
    state.metadata_status.fill_(2)
    run_finish(state)
    torch.cuda.synchronize()

    assert int(state.host_ready_lens.max()) == 0
    assert int(state.host_pool.min()) == POISON
    assert int(state.host_pool.max()) == POISON


def test_non_leader_publishes_without_host_staging() -> None:
    state = FinishState(seed=6101)
    run_finish(state, stage_host=False)
    torch.cuda.synchronize()

    for request, length in zip(REAL_REQUESTS, SEQUENCE_LENGTHS, strict=True):
        assert state.host_ready_lens[:, request].cpu().tolist() == [length] * NUM_LAYERS
    assert int(state.host_pool.min()) == POISON
    assert int(state.host_pool.max()) == POISON


def test_cuda_graph_replay_uses_dynamic_real_batch_without_allocation() -> None:
    state = FinishState(seed=7102)
    run_finish(state)
    torch.cuda.synchronize()
    state.host_pool.fill_(POISON)
    state.host_ready_lens.zero_()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_finish(state)
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated(DEVICE)

    state.num_real_requests.fill_(1)
    graph.replay()
    torch.cuda.synchronize()
    first_request, first_length = REAL_REQUESTS[0], SEQUENCE_LENGTHS[0]
    assert (
        state.host_ready_lens[:, first_request].cpu().tolist()
        == [first_length] * NUM_LAYERS
    )
    assert int(state.host_ready_lens[:, REAL_REQUESTS[1]].max()) == 0
    assert torch.cuda.memory_allocated(DEVICE) == allocated
