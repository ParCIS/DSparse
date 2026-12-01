"""DSA's active count must survive DPA padding and the eager FB view."""
import dataclasses
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention.dsa_cache_backend import DSACacheAttentionBackend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode


@pytest.mark.parametrize(
    "real,padded",
    [(1, 4), (2, 4), (3, 4), (5, 8), (4, 4), (8, 8), (1, 1), (1, 2), (0, 4)],
)
def test_eager_padding_preserves_active_requests(real, padded):
    backend, fb, buckets = make_backend_and_batch(real, padded)
    fb._original_batch_size = real
    view = dataclasses.replace(fb)
    assert not hasattr(view, "_original_batch_size")
    backend.init_forward_metadata_out_graph(view)
    assert backend.coordinator.num_real_reqs.item() == real
    assert buckets == [padded]


def make_backend_and_batch(real, padded):
    buckets = []
    coordinator = SimpleNamespace(
        num_real_reqs=torch.zeros(1, dtype=torch.int32),
        create_decode_bucket=lambda size: buckets.append(size),
    )
    backend = DSACacheAttentionBackend(SimpleNamespace(
        dsa_cache_coordinator=coordinator, kv_cache_dtype=torch.uint8,
        server_args=SimpleNamespace(enable_dsa_cache=True),
    ))
    fb = ForwardBatch(
        forward_mode=ForwardMode.DECODE if real else ForwardMode.IDLE,
        batch_size=padded, input_ids=torch.zeros(padded, dtype=torch.int64),
        req_pool_indices=torch.zeros(padded, dtype=torch.int64),
        seq_lens=torch.ones(padded, dtype=torch.int32),
        out_cache_loc=torch.zeros(padded, dtype=torch.int64), seq_lens_sum=padded,
        num_token_non_padded_cpu=real,
    )
    return backend, fb, buckets


def test_capture_uses_bucket_capacity():
    backend, fb, _ = make_backend_and_batch(1, 4)
    backend.init_forward_metadata_out_graph(fb, in_capture=True)
    assert backend.coordinator.num_real_reqs.item() == 4


def test_missing_cpu_count_uses_unpadded_batch_size():
    backend, fb, _ = make_backend_and_batch(2, 2)
    fb.num_token_non_padded_cpu = None
    backend.init_forward_metadata_out_graph(fb)
    assert backend.coordinator.num_real_reqs.item() == 2


def test_idle_does_not_use_stale_nonzero_count():
    backend, fb, _ = make_backend_and_batch(0, 4)
    fb.num_token_non_padded_cpu = 4
    backend.init_forward_metadata_out_graph(fb)
    assert backend.coordinator.num_real_reqs.item() == 0


def test_max_decode_batch_size_covers_eager_and_dpa_padding():
    from sglang.srt.model_executor.model_runner import ModelRunner

    runner = object.__new__(ModelRunner)
    runner.server_args = SimpleNamespace(
        cuda_graph_bs=[1, 2, 4, 8, 16, 32],
        enable_dp_attention=False,
    )
    runner.req_to_token_pool = SimpleNamespace(
        req_to_token=SimpleNamespace(shape=(129, 64))
    )
    assert runner._dsa_cache_max_decode_batch_size() == 128

    runner.server_args = SimpleNamespace(
        cuda_graph_bs=[1, 2, 4],
        enable_dp_attention=True,
    )
    runner.req_to_token_pool = SimpleNamespace(
        req_to_token=SimpleNamespace(shape=(6, 64))
    )
    runner.attention_tp_group = SimpleNamespace(world_size=4)
    assert runner._dsa_cache_max_decode_batch_size() == 8


def test_init_cuda_graph_state_sizes_pool_for_eager_decode():
    pool_calls = []
    coordinator = SimpleNamespace(
        max_decode_batch_size=128,
        init_decode_bucket_pool=lambda max_bs: pool_calls.append(max_bs),
    )
    backend = DSACacheAttentionBackend(
        SimpleNamespace(
            dsa_cache_coordinator=coordinator,
            kv_cache_dtype=torch.uint8,
            server_args=SimpleNamespace(enable_dsa_cache=True),
        )
    )
    backend.init_cuda_graph_state(max_bs=32, max_num_tokens=32)
    assert pool_calls == [128]
