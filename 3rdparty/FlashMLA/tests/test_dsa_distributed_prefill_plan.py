"""Platform-neutral request-major distributed Prefill metadata tests."""

from __future__ import annotations

import numpy as np
import pytest

from distributed.prefill_plan import _build_prefill_batch_metadata


def test_request_major_sequence_lengths_and_rank_fragments() -> None:
    metadata = _build_prefill_batch_metadata(
        np.array([0, 10, 100], dtype=np.int32),
        np.array([3, 2, 4], dtype=np.int32),
        query_offset=2,
        local_query_count=5,
        max_context=256,
    )
    assert metadata.sequence_lengths.tolist() == [1, 2, 3, 11, 12, 101, 102, 103, 104]
    # Global interval [2, 7) intersects request 0 at its final row, all of
    # request 1, and the first two rows of request 2.
    assert metadata.local_request_ordinals.tolist() == [0, 1, 2]
    assert metadata.local_cu_seqlens_q.tolist() == [0, 1, 3, 5]
    assert metadata.local_fragment_kv_lens.tolist() == [3, 12, 102]
    assert metadata.final_kv_lens.tolist() == [3, 12, 104]


def test_rank_with_no_local_queries_has_empty_fragment_metadata() -> None:
    metadata = _build_prefill_batch_metadata(
        np.array([0], dtype=np.int32),
        np.array([1], dtype=np.int32),
        query_offset=1,
        local_query_count=0,
        max_context=8,
    )
    assert metadata.sequence_lengths.tolist() == [1]
    assert metadata.local_request_ordinals.tolist() == []
    assert metadata.local_cu_seqlens_q.tolist() == [0]
    assert metadata.local_fragment_kv_lens.tolist() == []


@pytest.mark.parametrize("world_size", [1, 2, 4, 8])
def test_global_8k_times_world_boundary_keeps_each_owner_at_8k(
    world_size: int,
) -> None:
    total = 8192 * world_size
    for rank in range(world_size):
        metadata = _build_prefill_batch_metadata(
            np.array([0], dtype=np.int32),
            np.array([total], dtype=np.int32),
            query_offset=rank * 8192,
            local_query_count=8192,
            max_context=total,
        )
        assert metadata.local_cu_seqlens_q.tolist() == [0, 8192]
        assert metadata.local_fragment_kv_lens.tolist() == [(rank + 1) * 8192]


@pytest.mark.parametrize(
    ("prefix", "extend", "message"),
    [
        ([0], [0], "extend lengths positive"),
        ([-1], [1], "prefix lengths"),
        ([7], [2], "max_context"),
    ],
)
def test_invalid_batch_metadata_is_rejected(prefix, extend, message) -> None:
    with pytest.raises(ValueError, match=message):
        _build_prefill_batch_metadata(
            np.array(prefix, dtype=np.int32),
            np.array(extend, dtype=np.int32),
            query_offset=0,
            local_query_count=0,
            max_context=8,
        )
