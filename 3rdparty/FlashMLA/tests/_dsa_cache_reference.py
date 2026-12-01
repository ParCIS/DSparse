"""Platform-neutral LRU oracle for DSA Cache Decode fill tests."""

from __future__ import annotations

import dataclasses

import numpy as np


@dataclasses.dataclass(frozen=True)
class DecodeReferenceResult:
    physical_topk: np.ndarray
    cache_metrics: np.ndarray
    cache_tokens: np.ndarray
    lru_slots: np.ndarray


class DecodeCacheReference:
    """In-place hit-protecting LRU oracle for one request and one layer."""

    def __init__(self, capacity: int, physical_slots: np.ndarray | None = None):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.cache_tokens = np.full(capacity, -1, dtype=np.int32)
        self.lru_slots = np.arange(capacity, dtype=np.int16)
        if physical_slots is None:
            physical_slots = np.arange(capacity + 1, dtype=np.int32)
        physical_slots = np.asarray(physical_slots, dtype=np.int32)
        if physical_slots.shape != (capacity + 1,):
            raise ValueError("physical_slots must have shape [capacity + 1]")
        self.physical_slots = physical_slots.copy()

    def reset(self) -> None:
        self.cache_tokens.fill(-1)
        self.lru_slots[:] = np.arange(self.capacity, dtype=np.int16)

    def step(
        self,
        topk: np.ndarray,
        *,
        valid_length: int,
        sequence_length: int,
        metadata_status: int = 0,
    ) -> DecodeReferenceResult:
        topk = np.asarray(topk, dtype=np.int32)
        if topk.ndim != 1:
            raise ValueError("topk must be one-dimensional")
        if not 0 <= valid_length <= topk.size:
            raise ValueError("valid_length must fit topk")
        physical = np.full(topk.shape, -1, dtype=np.int32)
        metrics = np.zeros(3, dtype=np.int32)
        if metadata_status != 0:
            return DecodeReferenceResult(
                physical, metrics, self.cache_tokens.copy(), self.lru_slots.copy()
            )

        valid = topk[:valid_length]
        if np.any(valid < 0):
            raise ValueError("valid TopK prefix must contain legal tokens")
        if np.unique(valid).size != valid.size:
            raise ValueError("valid TopK prefix must contain unique tokens")
        if np.any(topk[valid_length:] != -1):
            raise ValueError("invalid TopK suffix must be -1")

        newest = sequence_length - 1
        token_to_index = {int(token): index for index, token in enumerate(valid)}
        newest_index = token_to_index.pop(newest, None)
        if newest_index is not None:
            physical[newest_index] = self.physical_slots[self.capacity]
            metrics[2] = 1

        hit_slots: list[int] = []
        evictable_slots: list[int] = []
        missing: list[tuple[int, int]] = []
        for slot_value in self.lru_slots.tolist():
            slot = int(slot_value)
            token = int(self.cache_tokens[slot])
            topk_index = token_to_index.pop(token, None)
            if topk_index is None:
                evictable_slots.append(slot)
            else:
                hit_slots.append(slot)
                physical[topk_index] = self.physical_slots[slot]

        for token, topk_index in token_to_index.items():
            missing.append((topk_index, token))
        missing.sort()
        if len(missing) > len(evictable_slots):
            raise ValueError("valid TopK working set exceeds cache capacity")

        filled_slots = evictable_slots[: len(missing)]
        for (topk_index, token), slot in zip(missing, filled_slots):
            self.cache_tokens[slot] = token
            physical[topk_index] = self.physical_slots[slot]

        self.lru_slots[:] = np.asarray(
            evictable_slots[len(missing):] + filled_slots + hit_slots,
            dtype=np.int16,
        )
        metrics[0] = len(hit_slots)
        metrics[1] = len(missing)
        return DecodeReferenceResult(
            physical, metrics, self.cache_tokens.copy(), self.lru_slots.copy()
        )


__all__ = [
    "DecodeCacheReference",
    "DecodeReferenceResult",
]
