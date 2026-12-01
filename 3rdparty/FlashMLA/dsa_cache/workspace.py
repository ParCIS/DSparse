"""Preallocated workspace for DSA Cache Prefill."""

from __future__ import annotations

import dataclasses

import torch

from .layout import (
    BYTES_PER_TOKEN,
    MAX_CONTEXT,
    PREFILL_BANK_CAPACITY,
    PREFILL_MAX_ROUNDS,
    TOPK,
)

@dataclasses.dataclass
class PrefillWorkspace:
    """Owning dual-bank workspace for active Prefill requests.

    Production calls own the workspace for one complete ``dsa_cache_prefill``
    call. The private test/benchmark Planner bumps ``_plan_generation``;
    its private plan must execute before the workspace is planned again.
    """

    banks: torch.Tensor
    bank_token_to_slot: torch.Tensor
    bank_slot_to_token: torch.Tensor
    working_tokens: torch.Tensor
    missing_tokens: torch.Tensor
    lru_scratch: torch.Tensor
    chunk_bits: torch.Tensor
    desired_bits: torch.Tensor
    request_round_offsets: torch.Tensor
    request_round_counts: torch.Tensor
    actual_rounds: torch.Tensor
    kv_prepare_descriptors: torch.Tensor
    round_kv_prepare_counts: torch.Tensor
    execution_round_offsets: torch.Tensor
    execution_row_ids: torch.Tensor
    physical_remap: torch.Tensor
    compact_remap_scratch: torch.Tensor
    phase_state: torch.Tensor
    status: torch.Tensor
    empty_fresh_kv: torch.Tensor
    max_context: int
    max_active_requests: int
    max_q_rows: int
    topk: int
    max_rounds: int
    _plan_generation: int = 0

    @classmethod
    def allocate(
        cls,
        *,
        device: torch.device | str,
        max_context: int,
        max_active_requests: int,
        max_q_rows: int,
        max_rounds: int,
        bank_capacity: int = PREFILL_BANK_CAPACITY,
        bitset_words_capacity: int | None = None,
    ) -> "PrefillWorkspace":
        if not 0 < max_context <= MAX_CONTEXT:
            raise ValueError(f"max_context must be in [1, {MAX_CONTEXT}]")
        if min(max_active_requests, max_q_rows, max_rounds) <= 0:
            raise ValueError("Prefill workspace dimensions must be positive")
        if max_rounds > PREFILL_MAX_ROUNDS:
            raise ValueError(
                f"max_rounds must not exceed {PREFILL_MAX_ROUNDS}"
            )
        if bank_capacity not in (16384, 32768):
            raise ValueError("Prefill bank capacity must be 16384 or 32768")
        target = torch.device(device)
        i32 = dict(dtype=torch.int32, device=target)
        words = (max_context + 31) // 32
        bitset_words = (
            max_active_requests * max_rounds * words
            if bitset_words_capacity is None
            else max(1, int(bitset_words_capacity))
        )
        return cls(
            banks=torch.empty(
                (2, max_active_requests, bank_capacity, BYTES_PER_TOKEN),
                dtype=torch.uint8,
                device=target,
            ),
            bank_token_to_slot=torch.full(
                (max_active_requests, 2, max_context), -1, **i32
            ),
            bank_slot_to_token=torch.full(
                (max_active_requests, 2, bank_capacity), -1, **i32
            ),
            working_tokens=torch.empty((max_active_requests, bank_capacity), **i32),
            missing_tokens=torch.empty((max_active_requests, bank_capacity), **i32),
            lru_scratch=torch.empty((max_active_requests, bank_capacity), **i32),
            # Flat arenas are packed as [active_request, active_round,
            # launch_words] by each call.  When bitset_words_capacity is passed
            # by a high-water-mark workspace owner, short-context runs avoid
            # reserving the full 1M-context bitset upfront.
            chunk_bits=torch.empty(bitset_words, **i32),
            desired_bits=torch.empty(bitset_words, **i32),
            request_round_offsets=torch.empty((max_active_requests, max_rounds + 1), **i32),
            request_round_counts=torch.empty(max_active_requests, **i32),
            actual_rounds=torch.empty(1, **i32),
            kv_prepare_descriptors=torch.empty((max_q_rows * TOPK, 4), **i32),
            round_kv_prepare_counts=torch.empty(max_rounds, **i32),
            execution_round_offsets=torch.empty(max_rounds + 1, **i32),
            execution_row_ids=torch.empty(max_q_rows, **i32),
            physical_remap=torch.empty((max_q_rows, 1, TOPK), **i32),
            compact_remap_scratch=torch.empty((max_q_rows, 1, TOPK), **i32),
            phase_state=torch.empty(32, **i32),
            status=torch.empty(max_active_requests, **i32),
            empty_fresh_kv=torch.empty((0, BYTES_PER_TOKEN), dtype=torch.uint8, device=target),
            max_context=max_context,
            max_active_requests=max_active_requests,
            max_q_rows=max_q_rows,
            topk=TOPK,
            max_rounds=max_rounds,
        )

    @property
    def capacity(self) -> int:
        return self.banks.size(2)

    def banks_view(self, n: int) -> torch.Tensor:
        """Return a contiguous ``[2, n, capacity, 656]`` view without reallocating."""
        if n == self.max_active_requests:
            return self.banks
        cap = self.capacity
        return self.banks.view(-1)[: 2 * n * cap * BYTES_PER_TOKEN].view(
            2, n, cap, BYTES_PER_TOKEN
        )

    def request_round_offsets_view(self, n: int, rounds: int) -> torch.Tensor:
        """Return a contiguous ``[n, rounds + 1]`` view without reallocating."""
        if rounds == self.max_rounds:
            return self.request_round_offsets[:n]
        return self.request_round_offsets.view(-1)[: n * (rounds + 1)].view(
            n, rounds + 1
        )

    def _next_plan_generation(self) -> int:
        self._plan_generation += 1
        return self._plan_generation


__all__ = [
    "PREFILL_BANK_CAPACITY",
    "PrefillWorkspace",
]
