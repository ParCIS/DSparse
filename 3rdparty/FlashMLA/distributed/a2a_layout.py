"""Shared byte layout for packed partial-output/LSE all-to-all."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PackedA2AShape:
    world_size: int
    num_queries: int
    local_heads: int
    value_dim: int

    @property
    def partial_bytes_per_rank(self) -> int:
        return self.num_queries * self.local_heads * self.value_dim * 2

    @property
    def lse_bytes_per_rank(self) -> int:
        return self.num_queries * self.local_heads * 4

    @property
    def chunk_bytes(self) -> int:
        return self.partial_bytes_per_rank + self.lse_bytes_per_rank

    @property
    def total_bytes(self) -> int:
        return self.world_size * self.chunk_bytes


__all__ = ["PackedA2AShape"]
