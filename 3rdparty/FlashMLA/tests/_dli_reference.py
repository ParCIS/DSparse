from __future__ import annotations

import torch

from dsa_cache.layout import TOPK

DLI_TOPK = TOPK


def mix32_reference(tokens: torch.Tensor) -> torch.Tensor:
    """Bit-exact CPU/CUDA reference for the kernel's uint32 owner hash."""
    values = tokens.to(torch.int64) & 0xFFFFFFFF
    values = ((values ^ (values >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    values = ((values ^ (values >> 15)) * 0x846CA68B) & 0xFFFFFFFF
    return (values ^ (values >> 16)) & 0xFFFFFFFF


def partition_topk_reference(
    global_topk: torch.Tensor,
    world_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference fixed-quota hash partition with deterministic rebalance.

    Natural owners are compacted in TopK order. Overflow tokens are then
    assigned, in that same order, to the first owner with remaining quota.
    """
    if world_size not in (2, 4, 8):
        raise ValueError("world_size must be 2, 4, or 8")
    if global_topk.dim() != 2 or global_topk.size(1) != DLI_TOPK:
        raise ValueError("global_topk must be [num_queries, 2048]")
    quota = DLI_TOPK // world_size
    positions = torch.full(
        (world_size, global_topk.size(0), quota),
        -1,
        dtype=torch.int32,
        device=global_topk.device,
    )
    lengths = torch.zeros(
        (world_size, global_topk.size(0)),
        dtype=torch.int32,
        device=global_topk.device,
    )
    for query in range(global_topk.size(0)):
        valid = global_topk[query][global_topk[query] >= 0]
        owners = (mix32_reference(valid) & (world_size - 1)).tolist()
        natural_counts = [0] * world_size
        encoded_owners: list[int | None] = []
        overflow_indices: list[int] = []
        for index, owner in enumerate(owners):
            if natural_counts[owner] < quota:
                natural_counts[owner] += 1
                encoded_owners.append(owner)
            else:
                encoded_owners.append(None)
                overflow_indices.append(index)
        cursor = 0
        for owner in range(world_size):
            deficit = quota - natural_counts[owner]
            take = min(deficit, len(overflow_indices) - cursor)
            for index in overflow_indices[cursor : cursor + take]:
                encoded_owners[index] = owner
            cursor += take
        if cursor != len(overflow_indices):
            raise AssertionError("fixed TopK quotas cannot cover valid tokens")
        buckets: list[list[int]] = [[] for _ in range(world_size)]
        for token, owner in zip(valid.tolist(), encoded_owners, strict=True):
            assert owner is not None
            buckets[owner].append(token)
        for owner, bucket in enumerate(buckets):
            size = len(bucket)
            lengths[owner, query] = size
            if size:
                positions[owner, query, :size] = torch.tensor(
                    bucket, dtype=torch.int32, device=global_topk.device
                )
    return positions, lengths
