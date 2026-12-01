"""Device status codes shared by the DSA Cache Planner and Executor."""

from __future__ import annotations

import torch

_STATUS_MESSAGES = {
    1: "request index is out of range",
    2: "request indices contain duplicates",
    3: "request is already active",
    4: "request is inactive",
    5: "request epoch is stale",
    6: "request epoch overflow",
    7: "initial Host-ready length is out of range",
    8: "slot_to_token contains an out-of-range token",
    9: "slot_to_token contains a duplicate token",
    10: "physical_slots contains a negative location",
    11: "physical_slots contains a duplicate location",
    12: "physical-slot validation hash is full",
    13: "token is neither GPU/Fresh-resident nor Host-ready",
    14: "final set-LRU placement has insufficient destinations",
    15: "final cache entry has no valid recency",
    16: "attention remap could not resolve a planned token",
    17: "Host location is unallocated or invalid",
    18: "Host-ready prefix changed unexpectedly",
}


def raise_for_status(status: torch.Tensor) -> None:
    """Synchronize only in debug/test code and raise for device status."""
    codes = status.cpu().tolist()
    errors = [
        f"entry {index}: {_STATUS_MESSAGES.get(code, f'unknown status {code}')}"
        for index, code in enumerate(codes)
        if code
    ]
    if errors:
        raise RuntimeError("DSA Cache operation failed: " + "; ".join(errors))


__all__ = ["raise_for_status"]
