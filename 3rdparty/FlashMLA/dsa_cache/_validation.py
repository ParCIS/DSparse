"""Shared argument validation helpers for CUDA tensor views."""

from __future__ import annotations

import torch


def require_cuda_int32(tensor: torch.Tensor, shape: tuple[int, ...], name: str) -> None:
    if (
        tensor.dtype != torch.int32
        or not tensor.is_cuda
        or not tensor.is_contiguous()
        or tuple(tensor.shape) != shape
    ):
        raise ValueError(f"{name} must be contiguous CUDA int32 {shape}")
