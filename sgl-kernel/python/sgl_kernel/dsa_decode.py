"""SGLang provider for FlashMLA's fixed-state DSA Decode pipeline."""

from __future__ import annotations

import torch

from sgl_kernel import flashmla_ops as _flashmla_ops  # noqa: F401
from distributed.decode_graph import (
    DecodeCollectivePlans,
    DecodeGraphState as _DecodeGraphState,
    DecodeScratchPool as _DecodeScratchPool,
    DecodeStepInputs,
)


class DecodeScratchPool(_DecodeScratchPool):
    """Shared Decode scratch pool bound to the production ``sgl_kernel`` ops."""

    @classmethod
    def allocate(cls, *args, **kwargs):
        return super().allocate(*args, ops=torch.ops.sgl_kernel, **kwargs)


class DecodeGraphState(_DecodeGraphState):
    """Decode state bound to the single production ``sgl_kernel`` extension."""

    @classmethod
    def allocate(cls, *args, **kwargs):
        return super().allocate(*args, ops=torch.ops.sgl_kernel, **kwargs)


__all__ = [
    "DecodeCollectivePlans",
    "DecodeGraphState",
    "DecodeScratchPool",
    "DecodeStepInputs",
]
