"""Single source of truth for DSA Cache layout and runtime constants."""

from __future__ import annotations

from dsa_cache.layout import (
    BYTES_PER_TOKEN,
    D_NOPE,
    D_QK,
    D_ROPE,
    D_V,
    MAX_CONTEXT,
    PAGE_SIZE,
    PREFILL_ROUND_ROWS,
    TOPK,
)

# Per-page packed FP8 indexer K+scale bytes: 64 tokens * (128B fp8 + 4B fp32 scale).
INDEXER_PAGE_BYTES = PAGE_SIZE * (128 + 4)

# Absorbed query dimensions for DSA Cache (512 nope + 64 rope = 576).
QK_DIM = D_QK
Q_NOPE_DIM = D_NOPE

# Bounded fallback chunk size when full-VMA cudaHostRegister is unsupported.
HOST_REGISTER_FALLBACK_CHUNK_BYTES = 32 << 20

__all__ = [
    "BYTES_PER_TOKEN",
    "D_NOPE",
    "D_QK",
    "D_ROPE",
    "D_V",
    "HOST_REGISTER_FALLBACK_CHUNK_BYTES",
    "INDEXER_PAGE_BYTES",
    "MAX_CONTEXT",
    "PAGE_SIZE",
    "PREFILL_ROUND_ROWS",
    "QK_DIM",
    "Q_NOPE_DIM",
    "TOPK",
]
