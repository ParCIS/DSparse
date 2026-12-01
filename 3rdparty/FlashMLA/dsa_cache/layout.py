"""DeepSeek-V3.2 packed FP8 KV layout and memory model."""

from __future__ import annotations

# V32_FP8Sparse packed KV cache.
D_QK = 576
D_V = 512
D_NOPE = 512
D_ROPE = 64
N_SCALE_TILES = 4
BYTES_PER_TOKEN = D_NOPE + N_SCALE_TILES * 4 + D_ROPE * 2      # = 656
PAGE_SIZE = 64

TOPK = 2048
DECODE_CACHE_CAPACITY = 2 * TOPK
H_Q = 128
H_KV = 1
N_LAYERS = 61
MAX_CONTEXT = 1 << 20

# Prefill call geometry: two ephemeral banks per active request and
# Chunk-8 capacity-safe rounds (8 query rows per planning chunk).
PREFILL_BANK_CAPACITY = 16_384
PREFILL_ROUND_ROWS = 8
PREFILL_MAX_ROUNDS = 1024

# KV-source kind codes, shared by the CUDA Planner and the reference oracle.
# Prefill and Decode use different schemas: Prefill has three miss
# sources (1=Host, 2=other-bank D2D, 3=FreshKV), Decode has no other bank
# (1=Host, 2=FreshKV).  Code 0 is never emitted.
PREFILL_KV_SOURCE_HOST = 1
PREFILL_KV_SOURCE_BANK = 2
PREFILL_KV_SOURCE_FRESH = 3
DECODE_KV_SOURCE_HOST = 1
DECODE_KV_SOURCE_FRESH = 2

assert BYTES_PER_TOKEN == 656
