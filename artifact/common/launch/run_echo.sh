#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../env/use.sh
source "$SCRIPT_DIR/../../env/use.sh" echo

MODEL="${MODEL:-${MODEL_PATH:-$GLM52_MODEL}}"
PORT="${PORT:-30000}"

export NSA_KV_OFFLOAD="${NSA_KV_OFFLOAD:-1}"
export NSA_DEV_CACHE_SIZE="${NSA_DEV_CACHE_SIZE:-98304}"
export SGLANG_NSA_FUSE_LOGITS_RECALL_DECODE="${SGLANG_NSA_FUSE_LOGITS_RECALL_DECODE:-0}"
export SGLANG_NSA_FUSE_LOGITS_RECALL_EXTEND="${SGLANG_NSA_FUSE_LOGITS_RECALL_EXTEND:-0}"
export ECHO_DIAG_STATS="${ECHO_DIAG_STATS:-0}"

exec python -m sglang.launch_server \
    --model-path "$MODEL" \
    --host 127.0.0.1 --port "$PORT" \
    --tp-size 8 --dp-size 8 --enable-dp-attention \
    --dtype bfloat16 \
    --kv-cache-dtype fp8_e4m3 \
    --quantization awq_marlin \
    --disable-shared-experts-fusion \
    --disable-overlap-schedule \
    --enable-metrics \
    "$@"
