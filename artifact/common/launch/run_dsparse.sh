#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../env/use.sh
source "$SCRIPT_DIR/../../env/use.sh" dsparse

MODEL="${MODEL:-${MODEL_PATH:-$GLM52_MODEL}}"
PORT="${PORT:-30000}"
HOST_TOKENS="${HOST_TOKENS:-1048576}"

exec python -m sglang.launch_server \
    --model-path "$MODEL" \
    --host 127.0.0.1 --port "$PORT" \
    --tp-size 8 \
    --kv-cache-dtype fp8_e4m3 \
    --page-size 64 \
    --disable-shared-experts-fusion \
    --enable-dsa-cache \
    --dsa-cache-host-tokens "$HOST_TOKENS" \
    --max-total-tokens "$HOST_TOKENS" \
    --max-running-requests 32 \
    --mem-fraction-static 0.85 \
    --enable-metrics \
    "$@"
