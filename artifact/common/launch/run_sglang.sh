#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../env/use.sh
source "$SCRIPT_DIR/../../env/use.sh" sglang

MODEL="${MODEL:-${MODEL_PATH:-$GLM52_MODEL}}"
PORT="${PORT:-30000}"

exec python -m sglang.launch_server \
    --model-path "$MODEL" \
    --host 127.0.0.1 --port "$PORT" \
    --tp-size 8 \
    --kv-cache-dtype fp8_e4m3 \
    --disable-shared-experts-fusion \
    --max-running-requests 32 \
    --cuda-graph-max-bs 32 \
    --mem-fraction-static 0.85 \
    --enable-metrics \
    "$@"
