#!/usr/bin/env bash
# Reproduce Figures 4, 6 and Table 3 from shared 12x128K LongBench-v2 Top-k traces.
# Usage: bash artifact/figure4_table3_figure6/run.sh [collect|analyze|figure4|table3|figure6|all]
set -euo pipefail

ACTION="${1:-all}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../config.sh
source "$SCRIPT_DIR/../config.sh"
# shellcheck source=../common/launch/server_utils.sh
source "$SCRIPT_DIR/../common/launch/server_utils.sh"

TRACE_DIR="${TOPK_TRACE_DIR:-$RESULTS_ROOT/figure4_table3_figure6/topk_traces}"
OUT_DIR="${OUT_DIR:-$RESULTS_ROOT/figure4_table3_figure6/results}"
PROMPTS_JSON="$TRACE_DIR/prompts_128k.json"
LOG_FILE="$TRACE_DIR/sglang_server.log"
SERVER_PORT="${SERVER_PORT:-30000}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-1800}"

PYTHON="$DSPARSE_ENV_DIR/bin/python"
[[ -x "$PYTHON" ]] || PYTHON="$(command -v python3)"
PLOT_PY="$AGENTX_ENV_DIR/bin/python"
[[ -x "$PLOT_PY" ]] || PLOT_PY="$PYTHON"

run_collect() {
    mkdir -p "$TRACE_DIR"
    echo "SKIP" > "$TRACE_DIR/current_tag.txt"

    if [[ ! -f "$PROMPTS_JSON" ]]; then
        echo "[0/3] Preparing 12 diverse 128K LongBench-v2 prompts..."
        "$PYTHON" "$SCRIPT_DIR/prepare_prompts.py" \
            --data "$LONGBENCH_V2_JSON" \
            --model "$GLM52_MODEL" \
            --out "$PROMPTS_JSON"
    fi

    CLEANUP_ON_EXIT=1
    trap '[[ "$CLEANUP_ON_EXIT" -eq 1 ]] && cleanup_server' EXIT
    cleanup_server
    check_gpus_idle

    echo "[1/3] Launching SGLang TP8 server with TOPK_TRACE_DIR=$TRACE_DIR..."
    (
        export TOPK_TRACE_DIR="$TRACE_DIR"
        export MODEL="$GLM52_MODEL"
        export PORT="$SERVER_PORT"
        exec "$DSPARSE_ROOT/artifact/common/launch/run_sglang.sh" \
            --mem-fraction-static 0.85 \
            --chunked-prefill-size 8192 \
            --max-prefill-tokens 8192 \
            --context-length 262144 \
            --page-size 64 \
            --disable-cuda-graph \
            --disable-piecewise-cuda-graph \
            --disable-radix-cache \
            --disable-overlap-schedule
    ) > "$LOG_FILE" 2>&1 &
    SRV_PID=$!

    echo "[2/3] Waiting for server /health (PID=$SRV_PID)..."
    if ! wait_http_health "$SRV_PID" "http://127.0.0.1:${SERVER_PORT}/health" "$STARTUP_TIMEOUT"; then
        echo "ERROR: Server failed to start (see $LOG_FILE)" >&2
        tail -n 40 "$LOG_FILE" >&2
        exit 1
    fi

    echo "[3/3] Collecting top-k traces..."
    "$PYTHON" "$SCRIPT_DIR/collect_traces.py" \
        --server-url "http://127.0.0.1:${SERVER_PORT}" \
        --model "$GLM52_MODEL" \
        --prompts "$PROMPTS_JSON" \
        --trace-dir "$TRACE_DIR"

    cleanup_server
    CLEANUP_ON_EXIT=0
    echo "Trace collection complete under $TRACE_DIR"
}

run_figure4() {
    mkdir -p "$OUT_DIR"
    echo "=== [Figure 4] Step-wise bounded LRU hit rate ==="
    "$PYTHON" "$SCRIPT_DIR/stepwise_lru.py" \
        --trace-dir "$TRACE_DIR" --out-dir "$OUT_DIR" --plot-landmark 64K
}

run_table3() {
    mkdir -p "$OUT_DIR"
    echo "=== [Table 3] Round-wise prefill KV reuse ==="
    "$PLOT_PY" "$SCRIPT_DIR/roundwise_prefill.py" \
        --trace-dir "$TRACE_DIR" --out-dir "$OUT_DIR" --landmark 64K --all-landmarks
}

run_figure6() {
    mkdir -p "$OUT_DIR"
    echo "=== [Figure 6] 8-GPU hash assignment vs. contiguous splitting ==="
    "$PLOT_PY" "$SCRIPT_DIR/hash_assignment.py" \
        --trace-dir "$TRACE_DIR" --out-dir "$OUT_DIR" --plot-landmark 64K --all-landmarks
}

case "$ACTION" in
    collect) run_collect ;;
    figure4) run_figure4 ;;
    table3)  run_table3 ;;
    figure6) run_figure6 ;;
    analyze) run_figure4 && run_table3 && run_figure6 ;;
    all)     run_collect && run_figure4 && run_table3 && run_figure6 ;;
    *)
        echo "Usage: $0 [collect|analyze|figure4|table3|figure6|all]" >&2
        exit 2
        ;;
esac
