#!/usr/bin/env bash
# Reproduce Figure 2: GLM-5.2 indexer latency share across 16K-128K cached prefixes.
# Usage: bash artifact/figure2/run.sh [all|profile|plot]
set -euo pipefail

ACTION="${1:-all}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../config.sh
source "$SCRIPT_DIR/../config.sh"
# shellcheck source=../common/launch/server_utils.sh
source "$SCRIPT_DIR/../common/launch/server_utils.sh"

OUT_ROOT="${OUT_ROOT:-$RESULTS_ROOT/figure2}"
PROF_DIR="$OUT_ROOT/prof_traces"
FIG_DIR="$OUT_ROOT/figures"
SRV_LOG="$OUT_ROOT/sglang_server.log"
SERVER_PORT="${SERVER_PORT:-30000}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-1800}"

run_profile() {
    mkdir -p "$PROF_DIR" "$FIG_DIR"
    CLEANUP_ON_EXIT=1
    trap '[[ "$CLEANUP_ON_EXIT" -eq 1 ]] && cleanup_server' EXIT
    cleanup_server
    check_gpus_idle

    echo "[$(date '+%F %T')] Launching SGLang TP8 server (DSPARSE_PROFILE_INDEXER=1)..."
    (
        export DSPARSE_PROFILE_INDEXER=1
        export SGLANG_TORCH_PROFILER_DIR="$PROF_DIR"
        export MODEL="$GLM52_MODEL"
        export PORT="$SERVER_PORT"
        exec "$DSPARSE_ROOT/artifact/common/launch/run_sglang.sh" \
            --mem-fraction-static 0.85 \
            --chunked-prefill-size 8192 \
            --max-prefill-tokens 8192 \
            --context-length 262144 \
            --page-size 64 \
            --cuda-graph-max-bs 32 \
            --disable-piecewise-cuda-graph \
            --disable-overlap-schedule \
            --enable-cache-report
    ) > "$SRV_LOG" 2>&1 &
    SRV_PID=$!

    if ! wait_http_health "$SRV_PID" "http://127.0.0.1:${SERVER_PORT}/health" "$STARTUP_TIMEOUT"; then
        echo "ERROR: SGLang server failed to start (see $SRV_LOG)" >&2
        tail -n 40 "$SRV_LOG" >&2
        exit 1
    fi

    "$DSPARSE_ENV_DIR/bin/python" "$SCRIPT_DIR/profile_indexer.py" \
        --server-url "http://127.0.0.1:${SERVER_PORT}" \
        --model "$GLM52_MODEL" \
        --longbench-json "$LONGBENCH_V2_JSON" \
        --out-root "$PROF_DIR"

    cleanup_server
    CLEANUP_ON_EXIT=0
}

run_plot() {
    mkdir -p "$FIG_DIR"
    local py="$AGENTX_ENV_DIR/bin/python"
    [[ -x "$py" ]] || py="$DSPARSE_ENV_DIR/bin/python"
    "$py" "$SCRIPT_DIR/analyze_and_plot.py" \
        --prof-dir "$PROF_DIR" \
        --out-dir "$FIG_DIR"
}

case "$ACTION" in
    profile) run_profile ;;
    plot)    run_plot ;;
    all)     run_profile && run_plot ;;
    *)
        echo "Usage: $0 [all|profile|plot]" >&2
        exit 2
        ;;
esac
