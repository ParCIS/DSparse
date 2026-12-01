#!/usr/bin/env bash
# Reproduce Figures 11 (Decode E2E ablation) and 12 (Prefill E2E ablation) on GLM-5.2 (8xH100).
# Usage: bash artifact/figure11_figure12/run.sh [prepare|decode|prefill|plot|all|<config_name>]
set -uo pipefail

ACTION="${1:-all}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../config.sh
source "$SCRIPT_DIR/../config.sh"
# shellcheck source=../common/launch/server_utils.sh
source "$SCRIPT_DIR/../common/launch/server_utils.sh"

RUN_DSPARSE="$DSPARSE_ROOT/artifact/common/launch/run_dsparse.sh"
PYTHON="$DSPARSE_ENV_DIR/bin/python"
PLOT_PY="$AGENTX_ENV_DIR/bin/python"
[[ -x "$PLOT_PY" ]] || PLOT_PY="$PYTHON"

MODEL_PATH="${MODEL_PATH:-$GLM52_MODEL}"
DISTINCT_JSONL="${DISTINCT_JSONL:-$DATA_ROOT/longbench_v2_decode/longbench_v2_128k.jsonl}"
EXP_OUT="${EXP_OUT:-$RESULTS_ROOT/figure11_figure12}"
DECODE_ROOT="${DECODE_ROOT:-$EXP_OUT/e2e_decode_b16}"
PREFILL_ROOT="${PREFILL_ROOT:-$EXP_OUT/e2e_prefill/results}"
H2D_SPLIT_ROOT="${H2D_SPLIT_ROOT:-$EXP_OUT/e2e_prefill/h2d_split}"
FIG_DIR="${FIG_DIR:-$EXP_OUT/figures}"

PREFIX_LEN="${PREFIX_LEN:-131072}"
EXTEND_LEN="${EXTEND_LEN:-4096}"
PREFILL_REPEATS="${PREFILL_REPEATS:-5}"
PROFILE_PREFILL_REPEATS="${PROFILE_PREFILL_REPEATS:-$PREFILL_REPEATS}"
DECODE_BATCH_SIZE="${DECODE_BATCH_SIZE:-16}"
DECODE_WARMUP_STEPS="${DECODE_WARMUP_STEPS:-48}"
DECODE_MEASURE_STEPS="${DECODE_MEASURE_STEPS:-64}"
PROFILE_DECODE_STEPS="${PROFILE_DECODE_STEPS:-16}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-1800}"
SERVER_PORT="${SERVER_PORT:-30000}"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export NO_PROXY="127.0.0.1,localhost,::1,0.0.0.0"
export no_proxy="$NO_PROXY"
export SGLANG_TIMEOUT_KEEP_ALIVE="${SGLANG_TIMEOUT_KEEP_ALIVE:-1800}"

trap '[[ "$CLEANUP_ON_EXIT" -eq 1 ]] && cleanup_server' EXIT

do_prepare() {
    if [[ -f "$DISTINCT_JSONL" ]]; then
        echo "[SKIP] $DISTINCT_JSONL already exists."
        return 0
    fi
    "$PYTHON" "$SCRIPT_DIR/prepare_distinct_prompts.py" \
        --data "$LONGBENCH_V2_JSON" --model "$MODEL_PATH" --out "$DISTINCT_JSONL"
}

run_one_config() {
    local CFG="$1"
    local MODE="$2"
    local OUT_ROOT="$3"
    local OUT_DIR="$OUT_ROOT/$CFG"
    local PROF_DIR="$OUT_DIR/prof_traces"
    local SRV_LOG="$OUT_DIR/sglang_server.log"
    local RUN_LOG="$OUT_DIR/profile_client.log"

    if [[ "$SKIP_EXISTING" -eq 1 && -f "$OUT_DIR/metrics.json" ]]; then
        echo "[$(date '+%F %T')] [$MODE/$CFG] Skipping (metrics.json exists)"
        return 0
    fi

    local HOST_TOKENS_VAL="2293760"
    local CTX_LEN="163840"
    local MAX_REQS=$(( DECODE_BATCH_SIZE + 4 ))
    local CG_MAX_BS="$DECODE_BATCH_SIZE"
    local -a ENV_OVERRIDES=()

    if [[ "$MODE" == "prefill" ]]; then
        HOST_TOKENS_VAL="262144"
        CTX_LEN="262144"
        MAX_REQS=16
        CG_MAX_BS=4
    fi

    case "$CFG" in
        dsparse_tp8_hp_no_reuse)
            ENV_OVERRIDES=(
                "NCCL_MAX_NCHANNELS=${NCCL_MAX_NCHANNELS:-8}"
                "DSPARSE_TP_HEAD_PARALLEL=1"
                "DSPARSE_REPLICATED_PREFILL_INDEXER=1"
                "DSPARSE_REPLICATED_DECODE_INDEXER=1"
                "DSPARSE_NO_DECODE_REUSE=1"
            )
            if [[ "$MODE" != "decode" ]]; then
                ENV_OVERRIDES+=("DSPARSE_NO_PREFILL_REUSE=1")
            fi
            ;;
        dsparse_tp8_hp_reuse)
            ENV_OVERRIDES=(
                "NCCL_MAX_NCHANNELS=${NCCL_MAX_NCHANNELS:-8}"
                "DSPARSE_TP_HEAD_PARALLEL=1"
                "DSPARSE_REPLICATED_PREFILL_INDEXER=1"
                "DSPARSE_REPLICATED_DECODE_INDEXER=1"
            )
            ;;
        dsparse_w8_no_dli)
            MODE="prefill"
            HOST_TOKENS_VAL="262144" CTX_LEN="262144" MAX_REQS=16 CG_MAX_BS=4
            ENV_OVERRIDES=("NCCL_MAX_NCHANNELS=${NCCL_MAX_NCHANNELS:-8}" "DSPARSE_REPLICATED_PREFILL_INDEXER=1")
            ;;
        dsparse_w8_no_dli_decode)
            MODE="decode"
            ENV_OVERRIDES=("NCCL_MAX_NCHANNELS=${NCCL_MAX_NCHANNELS:-8}" "DSPARSE_REPLICATED_PREFILL_INDEXER=1" "DSPARSE_REPLICATED_DECODE_INDEXER=1")
            ;;
        dsparse_w8_full)
            HOST_TOKENS_VAL="5371392"
            CTX_LEN="262144"
            MAX_REQS=$(( DECODE_BATCH_SIZE + 16 ))
            ENV_OVERRIDES=("NCCL_MAX_NCHANNELS=${NCCL_MAX_NCHANNELS:-8}")
            ;;
        *)
            echo "Unknown config: $CFG" >&2
            return 2
            ;;
    esac

    if [[ -n "${DSPARSE_PROFILE_PREFILL_H2D:-}" ]]; then
        ENV_OVERRIDES+=("DSPARSE_PROFILE_PREFILL_H2D=${DSPARSE_PROFILE_PREFILL_H2D}")
    fi

    local -a EXTRA_ARGS=(
        --mem-fraction-static 0.85
        --chunked-prefill-size 8192 --max-prefill-tokens 8192
        --context-length "$CTX_LEN" --page-size 64
        --max-running-requests "$MAX_REQS" --cuda-graph-max-bs "$CG_MAX_BS"
        --disable-piecewise-cuda-graph
        --disable-overlap-schedule
        --enable-cache-report
    )

    mkdir -p "$OUT_DIR" "$PROF_DIR"
    rm -f "$OUT_DIR/metrics.json"
    CLEANUP_ON_EXIT=1
    cleanup_server
    check_gpus_idle || return 1

    echo "[$(date '+%F %T')] E2E Ablation | Mode=$MODE | Config=$CFG -> $OUT_DIR"
    (
        export SGLANG_TORCH_PROFILER_DIR="$PROF_DIR"
        export MODEL="$MODEL_PATH"
        export PORT="$SERVER_PORT"
        export HOST_TOKENS="$HOST_TOKENS_VAL"
        for kv in "${ENV_OVERRIDES[@]}"; do export "$kv"; done
        exec "$RUN_DSPARSE" "${EXTRA_ARGS[@]}"
    ) > "$SRV_LOG" 2>&1 &
    SRV_PID=$!

    if ! wait_http_health "$SRV_PID" "http://127.0.0.1:${SERVER_PORT}/health" "$STARTUP_TIMEOUT"; then
        echo "[$(date '+%F %T')] ERROR: Server failed to start for $CFG (see $SRV_LOG)" >&2
        tail -n 40 "$SRV_LOG" >&2
        cleanup_server
        return 1
    fi

    "$PYTHON" "$SCRIPT_DIR/profile_e2e_ablation.py" \
        --config "$CFG" \
        --mode "$MODE" \
        --server-url "http://127.0.0.1:${SERVER_PORT}" \
        --model "$MODEL_PATH" \
        --longbench-json "$LONGBENCH_V2_JSON" \
        --distinct-jsonl "$DISTINCT_JSONL" \
        --prefix-len "$PREFIX_LEN" \
        --extend-len "$EXTEND_LEN" \
        --prefill-repeats "$PREFILL_REPEATS" \
        --profile-prefill-repeats "$PROFILE_PREFILL_REPEATS" \
        --decode-batch-size "$DECODE_BATCH_SIZE" \
        --decode-warmup-steps "$DECODE_WARMUP_STEPS" \
        --decode-measure-steps "$DECODE_MEASURE_STEPS" \
        --profile-decode-steps "$PROFILE_DECODE_STEPS" \
        --out-dir "$OUT_DIR" \
        --prof-dir "$PROF_DIR" > "$RUN_LOG" 2>&1
    local RC=$?
    cat "$RUN_LOG"
    cleanup_server
    return "$RC"
}

run_decode() {
    do_prepare || return 1
    for C in dsparse_tp8_hp_no_reuse dsparse_tp8_hp_reuse dsparse_w8_no_dli_decode dsparse_w8_full; do
        run_one_config "$C" decode "$DECODE_ROOT" || return 1
    done
}

run_prefill() {
    for C in dsparse_tp8_hp_no_reuse dsparse_tp8_hp_reuse dsparse_w8_no_dli dsparse_w8_full; do
        run_one_config "$C" prefill "$PREFILL_ROOT" || return 1
    done
}

run_plot() {
    mkdir -p "$FIG_DIR"
    "$PLOT_PY" "$SCRIPT_DIR/analyze_e2e_ablation.py" \
        --prefill-root "$PREFILL_ROOT" \
        --h2d-split-root "$H2D_SPLIT_ROOT" \
        --prefill-extend-len "$EXTEND_LEN" \
        --decode-root "$DECODE_ROOT" \
        --decode-batch-size "$DECODE_BATCH_SIZE" \
        --out-dir "$FIG_DIR"
}

case "$ACTION" in
    prepare) do_prepare ;;
    decode)  run_decode ;;
    prefill) run_prefill ;;
    plot)    run_plot ;;
    all)     run_decode && run_prefill && run_plot ;;
    *)       run_one_config "$ACTION" "${MODE_OVERRIDE:-decode}" "${CUSTOM_OUT_ROOT:-$DECODE_ROOT}" ;;
esac
