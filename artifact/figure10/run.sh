#!/usr/bin/env bash
# Reproduce Figure 10: 315-turn 714K long-context Weka session on GLM-5.2.
# Usage: bash artifact/figure10/run.sh <prepare|dsparse|tp|dpa|hisparse|echo|all|plot>
set -uo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <prepare|dsparse|tp|dpa|hisparse|echo|all|plot>" >&2
    exit 2
fi

ACTION="$1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../config.sh
source "$SCRIPT_DIR/../config.sh"
# shellcheck source=../common/launch/server_utils.sh
source "$SCRIPT_DIR/../common/launch/server_utils.sh"

RUN_SGLANG="$DSPARSE_ROOT/artifact/common/launch/run_sglang.sh"
RUN_DSPARSE="$DSPARSE_ROOT/artifact/common/launch/run_dsparse.sh"
RUN_ECHO="$DSPARSE_ROOT/artifact/common/launch/run_echo.sh"
DP_PROXY="$DSPARSE_ROOT/artifact/common/launch/dp_sticky_proxy.py"
AGENTX_PY="$AGENTX_ENV_DIR/bin/python"
AIPERF_BIN="$AGENTX_ENV_DIR/bin/aiperf"

MODEL_PATH="${MODEL_PATH:-$GLM52_MODEL}"
TRACE_ID="${TRACE_ID:-debc7f69e2c2}"
TRACE_DIR="${TRACE_DIR:-$DATA_ROOT/weka_long_context}"
TRACE_JSON="$TRACE_DIR/${TRACE_ID}.json"
TRACE_META="$TRACE_DIR/${TRACE_ID}_meta.json"
EXP_OUT="${EXP_OUT:-$RESULTS_ROOT/figure10}"
OUT_RESULTS="${OUT_RESULTS:-$EXP_OUT/results}"
OUT_FIGURES="${OUT_FIGURES:-$EXP_OUT/figures}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-2400}"
REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-600}"
SERVER_PORT="${SERVER_PORT:-30000}"
ROUTER_PORT="${ROUTER_PORT:-30001}"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export NO_PROXY="127.0.0.1,localhost,::1,0.0.0.0"
export no_proxy="$NO_PROXY"
export SGLANG_TIMEOUT_KEEP_ALIVE="${SGLANG_TIMEOUT_KEEP_ALIVE:-600}"

do_prepare() {
    "$AGENTX_PY" "$SCRIPT_DIR/prepare_trace.py" \
        --src "$WEKA_TRACES_JSONL" --trace-id "$TRACE_ID" --out-dir "$TRACE_DIR"
}

do_plot() {
    mkdir -p "$OUT_FIGURES"
    "$AGENTX_PY" "$SCRIPT_DIR/plot_long_context.py" \
        --results-dir "$OUT_RESULTS" \
        --out-dir "$OUT_FIGURES" \
        --trace-meta "$TRACE_META"
}

if [[ "$ACTION" == "prepare" ]]; then
    do_prepare
    exit 0
elif [[ "$ACTION" == "plot" ]]; then
    do_plot
    exit 0
fi

if [[ ! -f "$TRACE_JSON" || ! -f "$TRACE_META" ]]; then
    do_prepare || exit 1
fi
NUM_TURNS=$("$AGENTX_PY" -c "import json; print(json.load(open('$TRACE_META'))['num_turns'])")

trap '[[ "$CLEANUP_ON_EXIT" -eq 1 ]] && cleanup_server' EXIT

run_one_method() {
    local METHOD="$1"
    local OUT_DIR="$OUT_RESULTS/$METHOD"
    local SRV_LOG="$OUT_DIR/sglang_server.log"
    local RTR_LOG="$OUT_DIR/sglang_router.log"
    local RUN_LOG="$OUT_DIR/agentx_profile.log"

    if [[ "$SKIP_EXISTING" -eq 1 && -f "$OUT_DIR/profile_export.jsonl" ]]; then
        echo "[$(date '+%F %T')] [$METHOD] Skipping (already exists; set SKIP_EXISTING=0 to rerun)"
        return 0
    fi

    local USE_ROUTER=0
    local HOST_TOKENS_VAL=""
    local LAUNCHER="$RUN_SGLANG"
    local -a EXTRA_ARGS=()

    case "$METHOD" in
        dsparse)
            LAUNCHER="$RUN_DSPARSE"
            HOST_TOKENS_VAL="5371392"
            export NCCL_MAX_NCHANNELS="${NCCL_MAX_NCHANNELS:-8}"
            EXTRA_ARGS=(
                --mem-fraction-static 0.85
                --chunked-prefill-size 8192 --max-prefill-tokens 8192
                --context-length 1048576 --page-size 64
                --max-running-requests 16 --cuda-graph-max-bs 4
                --enable-cache-report
            )
            ;;
        tp)
            EXTRA_ARGS=(
                --mem-fraction-static 0.85
                --chunked-prefill-size 8192 --max-prefill-tokens 8192
                --context-length 425984 --page-size 64
                --max-running-requests 128 --cuda-graph-max-bs 64
                --disable-piecewise-cuda-graph
                --enable-cache-report
            )
            ;;
        dpa)
            USE_ROUTER=1
            EXTRA_ARGS=(
                --dp-size 8 --enable-dp-attention --mem-fraction-static 0.96
                --chunked-prefill-size 4096 --max-prefill-tokens 4096
                --context-length 425984 --page-size 64
                --max-running-requests 128 --cuda-graph-max-bs 64
                --enable-cache-report
            )
            ;;
        hisparse)
            USE_ROUTER=1
            export NCCL_MAX_NCHANNELS="${NCCL_MAX_NCHANNELS:-8}"
            EXTRA_ARGS=(
                --dp-size 8 --enable-dp-attention --mem-fraction-static 0.96
                --max-total-tokens 131328
                --chunked-prefill-size 4096 --max-prefill-tokens 4096
                --context-length 131264 --page-size 64
                --max-running-requests 64 --cuda-graph-max-bs 4
                --disable-piecewise-cuda-graph
                --enable-hisparse
                --hisparse-config '{"top_k": 2048, "device_buffer_size": 4096, "host_to_device_ratio": 2}'
                --enable-cache-report
            )
            ;;
        echo)
            USE_ROUTER=1
            LAUNCHER="$RUN_ECHO"
            export NCCL_MAX_NCHANNELS="${NCCL_MAX_NCHANNELS:-8}"
            EXTRA_ARGS=(
                --mem-fraction-static 0.96
                --chunked-prefill-size 4096 --max-prefill-tokens 4096
                --context-length 786432 --page-size 64
                --max-total-tokens 671424
                --max-running-requests 16 --cuda-graph-max-bs 2
                --enable-cache-report
            )
            ;;
        *)
            echo "Unknown method: $METHOD" >&2
            return 2
            ;;
    esac

    mkdir -p "$OUT_DIR"
    rm -f "$OUT_DIR/profile_export.jsonl" "$OUT_DIR/profile_export_aiperf.json"
    CLEANUP_ON_EXIT=1
    cleanup_server
    check_gpus_idle || return 1

    echo "[$(date '+%F %T')] Starting server ($METHOD) for $TRACE_ID ($NUM_TURNS turns)..."
    if [[ "$METHOD" == "echo" ]]; then
        MODEL="$MODEL_PATH" PORT="$SERVER_PORT" \
        PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-garbage_collection_threshold:0.8}" \
        NSA_KV_OFFLOAD="${NSA_KV_OFFLOAD:-1}" \
        NSA_DEV_CACHE_SIZE="${NSA_DEV_CACHE_SIZE:-98304}" \
        SGLANG_NSA_FUSE_LOGITS_RECALL_DECODE="${SGLANG_NSA_FUSE_LOGITS_RECALL_DECODE:-1}" \
        SGLANG_NSA_FUSE_LOGITS_RECALL_EXTEND="${SGLANG_NSA_FUSE_LOGITS_RECALL_EXTEND:-0}" \
            "$LAUNCHER" "${EXTRA_ARGS[@]}" > "$SRV_LOG" 2>&1 &
    elif [[ -n "$HOST_TOKENS_VAL" ]]; then
        MODEL="$MODEL_PATH" PORT="$SERVER_PORT" HOST_TOKENS="$HOST_TOKENS_VAL" \
            "$LAUNCHER" "${EXTRA_ARGS[@]}" > "$SRV_LOG" 2>&1 &
    else
        MODEL="$MODEL_PATH" PORT="$SERVER_PORT" \
            "$LAUNCHER" "${EXTRA_ARGS[@]}" > "$SRV_LOG" 2>&1 &
    fi
    SRV_PID=$!

    if ! wait_http_health "$SRV_PID" "http://127.0.0.1:${SERVER_PORT}/health" "$STARTUP_TIMEOUT"; then
        echo "[$(date '+%F %T')] ERROR: Server failed to start for $METHOD (see $SRV_LOG)" >&2
        tail -n 40 "$SRV_LOG" >&2
        cleanup_server
        return 1
    fi

    local TARGET_URL="http://127.0.0.1:${SERVER_PORT}"
    if [[ "$USE_ROUTER" -eq 1 ]]; then
        "$DSPARSE_ENV_DIR/bin/python" "$DP_PROXY" \
            --host 127.0.0.1 --port "$ROUTER_PORT" \
            --upstream "http://127.0.0.1:${SERVER_PORT}" --dp-size 8 \
            > "$RTR_LOG" 2>&1 &
        RTR_PID=$!
        if ! wait_http_health "$RTR_PID" "http://127.0.0.1:${ROUTER_PORT}/health" 60; then
            echo "[$(date '+%F %T')] ERROR: dp_sticky_proxy failed to start (see $RTR_LOG)" >&2
            cleanup_server
            return 1
        fi
        TARGET_URL="http://127.0.0.1:${ROUTER_PORT}"
    fi

    AIPERF_DATASET_WEKA_SPLIT_FLATTENED_AGENTS=false "$AIPERF_BIN" profile \
        --model "$MODEL_PATH" --tokenizer "$MODEL_PATH" \
        --endpoint-type chat --streaming \
        --url "$TARGET_URL" \
        --custom-dataset-type weka_trace --input-file "$TRACE_JSON" \
        --max-context-length 1048576 \
        --concurrency 1 --request-count "$NUM_TURNS" \
        --ignore-trace-delays --inter-turn-delay-cap-seconds 0.001 \
        --extra-inputs ignore_eos:true --use-server-token-count \
        --failed-request-threshold 1.0 \
        --request-timeout-seconds "$REQUEST_TIMEOUT" \
        --no-gpu-telemetry \
        --output-artifact-dir "$OUT_DIR" --ui-type simple \
        > "$RUN_LOG" 2>&1
    echo "[$(date '+%F %T')] Finished [$METHOD] replay (exit=$?)"
    cleanup_server
    return 0
}

if [[ "$ACTION" == "all" ]]; then
    for M in dsparse tp dpa hisparse echo; do
        run_one_method "$M" || echo "[$(date '+%F %T')] WARNING: $M returned non-zero ($?)" >&2
    done
    do_plot
else
    run_one_method "$ACTION"
fi
