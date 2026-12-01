#!/usr/bin/env bash
# Unified single-node AgentX benchmark runner for GLM-5.2-AWQ-INT4 and DeepSeek-V3.2-AWQ.
# Usage:
#   bash artifact/table2_figure9_table4/run_agentx.sh <glm52|dsv32> <method>
#   methods: dsparse | tp | tp_hicache | dpa | dpa_hicache | hisparse | echo
#
# Optional env overrides:
#   CONCURRENCIES="1 4 8 16 32"
#   DURATION=3600
#   SKIP_EXISTING=1
#   RESTART_BETWEEN_CONCURRENCIES=0
#   SERVER_PORT=30000  ROUTER_PORT=30001
set -uo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <glm52|dsv32> <dsparse|tp|tp_hicache|dpa|dpa_hicache|hisparse|echo>" >&2
    exit 2
fi

MODEL_TAG="$1"
METHOD="$2"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../config.sh
source "$SCRIPT_DIR/../config.sh"
# shellcheck source=../common/launch/server_utils.sh
source "$SCRIPT_DIR/../common/launch/server_utils.sh"

RUN_SGLANG="$DSPARSE_ROOT/artifact/common/launch/run_sglang.sh"
RUN_DSPARSE="$DSPARSE_ROOT/artifact/common/launch/run_dsparse.sh"
RUN_ECHO="$DSPARSE_ROOT/artifact/common/launch/run_echo.sh"
DP_PROXY="$DSPARSE_ROOT/artifact/common/launch/dp_sticky_proxy.py"
AGENTX_BIN="$AGENTX_ENV_DIR/bin/agentx"
AGENTX_PY="$AGENTX_ENV_DIR/bin/python"

DATASET_DIR="${WEKA_128K_DIR:-$DATA_ROOT/cc-traces-weka-062126-128k}"
MAX_CONTEXT_LENGTH="${MAX_CONTEXT_LENGTH:-131072}"
CONCURRENCIES="${CONCURRENCIES:-1 4 8 16 32}"
DURATION="${DURATION:-3600}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-2400}"
FLUSH_TIMEOUT="${FLUSH_TIMEOUT:-120}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
RESTART_BETWEEN_CONCURRENCIES="${RESTART_BETWEEN_CONCURRENCIES:-0}"
SERVER_PORT="${SERVER_PORT:-30000}"
ROUTER_PORT="${ROUTER_PORT:-30001}"

case "$MODEL_TAG" in
    glm52)
        MODEL_PATH="${MODEL_PATH:-$GLM52_MODEL}"
        OUT_BASE="${GLM52_RESULTS:-$RESULTS_ROOT/table2_figure9_table4/glm52}"
        CTX_STD=425984
        DPA_MEM_FRAC=0.96
        DSPARSE_HOST_TOKENS="${HOST_TOKENS:-5371392}"
        ECHO_MAX_TOKENS="${ECHO_MAX_TOTAL_TOKENS:-671424}"
        ECHO_DEV_CACHE="${NSA_DEV_CACHE_SIZE:-98304}"
        ;;
    dsv32)
        MODEL_PATH="${MODEL_PATH:-$DSV32_MODEL}"
        OUT_BASE="${DSV32_RESULTS:-$RESULTS_ROOT/table2_figure9_table4/dsv32}"
        CTX_STD=163840
        DPA_MEM_FRAC=0.92
        DSPARSE_HOST_TOKENS="${HOST_TOKENS:-6868992}"
        ECHO_MAX_TOKENS="${ECHO_MAX_TOTAL_TOKENS:-858624}"
        ECHO_DEV_CACHE="${NSA_DEV_CACHE_SIZE:-327680}"
        ;;
    *)
        echo "Unknown MODEL_TAG: $MODEL_TAG (expected: glm52 | dsv32)" >&2
        exit 2
        ;;
esac

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export NO_PROXY="127.0.0.1,localhost,::1,0.0.0.0"
export no_proxy="$NO_PROXY"
export SGLANG_TIMEOUT_KEEP_ALIVE="${SGLANG_TIMEOUT_KEEP_ALIVE:-600}"

# Auto-prepare <=128K Weka trace directory if missing
if [[ ! -d "$DATASET_DIR" ]] || [[ "$(find "$DATASET_DIR" -maxdepth 1 -name '*.json' | wc -l)" -lt 1 ]]; then
    echo "[$(date '+%F %T')] Preparing Weka <=128K traces -> $DATASET_DIR ..."
    "$AGENTX_PY" "$SCRIPT_DIR/prepare_weka_128k.py" \
        --src "$WEKA_TRACES_JSONL" --out "$DATASET_DIR" --max-context-length "$MAX_CONTEXT_LENGTH" || exit 1
fi
NUM_TRACES=$(find "$DATASET_DIR" -maxdepth 1 -name '*.json' | wc -l)

COMMON_STD=(--context-length "$CTX_STD" --page-size 64 --cuda-graph-max-bs 64 --max-running-requests 128 --enable-cache-report)
TP_PREFILL=(--mem-fraction-static 0.85 --chunked-prefill-size 8192 --max-prefill-tokens 8192)
DPA_BASE=(--dp-size 8 --enable-dp-attention --mem-fraction-static "$DPA_MEM_FRAC")
DPA_PREFILL=(--chunked-prefill-size 4096 --max-prefill-tokens 4096)
HICACHE_ARGS=(--enable-hierarchical-cache --hicache-size "${HICACHE_SIZE:-32}" --hicache-write-policy write_through --hicache-io-backend kernel --hicache-mem-layout layer_first)

USE_ROUTER=0
HOST_TOKENS_VAL=""
LAUNCHER="$RUN_SGLANG"
declare -a EXTRA_ARGS=()

case "$METHOD" in
    dsparse)
        LAUNCHER="$RUN_DSPARSE"
        HOST_TOKENS_VAL="$DSPARSE_HOST_TOKENS"
        export NCCL_MAX_NCHANNELS="${NCCL_MAX_NCHANNELS:-8}"
        EXTRA_ARGS=("${TP_PREFILL[@]}" "${COMMON_STD[@]}")
        ;;
    tp)
        EXTRA_ARGS=("${TP_PREFILL[@]}" "${COMMON_STD[@]}" --disable-piecewise-cuda-graph)
        ;;
    tp_hicache)
        EXTRA_ARGS=("${TP_PREFILL[@]}" "${COMMON_STD[@]}" "${HICACHE_ARGS[@]}")
        ;;
    dpa)
        USE_ROUTER=1
        EXTRA_ARGS=("${DPA_BASE[@]}" "${DPA_PREFILL[@]}" "${COMMON_STD[@]}")
        ;;
    dpa_hicache)
        USE_ROUTER=1
        EXTRA_ARGS=("${DPA_BASE[@]}" "${DPA_PREFILL[@]}" "${COMMON_STD[@]}" "${HICACHE_ARGS[@]}")
        ;;
    hisparse)
        USE_ROUTER=1
        export NCCL_MAX_NCHANNELS="${NCCL_MAX_NCHANNELS:-8}"
        if [[ "$MODEL_TAG" == "glm52" ]]; then
            EXTRA_ARGS=(
                "${DPA_BASE[@]}" "${DPA_PREFILL[@]}"
                --max-total-tokens 131328
                --context-length 139264 --page-size 64
                --max-running-requests 64 --cuda-graph-max-bs 8
                --disable-piecewise-cuda-graph
                --enable-hisparse
                --hisparse-config '{"top_k": 2048, "device_buffer_size": 4096, "host_to_device_ratio": 2}'
                --enable-cache-report
            )
        else
            EXTRA_ARGS=(
                "${DPA_BASE[@]}" "${DPA_PREFILL[@]}" "${COMMON_STD[@]}"
                --max-total-tokens "${HISPARSE_MAX_TOTAL_TOKENS:-286208}"
                --disable-piecewise-cuda-graph
                --enable-hisparse
                --hisparse-config "{\"top_k\": 2048, \"device_buffer_size\": 4096, \"host_to_device_ratio\": ${HISPARSE_H2D_RATIO:-3}}"
            )
        fi
        ;;
    echo)
        USE_ROUTER=1
        LAUNCHER="$RUN_ECHO"
        EXTRA_ARGS=(
            --mem-fraction-static "$DPA_MEM_FRAC" "${DPA_PREFILL[@]}" "${COMMON_STD[@]}"
            --max-total-tokens "$ECHO_MAX_TOKENS"
        )
        ;;
    *)
        echo "Unknown method: $METHOD" >&2
        exit 2
        ;;
esac

METHOD_DIR="$OUT_BASE/$METHOD"
SHARED_SRV_LOG="$METHOD_DIR/sglang_server.log"
SHARED_RTR_LOG="$METHOD_DIR/sglang_router.log"
TARGET_URL="http://127.0.0.1:${SERVER_PORT}"

trap '[[ "$CLEANUP_ON_EXIT" -eq 1 ]] && cleanup_server' EXIT

start_server() {
    mkdir -p "$METHOD_DIR"
    CLEANUP_ON_EXIT=1
    cleanup_server
    check_gpus_idle || exit 1

    echo "===== [$(date '+%F %T')] Starting server ($MODEL_TAG / $METHOD) =====" >> "$SHARED_SRV_LOG"
    if [[ "$METHOD" == "echo" ]]; then
        MODEL="$MODEL_PATH" PORT="$SERVER_PORT" \
        NSA_KV_OFFLOAD="${NSA_KV_OFFLOAD:-1}" \
        NSA_DEV_CACHE_SIZE="$ECHO_DEV_CACHE" \
        SGLANG_NSA_FUSE_LOGITS_RECALL_DECODE="${SGLANG_NSA_FUSE_LOGITS_RECALL_DECODE:-0}" \
        SGLANG_NSA_FUSE_LOGITS_RECALL_EXTEND="${SGLANG_NSA_FUSE_LOGITS_RECALL_EXTEND:-0}" \
            "$LAUNCHER" "${EXTRA_ARGS[@]}" >> "$SHARED_SRV_LOG" 2>&1 &
    elif [[ -n "$HOST_TOKENS_VAL" ]]; then
        MODEL="$MODEL_PATH" PORT="$SERVER_PORT" HOST_TOKENS="$HOST_TOKENS_VAL" \
            "$LAUNCHER" "${EXTRA_ARGS[@]}" >> "$SHARED_SRV_LOG" 2>&1 &
    else
        MODEL="$MODEL_PATH" PORT="$SERVER_PORT" \
            "$LAUNCHER" "${EXTRA_ARGS[@]}" >> "$SHARED_SRV_LOG" 2>&1 &
    fi
    SRV_PID=$!

    if ! wait_http_health "$SRV_PID" "http://127.0.0.1:${SERVER_PORT}/health" "$STARTUP_TIMEOUT"; then
        echo "[$(date '+%F %T')] ERROR: Server failed to start for $MODEL_TAG/$METHOD (see $SHARED_SRV_LOG)" >&2
        tail -n 40 "$SHARED_SRV_LOG" >&2
        cleanup_server
        exit 1
    fi
    echo "[$(date '+%F %T')] Server ready on :$SERVER_PORT (PID=$SRV_PID)"

    TARGET_URL="http://127.0.0.1:${SERVER_PORT}"
    RTR_PID=""
    if [[ "$USE_ROUTER" -eq 1 ]]; then
        echo "===== [$(date '+%F %T')] Starting dp_sticky_proxy ($METHOD) =====" >> "$SHARED_RTR_LOG"
        "$DSPARSE_ENV_DIR/bin/python" "$DP_PROXY" \
            --host 127.0.0.1 --port "$ROUTER_PORT" \
            --upstream "http://127.0.0.1:${SERVER_PORT}" --dp-size 8 \
            >> "$SHARED_RTR_LOG" 2>&1 &
        RTR_PID=$!
        if ! wait_http_health "$RTR_PID" "http://127.0.0.1:${ROUTER_PORT}/health" 60; then
            echo "[$(date '+%F %T')] ERROR: dp_sticky_proxy failed to start (see $SHARED_RTR_LOG)" >&2
            tail -n 30 "$SHARED_RTR_LOG" >&2
            cleanup_server
            exit 1
        fi
        TARGET_URL="http://127.0.0.1:${ROUTER_PORT}"
        echo "[$(date '+%F %T')] dp_sticky_proxy ready on :$ROUTER_PORT (PID=$RTR_PID)"
    fi
    SERVER_RUNNING=1
}

ensure_server_ready() {
    if [[ "$SERVER_RUNNING" -eq 0 || "$RESTART_BETWEEN_CONCURRENCIES" -eq 1 ]]; then
        start_server
        return
    fi
    if flush_server_cache "$SERVER_PORT" "$FLUSH_TIMEOUT"; then
        echo "[$(date '+%F %T')] Reusing healthy server on :$SERVER_PORT (KV cache flushed)"
    else
        echo "[$(date '+%F %T')] WARNING: /flush_cache failed; restarting server..." >&2
        start_server
    fi
}

echo "======================================================================"
echo "[$(date '+%F %T')] Node=$(hostname) Model=$MODEL_TAG Method=$METHOD"
echo "  Dataset: $DATASET_DIR ($NUM_TRACES traces, max_ctx=$MAX_CONTEXT_LENGTH)"
echo "  Concurrencies: $CONCURRENCIES | Duration: ${DURATION}s"
echo "  Results: $METHOD_DIR"
echo "======================================================================"

for C in $CONCURRENCIES; do
    OUT_DIR="$METHOD_DIR/c${C}"
    RUN_LOG="$OUT_DIR/agentx_profile.log"
    if [[ "$SKIP_EXISTING" -eq 1 && -f "$OUT_DIR/profile_export_aiperf.json" ]]; then
        echo "[$(date '+%F %T')] [$MODEL_TAG/$METHOD] Skipping C=$C (already exists)"
        continue
    fi
    mkdir -p "$OUT_DIR"

    ensure_server_ready
    ln -sf "../sglang_server.log" "$OUT_DIR/sglang_server.log"
    [[ "$USE_ROUTER" -eq 1 ]] && ln -sf "../sglang_router.log" "$OUT_DIR/sglang_router.log"

    echo "[$(date '+%F %T')] Running agentx profile ($MODEL_TAG/$METHOD, C=$C, duration=${DURATION}s) -> $TARGET_URL"
    "$AGENTX_BIN" profile \
        --scenario agentx --unsafe-override \
        --model "$MODEL_PATH" --tokenizer "$MODEL_PATH" --url "$TARGET_URL" \
        --custom-dataset-type weka_trace --input-file "$DATASET_DIR" \
        --max-context-length "$MAX_CONTEXT_LENGTH" --num-dataset-entries "$NUM_TRACES" \
        --concurrency "$C" --benchmark-duration "$DURATION" \
        --server-metrics "http://127.0.0.1:${SERVER_PORT}/metrics" \
        --output-artifact-dir "$OUT_DIR" --ui-type simple \
        > "$RUN_LOG" 2>&1
    echo "[$(date '+%F %T')] Finished [$MODEL_TAG/$METHOD] C=$C (exit=$?)"
done

echo "[$(date '+%F %T')] DONE: $MODEL_TAG / $METHOD"
