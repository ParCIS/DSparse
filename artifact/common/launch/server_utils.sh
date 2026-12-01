# Shared server lifecycle helpers for artifact benchmark scripts.

SGLANG_PAT='[d]p_sticky_proxy\.py|[s]glang_router\.launch_router|[s]glang\.launch_server|[s]glang::scheduler|[s]glang::detokenizer|[s]glang::data_parallel_controller'
SRV_PID="${SRV_PID:-}"
RTR_PID="${RTR_PID:-}"
SERVER_RUNNING="${SERVER_RUNNING:-0}"
CLEANUP_ON_EXIT="${CLEANUP_ON_EXIT:-0}"

gpus_busy() {
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
        | awk -F',' '$2+0 > 500 { printf "GPU%s=%dMiB ", $1, $2 }'
}

check_gpus_idle() {
    local busy
    busy=$(gpus_busy)
    if [[ -n "$busy" ]]; then
        echo "ERROR: GPUs are occupied by other processes: $busy" >&2
        return 1
    fi
}

cleanup_server() {
    [[ -n "${RTR_PID:-}" ]] && kill "$RTR_PID" 2>/dev/null || true
    [[ -n "${SRV_PID:-}" ]] && kill "$SRV_PID" 2>/dev/null || true
    pkill -f "$SGLANG_PAT" 2>/dev/null || true
    for _ in $(seq 1 10); do
        pgrep -f "$SGLANG_PAT" >/dev/null 2>&1 || break
        sleep 1
    done
    pkill -9 -f "$SGLANG_PAT" 2>/dev/null || true
    for _ in $(seq 1 120); do
        [[ -z "$(gpus_busy)" ]] && break
        sleep 1
    done
    rm -f /dev/shm/sglang-dsa-kv-* /dev/shm/sglang_loads_* 2>/dev/null || true
    SRV_PID="" RTR_PID="" SERVER_RUNNING=0
}

wait_http_health() {
    local pid="$1" url="$2" timeout_s="$3" deadline=$((SECONDS + $3))
    while (( SECONDS < deadline )); do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "Process PID $pid exited early!" >&2
            return 1
        fi
        curl -sf --max-time 2 "$url" >/dev/null 2>&1 && return 0
        sleep 5
    done
    echo "Timed out waiting for $url (${timeout_s}s)" >&2
    return 2
}

flush_server_cache() {
    local port="$1" timeout_s="${2:-120}" deadline=$((SECONDS + ${2:-120}))
    while (( SECONDS < deadline )); do
        kill -0 "$SRV_PID" 2>/dev/null || return 1
        [[ -z "${RTR_PID:-}" ]] || kill -0 "$RTR_PID" 2>/dev/null || return 1
        curl -sf -X POST --max-time 15 "http://127.0.0.1:${port}/flush_cache?timeout=10" >/dev/null 2>&1 && return 0
        sleep 2
    done
    echo "Timed out flushing cache after ${timeout_s}s" >&2
    return 2
}
