#!/usr/bin/env bash
# Reproduce Figures 13 (Decode scaling), 14 (Prefill scaling), and 15 (Distributed indexer scaling).
# Usage: bash artifact/figure13_figure14_figure15/run.sh [build|decode|prefill|indexer|plot|all]
set -euo pipefail

ACTION="${1:-all}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../config.sh
source "$SCRIPT_DIR/../config.sh"
# shellcheck source=../env/use.sh
source "$SCRIPT_DIR/../env/use.sh" dsparse

EXP_ROOT="${EXP_ROOT:-$RESULTS_ROOT/figure13_figure14_figure15}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
TORCHRUN="$DSPARSE_ENV_DIR/bin/torchrun"
PLOT_PY="$AGENTX_ENV_DIR/bin/python"
[[ -x "$PLOT_PY" ]] || PLOT_PY="$DSPARSE_ENV_DIR/bin/python"

NUMA_PREFIX=()
if command -v numactl >/dev/null 2>&1; then
    NUMA_PREFIX=(numactl --interleave=all)
fi

mkdir -p "$EXP_ROOT/scaling_decode" "$EXP_ROOT/scaling_prefill" "$EXP_ROOT/scaling_indexer" "$EXP_ROOT/figures"
ts() { date "+%Y-%m-%d %H:%M:%S"; }

ensure_naive_host_fetch() {
    local so_path="$SCRIPT_DIR/naive_host_fetch/naive_host_fetch.so"
    if [[ ! -f "$so_path" ]]; then
        echo "[$(ts)] Building naive_host_fetch.so..."
        python "$SCRIPT_DIR/naive_host_fetch/build_naive_host_fetch.py"
    fi
}

run_decode() {
    ensure_naive_host_fetch
    echo "[$(ts)] Figure 13: Decode Scaling (W=1,2,4,8 | B=1,8,32 | L=128K)"
    local port=29510
    for w in 1 2 4 8; do
        for mode in gpu_resident host_fetch dsparse; do
            local out_json="$EXP_ROOT/scaling_decode/${mode}_w${w}.json"
            if [[ "$SKIP_EXISTING" == "1" && -f "$out_json" ]]; then
                echo "[SKIP] $out_json exists"
                continue
            fi
            local no_reuse=0
            [[ "$mode" == "host_fetch" ]] && no_reuse=1
            port=$((port + 1))
            DSPARSE_NO_DECODE_REUSE="$no_reuse" NCCL_MAX_NCHANNELS=8 \
                "${NUMA_PREFIX[@]}" "$TORCHRUN" --standalone --nnodes=1 --nproc_per_node="$w" --master_port="$port" \
                "$SCRIPT_DIR/bench_decode_scaling.py" \
                --mode "$mode" --batch-sizes "1,8,32" --warmup-steps 48 --measure-steps 400 \
                --trace-dir "$TOPK_TRACE_DIR" --out-dir "$EXP_ROOT/scaling_decode"
        done
    done
}

run_prefill() {
    ensure_naive_host_fetch
    echo "[$(ts)] Figure 14: Prefill Scaling (W=1,2,4,8 | Extend=2K,4K,8K | L=128K)"
    local port=29610
    for w in 1 2 4 8; do
        for mode in gpu_resident host_fetch dsparse; do
            local out_json="$EXP_ROOT/scaling_prefill/${mode}_w${w}.json"
            if [[ "$SKIP_EXISTING" == "1" && -f "$out_json" ]]; then
                echo "[SKIP] $out_json exists"
                continue
            fi
            local no_reuse=0
            [[ "$mode" == "host_fetch" ]] && no_reuse=1
            port=$((port + 1))
            DSPARSE_NO_PREFILL_REUSE="$no_reuse" NCCL_MAX_NCHANNELS=8 \
                "${NUMA_PREFIX[@]}" "$TORCHRUN" --standalone --nnodes=1 --nproc_per_node="$w" --master_port="$port" \
                "$SCRIPT_DIR/bench_prefill_scaling.py" \
                --mode "$mode" --extend-lens "2048,4096,8192" --warmup 1 --reps 3 \
                --trace-dir "$TOPK_TRACE_DIR" --out-dir "$EXP_ROOT/scaling_prefill"
        done
    done
}

run_indexer() {
    echo "[$(ts)] Figure 15: Distributed Indexer Scaling (W=1,2,4,8 | N=64 | L=64K..1M)"
    local port=29710
    for w in 1 2 4 8; do
        local out_json="$EXP_ROOT/scaling_indexer/indexer_w${w}.json"
        if [[ "$SKIP_EXISTING" == "1" && -f "$out_json" ]]; then
            echo "[SKIP] $out_json exists"
            continue
        fi
        port=$((port + 1))
        NCCL_MAX_NCHANNELS=8 \
            "$TORCHRUN" --standalone --nnodes=1 --nproc_per_node="$w" --master_port="$port" \
            "$SCRIPT_DIR/bench_indexer_scaling.py" \
            --num-queries 64 --context-lens "65536,131072,262144,524288,1048576" \
            --warmup 10 --iters 50 --out-dir "$EXP_ROOT/scaling_indexer"
    done
}

run_plot() {
    "$PLOT_PY" "$SCRIPT_DIR/plot_scaling.py" --exp-root "$EXP_ROOT"
}

case "$ACTION" in
    build)   ensure_naive_host_fetch ;;
    decode)  run_decode ;;
    prefill) run_prefill ;;
    indexer) run_indexer ;;
    plot)    run_plot ;;
    all)     run_decode && run_prefill && run_indexer && run_plot ;;
    *)
        echo "Usage: $0 [build|decode|prefill|indexer|plot|all]" >&2
        exit 2
        ;;
esac
