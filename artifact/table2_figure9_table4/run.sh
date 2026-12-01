#!/usr/bin/env bash
# Unified entry point for Table 2, Figure 9, and Table 4.
# Usage:
#   bash artifact/table2_figure9_table4/run.sh prepare
#   bash artifact/table2_figure9_table4/run.sh run <glm52|dsv32> <method|all>
#   bash artifact/table2_figure9_table4/run.sh status [glm52|dsv32]
#   bash artifact/table2_figure9_table4/run.sh plot
set -euo pipefail

ACTION="${1:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../config.sh
source "$SCRIPT_DIR/../config.sh"

EXP_OUT="${EXP_OUT:-$RESULTS_ROOT/table2_figure9_table4}"
GLM52_RESULTS="${GLM52_RESULTS:-$EXP_OUT/glm52}"
DSV32_RESULTS="${DSV32_RESULTS:-$EXP_OUT/dsv32}"
FIG_DIR="${FIG_DIR:-$EXP_OUT/figures}"
WEKA_128K_DIR="${WEKA_128K_DIR:-$DATA_ROOT/cc-traces-weka-062126-128k}"

AGENTX_PY="$AGENTX_ENV_DIR/bin/python"
[[ -x "$AGENTX_PY" ]] || AGENTX_PY="$(command -v python3)"

do_prepare() {
    "$AGENTX_PY" "$SCRIPT_DIR/prepare_weka_128k.py" \
        --src "$WEKA_TRACES_JSONL" \
        --out "$WEKA_128K_DIR"
}

do_run() {
    local model_tag="${1:-}"
    local method="${2:-}"
    if [[ -z "$model_tag" || -z "$method" ]]; then
        echo "Usage: $0 run <glm52|dsv32> <dsparse|tp|tp_hicache|dpa|dpa_hicache|hisparse|echo|all>" >&2
        exit 2
    fi
    if [[ "$method" == "all" ]]; then
        for m in dsparse tp tp_hicache dpa dpa_hicache hisparse echo; do
            bash "$SCRIPT_DIR/run_agentx.sh" "$model_tag" "$m"
        done
    else
        bash "$SCRIPT_DIR/run_agentx.sh" "$model_tag" "$method"
    fi
}

do_status() {
    local model_tag="${1:-glm52}"
    local rdir
    if [[ "$model_tag" == "glm52" ]]; then
        rdir="$GLM52_RESULTS"
    elif [[ "$model_tag" == "dsv32" ]]; then
        rdir="$DSV32_RESULTS"
    else
        echo "Unknown model tag: $model_tag (expected: glm52 | dsv32)" >&2
        exit 2
    fi
    printf "%-14s | %-6s | %-6s | %-6s | %-6s | %-6s\n" "Method($model_tag)" "C=1" "C=4" "C=8" "C=16" "C=32"
    printf "%-14s-+-%-6s-+-%-6s-+-%-6s-+-%-6s-+-%-6s\n" "--------------" "------" "------" "------" "------" "------"
    for m in dsparse tp tp_hicache dpa dpa_hicache hisparse echo; do
        printf "%-14s" "$m"
        for c in 1 4 8 16 32; do
            if [[ -f "$rdir/$m/c${c}/profile_export_aiperf.json" ]]; then
                printf " | %-6s" "DONE"
            elif [[ -d "$rdir/$m/c${c}" ]]; then
                printf " | %-6s" "RUN..."
            else
                printf " | %-6s" "-"
            fi
        done
        printf "\n"
    done
}

do_plot() {
    mkdir -p "$FIG_DIR"
    "$AGENTX_PY" "$SCRIPT_DIR/export_tables.py" \
        --glm52-dir "$GLM52_RESULTS" \
        --dsv32-dir "$DSV32_RESULTS" \
        --out-dir "$FIG_DIR"

    if [[ -d "$GLM52_RESULTS" && -d "$DSV32_RESULTS" ]]; then
        "$AGENTX_PY" "$SCRIPT_DIR/plot_pareto_paper.py" \
            --model combined \
            --glm52-dir "$GLM52_RESULTS" \
            --dsv32-dir "$DSV32_RESULTS" \
            --out-pdf "$FIG_DIR/agentx_pareto.pdf" \
            --out-png "$FIG_DIR/agentx_pareto.png"
    elif [[ -d "$GLM52_RESULTS" ]]; then
        "$AGENTX_PY" "$SCRIPT_DIR/plot_pareto_paper.py" \
            --model glm52 --results-dir "$GLM52_RESULTS" \
            --out-pdf "$FIG_DIR/agentx_pareto_glm52.pdf" \
            --out-png "$FIG_DIR/agentx_pareto_glm52.png"
    elif [[ -d "$DSV32_RESULTS" ]]; then
        "$AGENTX_PY" "$SCRIPT_DIR/plot_pareto_paper.py" \
            --model dsv32 --results-dir "$DSV32_RESULTS" \
            --out-pdf "$FIG_DIR/agentx_pareto_dsv32.pdf" \
            --out-png "$FIG_DIR/agentx_pareto_dsv32.png"
    else
        echo "No results found under $GLM52_RESULTS or $DSV32_RESULTS" >&2
        exit 1
    fi
}

case "$ACTION" in
    prepare) do_prepare ;;
    run)     shift; do_run "$@" ;;
    status)  shift; do_status "${1:-glm52}" ;;
    plot)    do_plot ;;
    *)
        echo "Usage: $0 <prepare | run <glm52|dsv32> <method|all> | status [glm52|dsv32] | plot>" >&2
        exit 2
        ;;
esac
