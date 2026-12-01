#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../config.sh
source "$SCRIPT_DIR/../config.sh"

OUT_DIR="${OUT_DIR:-$RESULTS_ROOT/table1}"
mkdir -p "$OUT_DIR"

PYTHON="${PYTHON:-$AGENTX_ENV_DIR/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
    PYTHON="$(command -v python3)"
fi

"$PYTHON" "$SCRIPT_DIR/stats_weka.py" \
    --input "$WEKA_TRACES_JSONL" \
    --out "$OUT_DIR/table1_weka_stats.md" \
    "$@"
