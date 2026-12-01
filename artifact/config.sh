# Unified path configuration for the DSparse VLDB Artifact suite.
# Usage: source artifact/config.sh
#
# Override any variable below via environment variables or edit this file directly.

_ARTIFACT_CFG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DSPARSE_ROOT="${DSPARSE_ROOT:-$(cd "$_ARTIFACT_CFG_DIR/.." && pwd)}"
export WORKSPACE_ROOT="${WORKSPACE_ROOT:-$(dirname "$DSPARSE_ROOT")}"

# Sibling baseline worktrees (checked out from origin/baseline/sglang and origin/baseline/echo)
export SGLANG_REPO_DIR="${SGLANG_REPO_DIR:-$WORKSPACE_ROOT/sglang}"
export ECHO_REPO_DIR="${ECHO_REPO_DIR:-$WORKSPACE_ROOT/ECHO}"

# Isolated Python / Conda environments
export ENVS_ROOT="${ENVS_ROOT:-$WORKSPACE_ROOT/envs}"
export DSPARSE_ENV_DIR="${DSPARSE_ENV_DIR:-$ENVS_ROOT/dsparse}"
export ECHO_ENV_DIR="${ECHO_ENV_DIR:-$ENVS_ROOT/echo}"
export AGENTX_ENV_DIR="${AGENTX_ENV_DIR:-$ENVS_ROOT/agentx}"

# Optional: path to an external FlashMLA checkout for ECHO if flash_mla is not installed in ECHO_ENV_DIR
export ECHO_FLASHMLA_DIR="${ECHO_FLASHMLA_DIR:-}"

# Model weights & datasets
export MODEL_ROOT="${MODEL_ROOT:-$WORKSPACE_ROOT/models}"
export GLM52_MODEL="${GLM52_MODEL:-$MODEL_ROOT/GLM-5.2-AWQ-INT4}"
export DSV32_MODEL="${DSV32_MODEL:-$MODEL_ROOT/DeepSeek-V3.2-AWQ}"

export DATA_ROOT="${DATA_ROOT:-$WORKSPACE_ROOT/data}"
export WEKA_TRACES_JSONL="${WEKA_TRACES_JSONL:-$DATA_ROOT/cc-traces-weka-062126/traces.jsonl}"
export LONGBENCH_V2_JSON="${LONGBENCH_V2_JSON:-$DATA_ROOT/LongBench-v2/data.json}"

# Output directory for all reproduced results, traces, logs, and figures
export RESULTS_ROOT="${RESULTS_ROOT:-$WORKSPACE_ROOT/dsparse_results}"
export TOPK_TRACE_DIR="${TOPK_TRACE_DIR:-$RESULTS_ROOT/figure4_table3_figure6/topk_traces}"

unset _ARTIFACT_CFG_DIR
