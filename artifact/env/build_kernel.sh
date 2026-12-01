#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=use.sh
source "$SCRIPT_DIR/use.sh" dsparse

_driver_dir="/tmp/dsparse-dsparse-${UID}/driver-link"
_driver_lib=$(ldconfig -p 2>/dev/null | awk '$1 == "libcuda.so.1" {print $NF; exit}')
if [[ -n "$_driver_lib" && -f "$_driver_lib" ]]; then
    mkdir -p "$_driver_dir"
    ln -sfn "$_driver_lib" "$_driver_dir/libcuda.so"
    export LIBRARY_PATH="$_driver_dir"
fi

SGL_KERNEL_PYTHON="$(command -v python)" \
SGL_KERNEL_FLASHMLA_SOURCE_DIR="$DSPARSE_ROOT/3rdparty/FlashMLA" \
SGL_KERNEL_CACHE_ROOT="${SGL_KERNEL_CACHE_ROOT:-/tmp/dsparse-build-cache-${UID}}" \
SGL_KERNEL_BUILD_JOBS="${SGLANG_KERNEL_BUILD_JOBS:-8}" \
SGL_KERNEL_NVCC_THREADS="${SGLANG_KERNEL_NVCC_THREADS:-2}" \
    "$DSPARSE_ROOT/sgl-kernel/build_flashmla_sm90.sh" "$@"

bash -c "source '$SCRIPT_DIR/use.sh' dsparse && python -c 'import torch, sglang; from sgl_kernel import flashmla_ops; assert hasattr(torch.ops.sgl_kernel, \"dsa_cache_prefill\")'"
if [[ -d "$SGLANG_REPO_DIR/python" ]]; then
    bash -c "source '$SCRIPT_DIR/use.sh' sglang && python -c 'import sglang, sgl_kernel'"
    echo "Kernel build & dual-env (dsparse + sglang) verification PASSED."
else
    echo "Kernel build & dsparse verification PASSED (skipping sglang check: $SGLANG_REPO_DIR not found)."
fi
