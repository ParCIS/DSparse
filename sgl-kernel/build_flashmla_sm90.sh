#!/usr/bin/env bash
set -euo pipefail

kernel_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd "${kernel_dir}/.." && pwd)
flashmla_dir=${SGL_KERNEL_FLASHMLA_SOURCE_DIR:-"${repo_dir}/3rdparty/FlashMLA"}

# Keep the native build's compiler output and ccache outside transient /tmp.
cache_root=${SGL_KERNEL_CACHE_ROOT:-"${repo_dir}/work_dirs/.cache/sglang-build"}
repo_name=$(basename "${repo_dir}")
repo_key=$(printf '%s' "${repo_name}" | tr -c '[:alnum:]_.-' '_')
python_bin=${SGL_KERNEL_PYTHON:-/usr/bin/python}
ccache_dir=${SGL_KERNEL_CCACHE_DIR:-"${cache_root}/ccache"}
build_dir=${SGL_KERNEL_FLASHMLA_BUILD_DIR:-"${cache_root}/build/${repo_key}/flashmla-sm90"}

cpu_count=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)
default_jobs=$((cpu_count / 2))
if ((default_jobs < 1)); then
    default_jobs=1
elif ((default_jobs > 24)); then
    default_jobs=24
fi
build_jobs=${SGL_KERNEL_BUILD_JOBS:-${default_jobs}}
nvcc_threads=${SGL_KERNEL_NVCC_THREADS:-2}
verify_incremental=0

if [[ ${1:-} == "--verify-incremental" ]]; then
    verify_incremental=1
elif [[ $# -ne 0 ]]; then
    echo "usage: $0 [--verify-incremental]" >&2
    exit 2
fi

if [[ ! -x ${python_bin} ]]; then
    echo "Python environment not found: ${python_bin}" >&2
    exit 1
fi
if [[ ! ${build_jobs} =~ ^[1-9][0-9]*$ ]]; then
    echo "SGL_KERNEL_BUILD_JOBS must be a positive integer" >&2
    exit 2
fi
if [[ ! ${nvcc_threads} =~ ^[1-9][0-9]*$ ]]; then
    echo "SGL_KERNEL_NVCC_THREADS must be a positive integer" >&2
    exit 2
fi

mkdir -p \
    "${ccache_dir}" "${build_dir}" "${cache_root}/logs"

export CCACHE_DIR=${ccache_dir}
export CCACHE_BASEDIR=${repo_dir}
export CCACHE_COMPILERCHECK=content
export CCACHE_MAXSIZE=${SGL_KERNEL_CCACHE_MAXSIZE:-10G}
export CCACHE_NOHASHDIR=true
ccache --set-config="max_size=${CCACHE_MAXSIZE}" >/dev/null

torch_prefix=$("${python_bin}" -c 'import torch; print(torch.utils.cmake_prefix_path)')

# Fail with an actionable hint before CMake does, when the FlashMLA
# worktree was cloned without its submodules.
if [[ ! -f ${flashmla_dir}/csrc/cutlass/CMakeLists.txt ]]; then
    echo "FlashMLA CUTLASS submodule is not initialized at ${flashmla_dir}/csrc/cutlass." >&2
    echo "Run: git -C '${repo_dir}' submodule update --init --recursive" >&2
    exit 1
fi

echo "sgl-kernel FlashMLA SM90 build: cpus=${cpu_count}, jobs=${build_jobs}, nvcc_threads=${nvcc_threads}"
echo "Shared cache root: ${cache_root}"
echo "Shared ccache directory: ${ccache_dir}"
echo "Persistent build directory: ${build_dir}"
cmake -S "${kernel_dir}" -B "${build_dir}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="${torch_prefix}" \
    -DPython_EXECUTABLE="${python_bin}" \
    -DFETCHCONTENT_BASE_DIR="${build_dir}/_deps" \
    -DSGL_KERNEL_COMPILE_THREADS="${nvcc_threads}" \
    -DSGL_KERNEL_FLASHMLA_ONLY=ON \
    -DSGL_KERNEL_FLASHMLA_ENABLE_SM100=OFF \
    -DSGL_KERNEL_FLASHMLA_SOURCE_DIR="${flashmla_dir}"

build_target() {
    cmake --build "${build_dir}" --target flashmla_ops --parallel "${build_jobs}"
}

build_target
shopt -s nullglob
built_ops=("${build_dir}"/flashmla_ops*.so)
if [[ ${#built_ops[@]} -ne 1 ]]; then
    echo "Expected one flashmla_ops extension in ${build_dir}" >&2
    exit 1
fi

package_dir=${SGL_KERNEL_PACKAGE_DIR:-$("${python_bin}" -c 'from pathlib import Path; import sgl_kernel; print(Path(sgl_kernel.__file__).resolve().parent)')}
installed_ops=${SGL_KERNEL_FLASHMLA_INSTALL_PATH:-"${package_dir}/flashmla_ops.abi3.so"}
if ! cmake -E copy_if_different \
    "${built_ops[0]}" "${installed_ops}"; then
    echo "Installing into ${package_dir} failed (often a root-owned dist-packages dir)." >&2
    echo "Retry with write access, e.g. sudo env SGL_KERNEL_PACKAGE_DIR='${package_dir}' $0, or set SGL_KERNEL_PACKAGE_DIR/SGL_KERNEL_FLASHMLA_INSTALL_PATH to a writable location." >&2
    exit 1
fi
for stale_ops in "${package_dir}"/flashmla_ops*.so; do
    if [[ ${stale_ops} != "${installed_ops}" ]]; then
        cmake -E rm -f "${stale_ops}"
    fi
done
cmake -E copy_if_different \
    "${kernel_dir}/python/sgl_kernel/dsa_decode.py" \
    "${package_dir}/dsa_decode.py"
cmake -E copy_if_different \
    "${kernel_dir}/python/sgl_kernel/flash_mla.py" \
    "${package_dir}/flash_mla.py"

# Remove any legacy flat-copied FlashMLA Python modules from site-packages so
# DSparse always imports the live dsa_cache/ and distributed/ packages directly
# from the FlashMLA checkout via PYTHONPATH (no drift, no rebuild for Py edits).
for legacy_flat_py in \
    _validation.py \
    a2a_layout.py \
    dli_plan.py \
    dsa_cache_host.py \
    dsa_cache_prefill_wrapper.py \
    dsa_decode_graph.py \
    errors.py \
    layout.py \
    mla_prefill.py \
    plans.py \
    prefill_plan.py \
    state.py \
    workspace.py; do
    cmake -E rm -f "${package_dir}/${legacy_flat_py}"
done

PYTHONPATH="${flashmla_dir}${PYTHONPATH:+:${PYTHONPATH}}" \
SGL_KERNEL_EXPECTED_PATH="${installed_ops}" \
SGL_KERNEL_FLASHMLA_SOURCE_DIR="${flashmla_dir}" \
"${python_bin}" - <<'PY'
import os
from pathlib import Path

import torch
from sgl_kernel import dsa_decode, flashmla_ops

path = Path(flashmla_ops.__file__).resolve()
expected_path = Path(os.environ["SGL_KERNEL_EXPECTED_PATH"]).resolve()
assert path == expected_path, (path, expected_path)
required_ops = (
    "_dsa_dist_prepare_sglang_decode_step",
    "_dsa_cache_decode_fill",
    "_dsa_cache_decode_preallocated",
    "_dsa_cache_finish_decode_step",
    "dsa_cache_prefill",
    "dsa_cache_stage_fresh_to_host_batch",
    "dsa_cache_publish_host_ready_batch",
    "dsa_dist_pack_local_topk_candidates",
    "dsa_dist_select_global_topk",
    "dsa_dist_select_partition_topk",
)
missing = [name for name in required_ops if not hasattr(torch.ops.sgl_kernel, name)]
assert not missing, missing
retired_ops = (
    "dsa_cache_stage_prefill_from_pool_batch",
    "dsa_cache_stage_prefill_from_pool_batch_windowed",
    "dsa_dist_compact_indexer_cache",
    "dsa_dist_compact_indexer_cache_windowed",
)
present_retired = [name for name in retired_ops if hasattr(torch.ops.sgl_kernel, name)]
assert not present_retired, present_retired

# Verify the live FlashMLA Python packages import directly from the checkout
# without pulling in the standalone flash_mla extension.
import sys
from distributed import prefill_plan
from distributed.dli import plan as dli_plan
from distributed.mla import prefill as mla_prefill
from dsa_cache import errors, host, layout, plans, prefill, state, workspace

flashmla_root = Path(os.environ["SGL_KERNEL_FLASHMLA_SOURCE_DIR"]).resolve()
for mod in (prefill_plan, dli_plan, mla_prefill, errors, host, layout, plans, prefill, state, workspace):
    mod_path = Path(mod.__file__).resolve()
    assert mod_path.is_relative_to(flashmla_root), (mod.__name__, mod_path, flashmla_root)
assert not any(
    name == "flash_mla" or name.startswith("flash_mla.") for name in sys.modules
)
assert prefill_plan.build_distributed_prefill_plan is not None
assert hasattr(prefill, "dsa_cache_prefill")
assert dli_plan.DLI_TOPK == layout.TOPK == 2048
print(path)
PY

if (( verify_incremental )); then
    verify_log=$(mktemp "${cache_root}/logs/flashmla-sm90-noop-XXXXXX.log")
    build_target 2>&1 | tee "${verify_log}"
    if ! grep -q "ninja: no work to do" "${verify_log}"; then
        echo "Incremental verification failed: the second build was not a Ninja no-op" >&2
        exit 1
    fi
    rm -f "${verify_log}"
fi
