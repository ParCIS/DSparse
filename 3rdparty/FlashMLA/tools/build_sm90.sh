#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=${FLASH_MLA_PYTHON:-$(command -v python || echo /usr/bin/python)}
parent_dir=$(cd "${repo_dir}/../.." && pwd)
if [[ $(basename "$(dirname "${repo_dir}")") == 3rdparty ]]; then
    cache_root=${FLASH_MLA_CACHE_ROOT:-"${parent_dir}/work_dirs/.cache/sglang-build"}
    repo_key=$(basename "${parent_dir}")
else
    cache_root=${FLASH_MLA_CACHE_ROOT:-"${repo_dir}/.cache/sglang-build"}
    repo_key=$(basename "${repo_dir}")
fi
repo_key=$(printf '%s' "${repo_key}" | tr -c '[:alnum:]_.-' '_')
build_dir=${FLASH_MLA_BUILD_DIR:-"${cache_root}/build/${repo_key}/flashmla-sm90-direct"}
ccache_dir=${FLASH_MLA_CCACHE_DIR:-"${cache_root}/ccache"}

cpu_count=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)
default_jobs=$((cpu_count / 2))
if ((default_jobs < 1)); then
    default_jobs=1
elif ((default_jobs > 24)); then
    default_jobs=24
fi
build_jobs=${FLASH_MLA_BUILD_JOBS:-${default_jobs}}
nvcc_threads=${FLASH_MLA_NVCC_THREADS:-2}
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
    echo "FLASH_MLA_BUILD_JOBS must be a positive integer" >&2
    exit 2
fi
if [[ ! ${nvcc_threads} =~ ^[1-9][0-9]*$ ]]; then
    echo "FLASH_MLA_NVCC_THREADS must be a positive integer" >&2
    exit 2
fi

mkdir -p "${build_dir}/objects" "${ccache_dir}" "${cache_root}/logs"

export CCACHE_DIR=${ccache_dir}
export CCACHE_BASEDIR=${repo_dir}
export CCACHE_COMPILERCHECK=content
export CCACHE_MAXSIZE=${FLASH_MLA_CCACHE_MAXSIZE:-10G}
export CCACHE_NOHASHDIR=true
ccache --set-config="max_size=${CCACHE_MAXSIZE}" >/dev/null

cxx_compiler=${FLASH_MLA_CXX:-/usr/lib/ccache/c++}
if [[ ! -x ${cxx_compiler} ]]; then
    cxx_compiler=${FLASH_MLA_CXX_FALLBACK:-c++}
fi
nvcc_compiler=${FLASH_MLA_NVCC:-"ccache ${CUDA_HOME:-/usr/local/cuda}/bin/nvcc"}

build_extension() {
    (
        cd "${repo_dir}"
        MAX_JOBS="${build_jobs}" \
        NVCC_THREADS="${nvcc_threads}" \
        CXX="${cxx_compiler}" \
        PYTORCH_NVCC="${nvcc_compiler}" \
        FLASH_MLA_DISABLE_SM100=1 \
            "${python_bin}" setup.py build_ext --inplace \
            --build-temp "${build_dir}/objects" \
            --build-lib "${build_dir}/lib"
    )
}

echo "FlashMLA SM90 build: cpus=${cpu_count}, jobs=${build_jobs}, nvcc_threads=${nvcc_threads}"
echo "Shared cache root: ${cache_root}"
echo "Shared ccache directory: ${ccache_dir}"
echo "Persistent objects: ${build_dir}/objects"
build_extension

(
    cd "${repo_dir}"
    PYTHONPATH="${repo_dir}" "${python_bin}" -c \
        'from pathlib import Path; from flash_mla import cuda; path = Path(cuda.__file__).resolve(); root = Path.cwd().resolve(); assert root in path.parents, path; print(path)'
)

if (( verify_incremental )); then
    verify_log=$(mktemp "${cache_root}/logs/flashmla-sm90-noop-XXXXXX.log")
    build_extension 2>&1 | tee "${verify_log}"
    if ! grep -q "ninja: no work to do" "${verify_log}"; then
        echo "Incremental verification failed: the second build was not a Ninja no-op" >&2
        exit 1
    fi
    rm -f "${verify_log}"
fi
