# Activate an isolated runtime environment for DSparse, SGLang, ECHO, or AgentX.
# Usage: source artifact/env/use.sh [dsparse|sglang|echo|agentx]

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    echo "Usage: source ${BASH_SOURCE[0]} [dsparse|sglang|echo|agentx]" >&2
    exit 2
fi

_dsparse_mode="${1:-dsparse}"
_dsparse_env_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../config.sh
source "$_dsparse_env_dir/../config.sh"

case "$_dsparse_mode" in
    dsparse|sglang)
        _dsparse_env="$DSPARSE_ENV_DIR"
        if [[ "$_dsparse_mode" == "dsparse" ]]; then
            _dsparse_repo="$DSPARSE_ROOT/python:$DSPARSE_ROOT/3rdparty/FlashMLA"
        else
            _dsparse_repo="$SGLANG_REPO_DIR/python"
        fi
        export CUDA_HOME="${CUDA_HOME_DSPARSE:-$_dsparse_env}"
        if [[ -x "$_dsparse_env/bin/x86_64-conda-linux-gnu-cc" ]]; then
            export CC="$_dsparse_env/bin/x86_64-conda-linux-gnu-cc"
            export CXX="$_dsparse_env/bin/x86_64-conda-linux-gnu-c++"
        else
            export CC="${CC:-/usr/bin/gcc}"
            export CXX="${CXX:-/usr/bin/g++}"
        fi
        ;;
    echo)
        _dsparse_env="$ECHO_ENV_DIR"
        _dsparse_repo="$ECHO_REPO_DIR/sglang/python"
        if [[ -n "${ECHO_FLASHMLA_DIR:-}" ]]; then
            _dsparse_repo="${_dsparse_repo}:${ECHO_FLASHMLA_DIR}"
        fi
        if [[ -d "$_dsparse_env/cuda" ]]; then
            export CUDA_HOME="$_dsparse_env/cuda"
        else
            export CUDA_HOME="${CUDA_HOME_ECHO:-$_dsparse_env}"
        fi
        export CC="${CC:-/usr/bin/gcc}"
        export CXX="${CXX:-/usr/bin/g++}"
        ;;
    agentx)
        _dsparse_env="$AGENTX_ENV_DIR"
        _dsparse_repo=""
        ;;
    *)
        echo "Unknown env '$_dsparse_mode' (expected: dsparse | sglang | echo | agentx)" >&2
        unset _dsparse_mode _dsparse_env_dir
        return 2
        ;;
esac

unset LD_LIBRARY_PATH LIBRARY_PATH PYTHONHOME VIRTUAL_ENV
if [[ "$_dsparse_mode" == "dsparse" || "$_dsparse_mode" == "sglang" ]]; then
    # Expose Conda GCC 13.4 libstdc++ (GLIBCXX_3.4.32) for JIT kernels (e.g. FlashInfer)
    export LD_LIBRARY_PATH="$_dsparse_env/lib"
fi
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
unset NSA_KV_OFFLOAD NSA_DEV_CACHE_SIZE SGLANG_NSA_FUSE_LOGITS_RECALL_DECODE SGLANG_NSA_FUSE_LOGITS_RECALL_EXTEND

if [[ "$_dsparse_mode" == "agentx" ]]; then
    export PATH="$_dsparse_env/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    unset PYTHONPATH
else
    export PATH="$_dsparse_env/bin:$CUDA_HOME/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    export PYTHONPATH="$_dsparse_repo"
    export CUDA_PATH="$CUDA_HOME" CUDACXX="$CUDA_HOME/bin/nvcc" CUDAHOSTCXX="$CXX"
    if [[ -d "$CUDA_HOME/lib64/stubs" ]]; then
        export LIBRARY_PATH="$CUDA_HOME/lib64/stubs"
    fi
fi

export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
export NO_PROXY="127.0.0.1,localhost,::1,0.0.0.0" no_proxy="127.0.0.1,localhost,::1,0.0.0.0"

_dsparse_cache="/tmp/dsparse-${_dsparse_mode}-${UID}"
export XDG_CACHE_HOME="$_dsparse_cache/cache"
export TRITON_CACHE_DIR="$_dsparse_cache/triton"
export FLASHINFER_WORKSPACE_BASE="$_dsparse_cache/flashinfer"
export DG_JIT_CACHE_DIR="$_dsparse_cache/deepgemm" SGLANG_DG_CACHE_DIR="$_dsparse_cache/deepgemm"
mkdir -p "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE" "$DG_JIT_CACHE_DIR"

unset _dsparse_mode _dsparse_env_dir _dsparse_env _dsparse_repo _dsparse_cache
hash -r
