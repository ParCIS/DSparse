# sglang-kernel (prior sgl-kernel)

[Kernel Library](https://github.com/sgl-project/sglang/tree/main/sgl-kernel) for LLM inference engines

<div align="center">

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](https://github.com/sgl-project/sglang/blob/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/sglang-kernel)](https://pypi.org/project/sglang-kernel)

</div>

`sglang-kernel` provides optimized compute primitives for LLM inference engines, enabling efficient inference for large language models and vision-language models through custom kernel operations. The source tree remains under the `sgl-kernel/` directory and the Python import path remains `sgl_kernel`.

## Installation
Requires torch == 2.11.0

```bash
# Latest version
pip3 install sglang-kernel --upgrade
```

## Building from Source
Requires
- CMake ≥3.31,
- Python ≥3.10
- scikit-build-core
- ninja(optional)

### Local DSA-cache development workflow

The H100 development machine uses one shared `/usr/bin/python` environment and
one compatible shared `sgl_kernel` installation. This repository is the only
owner of native builds. Other SGLang worktrees select only their upper Python
source with `PYTHONPATH=<worktree>/python`; they do not rebuild or reinstall
native dependencies.

The build mode is selected by what changed, not by the desired test name:

| Change or gate | Command | Scope |
|---|---|---|
| Direct FlashMLA development | `3rdparty/FlashMLA/tools/build_sm90.sh --verify-incremental` | Direct `flash_mla.cuda` only |
| SGLang DSA/FlashMLA development | `sgl-kernel/build_flashmla_sm90.sh --verify-incremental` | SGLang `flashmla_ops` only |
| Full-wheel gate | `make -C sgl-kernel build` | Complete `sgl-kernel` wheel |

Do not run the complete wheel build after every FlashMLA edit. It also compiles
upstream FA3 and common SM90/SM100 extensions, even though FA3 is not on the
DSA-cache execution path. Run it once after the FlashMLA-only tests and Python
lifecycle tests are stable, then immediately verify that a second build performs
no CUDA compilation.

The Makefile defaults to `/usr/bin/python`. Its persistent wheel build and
FetchContent `_deps` belong to this repository; ccache is shared. Do not create
SHA-named dependency directories or copy this native build into baseline
worktrees.

### Use Makefile to build from the sgl-kernel source tree

```bash
make build
```

The regular build uses the persistent directory
`/sgl-workspace/.cache/sglang-build/build/sglang-dsa-cache/wheel`. CMake keeps
downloaded dependencies in its `_deps` tree. Reusing this directory preserves
normal Ninja incremental builds.

Moving an existing wheel from a shared/hashed FetchContent source path into its
own `_deps` changes Ninja source and output paths and therefore requires one
full rebuild. Once that migration build succeeds, keep the directory in place;
normal source edits are incremental and an unchanged build must be a no-op.

Install a completed wheel into the shared Python without changing its other
dependencies:

```bash
/usr/bin/python -m pip install --user dist/*.whl --force-reinstall --no-deps --break-system-packages
```

At runtime, verify that `sys.executable` is `/usr/bin/python` and
`sgl_kernel.flashmla_ops` is loaded from the shared user-site `sgl_kernel`
package. Also print `sglang.__file__` to prove which upper SGLang worktree is under test.
Official, feature-off and feature-on all use this same compatible native
package; feature-on differs only through its explicit server flags.

### Limit build resource usage (CPU / parallelism)

By default, `make build` starts from half the available CPU cores, caps that at
32 jobs, and reduces it further when current available memory cannot safely
support that many heavy CUDA translation units. It uses two NVCC frontend
threads per job. You can override either dimension:

```bash
# Limit parallel jobs (controls both make and cmake parallelism)
make build MAX_JOBS=2

# Additionally limit NVCC internal threads (reduces CPU and peak memory)
make build MAX_JOBS=2 NVCC_THREADS=1
```

CUDA translation units can consume substantially more memory than ordinary C++
compilation. On the current 64-core, 512 GiB host the verified development
setting is 24 jobs with two NVCC threads. Lower it only when concurrent jobs
reduce available memory.

### Fast incremental FlashMLA/DSA development build

For the DSA integration, build only `flashmla_ops` and reuse a persistent,
machine-wide cache instead of configuring the complete kernel package in a new
`/tmp` directory each time:

```bash
./build_flashmla_sm90.sh --verify-incremental
```

The script builds this repository's `../3rdparty/FlashMLA` source, stores
Ninja objects under `/sgl-workspace/.cache/sglang-build`, and updates only
`flashmla_ops` plus its three Python wrappers in the shared package. It
does not configure unrelated kernel targets. On this host it defaults to 24
Ninja jobs and two NVCC frontend threads per job. The locations and concurrency
remain overridable:

```bash
SGL_KERNEL_CACHE_ROOT=/persistent/sglang-build \
SGL_KERNEL_BUILD_JOBS=16 \
SGL_KERNEL_NVCC_THREADS=4 \
./build_flashmla_sm90.sh
```

Keep the same build directory for normal edits so Ninja recompiles only changed
translation units. Remove and reconfigure it only when the Python, CUDA
toolkit, target architecture, or ABI-affecting CMake options change.

## Contribution

### Steps to add a new kernel:

1. Implement the kernel in [csrc](https://github.com/sgl-project/sglang/tree/main/sgl-kernel/csrc)
2. Expose the interface in [include/sgl_kernel_ops.h](https://github.com/sgl-project/sglang/blob/main/sgl-kernel/include/sgl_kernel_ops.h)
3. Create torch extension in [csrc/common_extension.cc](https://github.com/sgl-project/sglang/blob/main/sgl-kernel/csrc/common_extension.cc)
4. Update [CMakeLists.txt](https://github.com/sgl-project/sglang/blob/main/sgl-kernel/CMakeLists.txt) to include new CUDA source
5. Expose Python interface in [python](https://github.com/sgl-project/sglang/blob/main/sgl-kernel/python/sgl_kernel)
6. Add test and benchmark

### Development Tips

1. When creating torch extensions, add the function definition with `m.def`, and device binding with `m.impl`:

- How to write schema: [Schema reference](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/README.md#func)

   ```cpp
   // We need def with schema here for torch.compile
   m.def(
    "bmm_fp8(Tensor A, Tensor B, Tensor! D, Tensor A_scale, Tensor B_scale, Tensor workspace_buffer, "
    "int cublas_handle) -> ()");
   m.impl("bmm_fp8", torch::kCUDA, &bmm_fp8);
   ```

### Adapting C++ Native Types for Torch Compatibility

Third-party C++ libraries often use int and float, but PyTorch bindings require int64_t and double due to Python's type mapping.

Use make_pytorch_shim from sgl_kernel_torch_shim.h to handle conversions automatically:

```cpp

// Add type conversion for int -> int64_t
template <>
struct pytorch_library_compatible_type<int> {
  using type = int64_t;
  static int convert_from_type(int64_t arg) {
    TORCH_CHECK(arg <= std::numeric_limits<int>::max(), "value too large");
    TORCH_CHECK(arg >= std::numeric_limits<int>::min(), "value too small");
    return arg;
  }
};
```
```cpp
// Wrap your function
m.impl("fwd", torch::kCUDA, make_pytorch_shim(&mha_fwd));
```

### Testing & Benchmarking

1. Add pytest tests in [tests/](https://github.com/sgl-project/sglang/tree/main/sgl-kernel/tests), if you need to skip some test, please use `@pytest.mark.skipif`

```python
@pytest.mark.skipif(
    skip_condition, reason="Nvfp4 Requires compute capability of 10 or above."
)
```

2. Add benchmarks using [triton benchmark](https://triton-lang.org/main/python-api/generated/triton.testing.Benchmark.html) in [benchmark/](https://github.com/sgl-project/sglang/tree/main/sgl-kernel/benchmark)

   **We recommend using `triton.testing.do_bench_cudagraph` for kernel benchmarking**:

   Compared to `triton.testing.do_bench`, `do_bench_cudagraph` provides:
   - Reduced CPU overhead impact for more accurate kernel performance measurements
   - Incorporation of PDL (Programmatic Dependent Launch) effects into individual kernel results
   - More realistic performance data on PDL-supported architectures (SM >= 90)

3. Run test suite

## Kernel Size Analysis

Analyze CUDA kernel sizes in compiled wheel files to identify oversized kernels and template-instantiation bloat:

This tool requires `cubloaty` (install with `pip install cubloaty`) to work.

```bash
# Install cubloaty
pip install cubloaty

# Analyze a wheel file
python analyze_whl_kernel_sizes.py path/to/sglang_kernel-*.whl

# Custom output file
python analyze_whl_kernel_sizes.py path/to/sglang_kernel-*.whl --output my_analysis.txt
```

The tool generates:
- A text report with:
  - Kernel groups (by name prefix)
  - Individual kernel sizes (sorted by size)

Use this to identify large kernels and potential template instantiation bloat.

## FAQ
- Q: Segmentation fault with CUDA 12.6
- A: Update ptxas to 12.8, reference: [segment fault error](https://github.com/Dao-AILab/flash-attention/issues/1453)
