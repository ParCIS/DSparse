#!/usr/bin/env python3
"""Build standalone naive_host_fetch.so for Section 9.4.2 Host-Fetch baseline."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import sgl_kernel
from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parent
BUILD_DIR = ROOT / "build"
BUILD_DIR.mkdir(exist_ok=True)

sgl_kernel_dir = Path(sgl_kernel.__file__).resolve().parent
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0")

load(
    name="naive_host_fetch",
    sources=[str(ROOT / "naive_host_fetch.cu")],
    extra_cuda_cflags=["-O3"],
    extra_ldflags=[
        f"-L{sgl_kernel_dir}",
        "-l:flashmla_ops.abi3.so",
        f"-Wl,-rpath,{sgl_kernel_dir}",
    ],
    build_directory=str(BUILD_DIR),
    is_python_module=False,
    verbose=True,
)
shutil.copy2(BUILD_DIR / "naive_host_fetch.so", ROOT / "naive_host_fetch.so")
print(f"[BUILT] {ROOT / 'naive_host_fetch.so'}")
