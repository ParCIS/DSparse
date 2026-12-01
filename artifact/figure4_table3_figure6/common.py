"""Shared trace loader, 78-layer weighting, and exact LRU simulator."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np

LANDMARKS = ("8K", "16K", "32K", "64K", "128K")
K_TOPK = 2048
DEFAULT_TRACE_DIR = Path(
    os.environ.get("TOPK_TRACE_DIR", "results/figure4_table3_figure6/topk_traces")
)
DEFAULT_OUT_DIR = Path(
    os.environ.get("RESULTS_ROOT", "results")
) / "figure4_table3_figure6" / "results"


def discover_prompts(trace_root: Path, landmark: str) -> List[Path]:
    dirs = sorted(
        p for p in trace_root.iterdir()
        if p.is_dir() and (p / landmark / "topk_idx.npy").exists() and (p / landmark / "meta.json").exists()
    )
    if not dirs:
        raise FileNotFoundError(f"No traces found for landmark {landmark} under {trace_root}")
    return dirs


def load_landmark_trace(prompt_dir: Path, landmark: str) -> Tuple[np.ndarray, dict]:
    lm_dir = prompt_dir / landmark
    meta = json.loads((lm_dir / "meta.json").read_text())
    topk = np.load(lm_dir / "topk_idx.npy")  # [21, 2048, 2048] int32, score-sorted descending
    return topk, meta


def sim_lru_hit_rates(topk_idx, cap: int, max_pos: int) -> np.ndarray:
    """Exact single-buffer fixed-capacity LRU simulation (PyTorch)."""
    import torch

    T, m = topk_idx.shape
    device = topk_idx.device
    last_used = torch.full((max_pos,), -1, dtype=torch.int32, device=device)
    cur_size = 0
    clock = 1
    hit_rates = np.zeros(T, dtype=np.float64)

    for t in range(T):
        idx = topk_idx[t]
        hit_mask = last_used[idx] >= 0
        n_hit = int(hit_mask.sum().item())
        n_miss = m - n_hit
        hit_rates[t] = (n_hit / m) * 100.0

        if n_hit > 0:
            last_used[idx[hit_mask]] = clock
        if n_miss > 0:
            need_evict = max(0, cur_size + n_miss - cap)
            if need_evict > 0:
                elig = (last_used >= 0) & (last_used < clock)
                eff = torch.where(elig, last_used, torch.iinfo(torch.int32).max)
                _, ev = torch.topk(eff, need_evict, largest=False, sorted=False)
                last_used[ev] = -1
                cur_size -= need_evict
            last_used[idx[~hit_mask]] = clock
            cur_size += n_miss
        clock += 1

    return hit_rates


def smooth_curve(y: np.ndarray, win: int = 5) -> np.ndarray:
    """Warm-up-preserving centered moving average."""
    if win <= 1:
        return y
    n = len(y)
    half = win // 2
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        h = min(half, i)
        lo = max(0, i - h)
        hi = min(n, i + h + 1)
        out[i] = y[lo:hi].mean()
    return out
