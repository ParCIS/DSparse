#!/usr/bin/env python3
"""Figure 6 (§6.1): 8-GPU Hash-based token assignment vs. Contiguous splitting."""
from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import (
    DEFAULT_OUT_DIR,
    DEFAULT_TRACE_DIR,
    LANDMARKS,
    discover_prompts,
    load_landmark_trace,
    smooth_curve,
)

WORLD_SIZE = 8
TOTAL_BUFFERS = (4096, 8192)


def _hash32_mod_p(ids: np.ndarray, p: int = WORLD_SIZE) -> np.ndarray:
    x = ids.astype(np.uint32)
    x ^= x >> np.uint32(16)
    x = (x * np.uint32(0x85EBCA6B)) & np.uint32(0xFFFFFFFF)
    x ^= x >> np.uint32(13)
    x = (x * np.uint32(0xC2B2AE35)) & np.uint32(0xFFFFFFFF)
    x ^= x >> np.uint32(16)
    return (x % np.uint32(p)).astype(np.int32)


def assign_contiguous(topk_np: np.ndarray, p: int = WORLD_SIZE) -> np.ndarray:
    T, k = topk_np.shape
    per_gpu = k // p
    return topk_np.reshape(T, p, per_gpu).transpose(1, 0, 2).copy()


def assign_hash_balanced(topk_np: np.ndarray, p: int = WORLD_SIZE) -> np.ndarray:
    T, k = topk_np.shape
    per_gpu = k // p
    out = np.empty((p, T, per_gpu), dtype=np.int32)

    for t in range(T):
        row = topk_np[t]
        ranks = _hash32_mod_p(row, p)
        buckets = [row[ranks == r] for r in range(p)]
        excess: list[np.ndarray] = []
        counts = np.zeros(p, dtype=np.int32)

        for r in range(p):
            b = buckets[r]
            if b.size >= per_gpu:
                out[r, t, :] = b[:per_gpu]
                counts[r] = per_gpu
                if b.size > per_gpu:
                    excess.append(b[per_gpu:])
            else:
                out[r, t, : b.size] = b
                counts[r] = b.size

        if excess:
            pool = np.concatenate(excess)
            cursor = 0
            for r in range(p):
                need = per_gpu - counts[r]
                if need > 0:
                    out[r, t, counts[r] :] = pool[cursor : cursor + need]
                    cursor += need

    return out


def _sim_lru_cpu_fast(seq_2d: np.ndarray, cap: int) -> np.ndarray:
    T, m = seq_2d.shape
    cache: OrderedDict[int, None] = OrderedDict()
    hit_rates = np.zeros(T, dtype=np.float64)
    move_to_end = cache.move_to_end
    popitem = cache.popitem

    for t in range(T):
        row = seq_2d[t].tolist()
        hits = 0
        misses = []
        for x in row:
            if x in cache:
                hits += 1
                move_to_end(x)
            else:
                misses.append(x)
        hit_rates[t] = (hits / m) * 100.0
        for x in misses:
            cache[x] = None
        excess = len(cache) - cap
        while excess > 0:
            popitem(last=False)
            excess -= 1

    return hit_rates


def _eval_one_prompt(args: tuple[Path, str, int]) -> tuple[Dict[str, np.ndarray], float]:
    pdir, landmark, num_steps = args
    topk_all, meta = load_landmark_trace(pdir, landmark)
    weights = meta["layer_weights"]

    keys = [f"{cap}_{mode}" for cap in TOTAL_BUFFERS for mode in ("contiguous", "hash")]
    acc = {k: np.zeros(num_steps, dtype=np.float64) for k in keys}
    total_w = 0.0

    for lidx, w in enumerate(weights):
        sub_np = topk_all[lidx, : num_steps + 1]
        parts = {
            "contiguous": assign_contiguous(sub_np, WORLD_SIZE),
            "hash": assign_hash_balanced(sub_np, WORLD_SIZE),
        }
        for mode, p_arr in parts.items():
            for total_cap in TOTAL_BUFFERS:
                per_gpu_cap = total_cap // WORLD_SIZE
                step_hr = np.zeros(num_steps, dtype=np.float64)
                for r in range(WORLD_SIZE):
                    hr_r = _sim_lru_cpu_fast(p_arr[r], per_gpu_cap)
                    step_hr += hr_r[1:]
                acc[f"{total_cap}_{mode}"] += w * (step_hr / WORLD_SIZE)
        total_w += w

    return acc, total_w


def evaluate_landmark(trace_dir: Path, landmark: str, num_steps: int, workers: int = 16) -> Dict[str, np.ndarray]:
    prompt_dirs = discover_prompts(trace_dir, landmark)
    tasks = [(pdir, landmark, num_steps) for pdir in prompt_dirs]
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
        results = list(ex.map(_eval_one_prompt, tasks))

    keys = [f"{cap}_{mode}" for cap in TOTAL_BUFFERS for mode in ("contiguous", "hash")]
    acc = {k: np.zeros(num_steps, dtype=np.float64) for k in keys}
    total_w = sum(w for _, w in results)
    for p_acc, _ in results:
        for k in keys:
            acc[k] += p_acc[k]
    for k in keys:
        acc[k] /= total_w
    return acc


def plot_figure6(curves: Dict[str, np.ndarray], out_dir: Path, smooth_win: int = 5):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "axes.labelsize": 11.0,
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "legend.fontsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    steps = np.arange(1, len(curves["4096_hash"]) + 1)
    fig, ax = plt.subplots(figsize=(5.3, 3.45), dpi=300)

    specs = [
        ("4096_contiguous", "4096: Contiguous splitting", "#1F77B4", "--", "s", "white", 20),
        ("8192_contiguous", "8192: Contiguous splitting", "#1B9E77", "--", "D", "white", 35),
        ("4096_hash",       "4096: Hash-based",           "#1F77B4", "-",  "s", "#1F77B4", 20),
        ("8192_hash",       "8192: Hash-based",           "#1B9E77", "-",  "D", "#1B9E77", 35),
    ]

    for key, label, color, ls, marker, mfc, offset in specs:
        y = smooth_curve(curves[key], smooth_win)
        plot_kwargs = dict(
            color=color, linestyle=ls, linewidth=1.8, marker=marker,
            markevery=(offset, 50), markersize=5.0, markerfacecolor=mfc,
            markeredgewidth=1.4, label=label,
        )
        if ls == "--":
            plot_kwargs["dashes"] = (2.8, 1.8)
        ax.plot(steps, y, **plot_kwargs)

    ax.set_xlabel("Decode step")
    ax.set_ylabel("Cache hit rate (%)")
    ax.set_xlim(0, len(steps))
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(True, axis="y", linestyle="-", alpha=0.18, linewidth=0.7)
    ax.legend(
        title="Total buffer capacity (tokens) / assignment methods",
        title_fontsize=9.6, loc="upper center", bbox_to_anchor=(0.5, 1.30),
        ncol=2, frameon=False, columnspacing=1.0, handletextpad=0.5, handlelength=3.6,
    )

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"glm_hash_hit_rate.{ext}", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", type=Path, default=DEFAULT_TRACE_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--plot-landmark", default="64K")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--smooth", type=int, default=5)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--all-landmarks", action="store_true")
    ap.add_argument("--replot-only", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "hash_assignment.json"

    if args.replot_only and cache_path.exists():
        raw = json.loads(cache_path.read_text())
        all_res = {lm: {k: np.array(v) for k, v in d.items()} for lm, d in raw.items()}
        plot_figure6(all_res[args.plot_landmark], args.out_dir, args.smooth)
        print(f"Replotted Figure 6 ({args.plot_landmark})", flush=True)
        return

    target_lms = LANDMARKS if args.all_landmarks else (args.plot_landmark,)
    lines = [
        "# Figure 6 (§6.1): 8-GPU Hash-Based vs. Contiguous Splitting Hit Rate (78-layer weighted, 400 steps)",
        "",
        "| Context | 4096 Contiguous | 4096 Hash | 8192 Contiguous | 8192 Hash |",
        "|---:|---:|---:|---:|---:|",
    ]
    all_res = {}
    for lm in target_lms:
        curves = evaluate_landmark(args.trace_dir, lm, args.steps, workers=args.workers)
        all_res[lm] = curves
        row = (
            f"| **{lm}** | {curves['4096_contiguous'].mean():.2f}% | {curves['4096_hash'].mean():.2f}% | "
            f"{curves['8192_contiguous'].mean():.2f}% | {curves['8192_hash'].mean():.2f}% |"
        )
        lines.append(row)
        print(row, flush=True)

    (args.out_dir / "figure6_hash_assignment.md").write_text("\n".join(lines) + "\n")
    cache_path.write_text(
        json.dumps({lm: {k: v.tolist() for k, v in d.items()} for lm, d in all_res.items()})
    )
    plot_figure6(all_res[args.plot_landmark], args.out_dir, args.smooth)
    print(f"Saved Figure 6 outputs to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
