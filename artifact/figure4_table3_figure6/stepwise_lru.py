#!/usr/bin/env python3
"""Figure 4 (§5.1): Step-wise bounded-LRU decoding KV cache hit rate across buffer sizes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import (
    DEFAULT_OUT_DIR,
    DEFAULT_TRACE_DIR,
    LANDMARKS,
    discover_prompts,
    load_landmark_trace,
    sim_lru_hit_rates,
    smooth_curve,
)

LRU_CAPS = (2048, 4096, 6144, 8192)


def evaluate_landmark(
    trace_dir: Path, landmark: str, num_steps: int, device: torch.device
) -> Dict[int, np.ndarray]:
    prompt_dirs = discover_prompts(trace_dir, landmark)
    acc = {cap: np.zeros(num_steps, dtype=np.float64) for cap in LRU_CAPS}
    total_w = 0.0

    for pdir in prompt_dirs:
        topk_all, meta = load_landmark_trace(pdir, landmark)
        weights = meta["layer_weights"]
        max_pos = meta["start_pos"] + meta["num_queries"]

        for lidx, w in enumerate(weights):
            tk = torch.as_tensor(topk_all[lidx, : num_steps + 1], dtype=torch.long, device=device)
            for cap in LRU_CAPS:
                hr = sim_lru_hit_rates(tk, cap, max_pos)
                acc[cap] += w * hr[1:]
            total_w += w
            del tk

    for cap in LRU_CAPS:
        acc[cap] /= total_w
    return acc


def plot_figure4(hit_rates: Dict[int, np.ndarray], out_dir: Path, smooth_win: int = 5):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "axes.labelsize": 11.0,
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "legend.fontsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    styles = {
        2048: dict(color="#222222", ls="-",  marker="o", markersize=5.2),
        4096: dict(color="#1F77B4", ls="--", marker="s", markersize=5.0),
        6144: dict(color="#D95F02", ls="-.", marker="^", markersize=5.2),
        8192: dict(color="#1B9E77", ls=":",  marker="D", markersize=4.8),
    }

    steps = np.arange(1, len(hit_rates[4096]) + 1)
    fig, ax = plt.subplots(figsize=(5.2, 3.3), dpi=300)

    for idx, cap in enumerate(LRU_CAPS):
        st = styles[cap]
        y = smooth_curve(hit_rates[cap], smooth_win)
        ax.plot(
            steps, y, color=st["color"], linestyle=st["ls"], linewidth=1.8,
            marker=st["marker"], markevery=(20 + idx * 14, 55),
            markersize=st["markersize"], markerfacecolor="white", markeredgewidth=1.4,
            label=f"{cap}",
        )

    ax.set_xlabel("Decode step")
    ax.set_ylabel("Cache hit rate (%)")
    ax.set_xlim(0, len(steps))
    ax.set_ylim(50, 100)
    ax.set_yticks([50, 60, 70, 80, 90, 100])
    ax.grid(True, axis="y", linestyle="-", alpha=0.18, linewidth=0.7)
    ax.legend(
        title="Buffer capacity (tokens)", title_fontsize=10.0,
        loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=4,
        frameon=False, columnspacing=1.0, handletextpad=0.45, handlelength=1.9,
    )

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"glm_decode_cache_hit_rate.{ext}", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", type=Path, default=DEFAULT_TRACE_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--plot-landmark", default="64K")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--smooth", type=int, default=5)
    ap.add_argument("--replot-only", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "stepwise_lru.json"

    if args.replot_only and cache_path.exists():
        raw = json.loads(cache_path.read_text())
        all_curves = {lm: {int(k): np.array(v) for k, v in d.items()} for lm, d in raw.items()}
        plot_figure4(all_curves[args.plot_landmark], args.out_dir, args.smooth)
        print(f"Replotted Figure 4 ({args.plot_landmark})", flush=True)
        return

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    lines = [
        "# Figure 4 (§5.1): Step-Wise Bounded LRU Hit Rate (78-layer weighted, 400 steps)",
        "",
        "| Context | Buffer 2048 | Buffer 4096 | Buffer 6144 | Buffer 8192 |",
        "|---:|---:|---:|---:|---:|",
    ]
    all_curves = {}
    for lm in LANDMARKS:
        hr = evaluate_landmark(args.trace_dir, lm, args.steps, device)
        all_curves[lm] = hr
        row = (
            f"| **{lm}** | {hr[2048].mean():.2f}% | {hr[4096].mean():.2f}% | "
            f"{hr[6144].mean():.2f}% | {hr[8192].mean():.2f}% |"
        )
        lines.append(row)
        print(row, flush=True)

    (args.out_dir / "figure4_stepwise_lru.md").write_text("\n".join(lines) + "\n")
    cache_path.write_text(
        json.dumps({lm: {str(k): v.tolist() for k, v in d.items()} for lm, d in all_curves.items()})
    )
    plot_figure4(all_curves[args.plot_landmark], args.out_dir, args.smooth)
    print(f"Saved Figure 4 outputs to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
