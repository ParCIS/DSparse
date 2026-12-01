#!/usr/bin/env python3
"""Plot Section 9.4.2 & 9.4.3 scaling figures matching VLDB paper style:
  - Fig. B: glm_decode_scaling.{pdf,png}     (single-layer latency in ms, shared log y-axis)
  - Fig. C: glm_prefill_scaling.{pdf,png}    (single-layer latency in ms, shared log y-axis)
  - Fig. D: glm_indexer_normalized.{pdf,png} (grouped bars normalized to W=1, 64K)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

WORLD_SIZES = (1, 2, 4, 8)


def _setup_rc(
    *,
    labelsize: float = 13.0,
    titlesize: float = 12.2,
    ticksize: float = 11.5,
    legendsize: float = 11.8,
) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": ticksize,
        "axes.labelsize": labelsize,
        "axes.titlesize": titlesize,
        "xtick.labelsize": ticksize,
        "ytick.labelsize": ticksize,
        "legend.fontsize": legendsize,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.1,
        "xtick.major.width": 1.1,
        "ytick.major.width": 1.1,
        "xtick.major.size": 3.6,
        "ytick.major.size": 3.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def plot_decode_scaling(data_dir: Path, out_dir: Path) -> dict | None:
    modes = ["gpu_resident", "host_fetch", "dsparse"]
    raw: dict[str, dict[int, dict]] = {m: {} for m in modes}
    for m in modes:
        for w in WORLD_SIZES:
            p = data_dir / f"{m}_w{w}.json"
            if not p.exists():
                return None
            raw[m][w] = json.loads(p.read_text())["results"]

    _setup_rc(labelsize=11.5, titlesize=11.3, ticksize=10.7, legendsize=10.7)
    batch_sizes = [1, 8, 32]
    x = np.arange(len(WORLD_SIZES))

    styles = {
        "gpu_resident": dict(label="GPU-Resident", color="#1F77B4", marker="o", ms=4.6),
        "host_fetch": dict(label="Host-Fetch", color="#2CA02C", marker="s", ms=4.3),
        "dsparse": dict(label="DSparse", color="#FF7F0E", marker="^", ms=5.0),
    }

    fig, axes = plt.subplots(1, 3, figsize=(5.45, 2.35), sharey=True, dpi=300)
    summary: dict = {}
    all_ms = []

    for ax, bs in zip(axes, batch_sizes):
        bs_key = str(bs)
        base = raw["host_fetch"][1][bs_key]["latency_ms"]
        summary[bs_key] = {"base_host_fetch_w1_ms": base}
        for m in modes:
            vals_ms = [raw[m][w][bs_key]["latency_ms"] for w in WORLD_SIZES]
            norm = [v / base for v in vals_ms]
            all_ms.extend(vals_ms)
            st = styles[m]
            ax.plot(
                x,
                vals_ms,
                color=st["color"],
                marker=st["marker"],
                markersize=st["ms"],
                linewidth=1.8,
                label=st["label"],
                zorder=4,
            )
            summary[bs_key][m] = {
                "ms": [round(v, 5) for v in vals_ms],
                "norm": [round(v, 4) for v in norm],
                "speedup_w8_over_w1": round(vals_ms[0] / vals_ms[-1], 2),
                "hit_rate_pct": [raw[m][w][bs_key].get("hit_rate_pct") for w in WORLD_SIZES],
            }

        # Annotate DSparse W=1 -> W=8 speedup (matching Fig. 15 style)
        ds_vals = summary[bs_key]["dsparse"]["ms"]
        y1_ds, y8_ds = ds_vals[0], ds_vals[-1]
        sp_ds = summary[bs_key]["dsparse"]["speedup_w8_over_w1"]
        c_ds = "#D95F02"
        x_arr = x[-1] + 0.24
        ax.plot([x[0], x_arr], [y1_ds, y1_ds], color=c_ds, linestyle="--", linewidth=0.9, alpha=0.70, zorder=2)
        ax.plot([x[-1], x_arr], [y8_ds, y8_ds], color=c_ds, linestyle=":", linewidth=0.8, alpha=0.65, zorder=2)
        ax.annotate(
            "",
            xy=(x_arr, y8_ds),
            xytext=(x_arr, y1_ds),
            arrowprops=dict(arrowstyle="-|>", color=c_ds, lw=0.95, mutation_scale=6.5, shrinkA=0, shrinkB=0),
            zorder=5,
        )
        # Place text cleanly above the W=1 reference line where green Host-Fetch has wide clearance
        x_txt = {1: 2.20, 8: 1.32, 32: 0.88}[bs]
        ax.text(
            x_txt, y1_ds * 1.07, f"{sp_ds:.2f}×",
            ha="center", va="bottom", fontsize=9.4, fontweight="bold", color=c_ds, zorder=6,
        )

        ax.set_yscale("log")
        ax.set_title(f"Batch size: {bs}", pad=5)
        ax.set_xticks(x)
        ax.set_xticklabels([str(w) for w in WORLD_SIZES])
        ax.set_xlim(-0.26, 3.48)
        ax.grid(True, axis="y", which="major", linestyle="-", alpha=0.22, linewidth=0.75)
        ax.set_axisbelow(True)

    ymin = min(all_ms) * 0.72
    ymax = max(all_ms) * 1.32
    axes[0].set_ylim(ymin, ymax)
    cand_ticks = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    ticks = [t for t in cand_ticks if ymin * 0.95 <= t <= ymax * 1.05]
    axes[0].set_yticks(ticks)
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0].yaxis.set_minor_formatter(mticker.NullFormatter())
    axes[0].set_ylabel("Latency (ms, log)", labelpad=5)
    axes[1].set_xlabel("World size", labelpad=5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.53, 1.02),
        ncol=3,
        frameon=False,
        columnspacing=1.3,
        handlelength=1.8,
        handletextpad=0.45,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.89], w_pad=0.75)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"glm_decode_scaling.{ext}", bbox_inches="tight")
    plt.close(fig)
    return summary


def plot_prefill_scaling(data_dir: Path, out_dir: Path) -> dict | None:
    modes = ["gpu_resident", "host_fetch", "dsparse"]
    raw: dict[str, dict[int, dict]] = {m: {} for m in modes}
    for m in modes:
        for w in WORLD_SIZES:
            p = data_dir / f"{m}_w{w}.json"
            if not p.exists():
                return None
            raw[m][w] = json.loads(p.read_text())["results"]

    _setup_rc(labelsize=11.5, titlesize=11.3, ticksize=10.7, legendsize=10.7)
    extend_lens = [2048, 4096, 8192]
    x = np.arange(len(WORLD_SIZES))

    styles = {
        "gpu_resident": dict(label="GPU-Resident", color="#1F77B4", marker="o", ms=4.6),
        "host_fetch": dict(label="Host-Fetch", color="#2CA02C", marker="s", ms=4.3),
        "dsparse": dict(label="DSparse", color="#FF7F0E", marker="^", ms=5.0),
    }

    fig, axes = plt.subplots(1, 3, figsize=(5.45, 2.35), sharey=True, dpi=300)
    summary: dict = {}
    all_ms = []

    for ax, ext in zip(axes, extend_lens):
        ext_key = str(ext)
        summary[ext_key] = {}
        for m in modes:
            vals_ms = [raw[m][w][ext_key]["latency_ms"] for w in WORLD_SIZES]
            all_ms.extend(vals_ms)
            st = styles[m]
            ax.plot(
                x,
                vals_ms,
                color=st["color"],
                marker=st["marker"],
                markersize=st["ms"],
                linewidth=1.8,
                label=st["label"],
                zorder=4,
            )
            summary[ext_key][m] = {
                "ms": [round(v, 4) for v in vals_ms],
                "speedup_w8_over_w1": round(vals_ms[0] / vals_ms[-1], 2),
                "rounds": [raw[m][w][ext_key].get("weighted_rounds") for w in WORLD_SIZES],
            }

        # Annotate DSparse W=1 -> W=8 speedup (matching Fig. 15 style)
        ds_vals = summary[ext_key]["dsparse"]["ms"]
        y1_ds, y8_ds = ds_vals[0], ds_vals[-1]
        sp_ds = summary[ext_key]["dsparse"]["speedup_w8_over_w1"]
        c_ds = "#D95F02"
        x_arr = x[-1] + 0.24
        ax.plot([x[0], x_arr], [y1_ds, y1_ds], color=c_ds, linestyle="--", linewidth=0.9, alpha=0.70, zorder=2)
        ax.plot([x[-1], x_arr], [y8_ds, y8_ds], color=c_ds, linestyle=":", linewidth=0.8, alpha=0.65, zorder=2)
        ax.annotate(
            "",
            xy=(x_arr, y8_ds),
            xytext=(x_arr, y1_ds),
            arrowprops=dict(arrowstyle="-|>", color=c_ds, lw=0.95, mutation_scale=6.5, shrinkA=0, shrinkB=0),
            zorder=5,
        )
        ax.text(
            x_arr, y1_ds * 1.15, f"{sp_ds:.2f}×",
            ha="right", va="bottom", fontsize=9.4, fontweight="bold", color=c_ds, zorder=6,
        )

        ax.set_yscale("log")
        ax.set_title(f"Extend {ext // 1024}K", pad=5)
        ax.set_xticks(x)
        ax.set_xticklabels([str(w) for w in WORLD_SIZES])
        ax.set_xlim(-0.26, 3.48)
        ax.grid(True, axis="y", which="major", linestyle="-", alpha=0.22, linewidth=0.75)
        ax.set_axisbelow(True)

    ymin = min(all_ms) * 0.65
    ymax = max(all_ms) * 1.32
    axes[0].set_ylim(ymin, ymax)
    cand_ticks = [0.2, 0.5, 1, 2, 5, 10, 20, 50]
    ticks = [t for t in cand_ticks if ymin * 0.95 <= t <= ymax * 1.05]
    axes[0].set_yticks(ticks)
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0].yaxis.set_minor_formatter(mticker.NullFormatter())
    axes[0].set_ylabel("Latency (ms, log)", labelpad=5)
    axes[1].set_xlabel("World size", labelpad=5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.53, 1.02),
        ncol=3,
        frameon=False,
        columnspacing=1.3,
        handlelength=1.8,
        handletextpad=0.45,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.89], w_pad=0.75)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"glm_prefill_scaling.{ext}", bbox_inches="tight")
    plt.close(fig)
    return summary


def plot_indexer_scaling(data_dir: Path, out_dir: Path) -> dict | None:
    raw: dict[int, dict] = {}
    for w in WORLD_SIZES:
        p = data_dir / f"indexer_w{w}.json"
        if not p.exists():
            return None
        raw[w] = json.loads(p.read_text())["results"]

    _setup_rc(labelsize=11.3, titlesize=11.1, ticksize=10.5, legendsize=10.5)
    contexts = [
        (65536, "64K", "#1F88E5", "|||"),
        (131072, "128K", "#EB8134", "\\\\"),
        (262144, "256K", "#5CA93E", "//"),
        (524288, "512K", "#7E57C2", "---"),
        (1048576, "1M", "#D8437F", "xx"),
    ]
    base_ms = raw[1]["65536"]["latency_ms"]

    fig, ax = plt.subplots(figsize=(5.45, 2.88), dpi=300)
    x = np.arange(len(WORLD_SIZES))
    n_bars = len(contexts)
    width = 0.155
    offsets = (np.arange(n_bars) - (n_bars - 1) / 2.0) * (width + 0.01)

    summary: dict = {"base_w1_64k_ms": base_ms, "by_context": {}}
    ymax = 0.0

    for (ctx, lbl, color, hatch), off in zip(contexts, offsets):
        k = str(ctx)
        vals_ms = [raw[w][k]["latency_ms"] for w in WORLD_SIZES]
        norm = [v / base_ms for v in vals_ms]
        ymax = max(ymax, max(norm))
        ax.bar(
            x + off,
            norm,
            width=width,
            color=color,
            edgecolor="white",
            linewidth=0.7,
            hatch=hatch,
            label=lbl,
            zorder=3,
        )
        summary["by_context"][lbl] = {
            "ms": [round(v, 4) for v in vals_ms],
            "norm": [round(v, 4) for v in norm],
            "speedup_w8_over_w1": round(vals_ms[0] / vals_ms[-1], 2),
        }

    ax.axhline(1.0, color="#C62828", linestyle="--", linewidth=1.25, zorder=4)

    # Annotate speedup relative to W=1 directly above every bar from W=2 onward
    text_colors = {
        "64K": "#1565C0",
        "128K": "#C85A17",
        "256K": "#2E7D32",
        "512K": "#5E35B1",
        "1M": "#B82560",
    }
    for (ctx, lbl, _color, _hatch), off in zip(contexts, offsets):
        vals_ms = summary["by_context"][lbl]["ms"]
        norm = summary["by_context"][lbl]["norm"]
        for wi in range(1, len(WORLD_SIZES)):
            sp = vals_ms[0] / vals_ms[wi]
            y_txt = max(norm[wi] + 0.28, 1.22)
            ax.text(
                x[wi] + off,
                y_txt,
                f"{sp:.2f}×",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=8.6,
                fontweight="bold",
                color=text_colors[lbl],
                zorder=6,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([str(w) for w in WORLD_SIZES])
    ax.set_xlabel("World size", labelpad=5)
    ax.set_ylabel("Normalized latency", labelpad=5)
    ax.set_xlim(-0.55, len(WORLD_SIZES) - 0.45)
    ax.set_ylim(0.0, ymax * 1.12)

    # Include explicit tick at 1 highlighted in red
    step = 5.0 if ymax > 10.0 else 2.0
    base_ticks = list(np.arange(0.0, ymax * 1.08, step))
    if 1.0 not in base_ticks:
        base_ticks = sorted(base_ticks + [1.0])
    ax.set_yticks(base_ticks)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(round(v))}"))
    for tick, val in zip(ax.get_yticklabels(), base_ticks):
        if abs(val - 0.0) < 1e-6:
            tick.set_va("top")
        elif abs(val - 1.0) < 1e-6:
            tick.set_color("#C62828")
            tick.set_va("bottom")

    ax.grid(True, axis="y", linestyle="-", alpha=0.22, linewidth=0.75)
    ax.set_axisbelow(True)

    handles, labels = ax.get_legend_handles_labels()
    # Add "Context length" title inline to the left of legend entries
    title_handle = plt.Line2D([], [], linestyle="none")
    ax.legend(
        [title_handle] + handles,
        ["Context length"] + labels,
        loc="upper center",
        bbox_to_anchor=(0.48, 1.16),
        ncol=n_bars + 1,
        frameon=False,
        columnspacing=0.80,
        handlelength=1.1,
        handletextpad=0.35,
    )
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"glm_indexer_normalized.{ext}", bbox_inches="tight")
    plt.close(fig)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-root", type=Path, default=Path(os.environ.get("RESULTS_ROOT", "results")) / "figure13_figure14_figure15")
    args = ap.parse_args()

    out_dir = args.exp_root / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    dec = plot_decode_scaling(args.exp_root / "scaling_decode", out_dir)
    if dec is not None:
        summary["decode_scaling"] = dec
        print("=== Fig. B: Decode Scaling (L=128K) ===")
        for bs, d in dec.items():
            print(
                f"  B={bs:>2s}: DSparse W1->W8={d['dsparse']['speedup_w8_over_w1']:.2f}x | "
                f"Host-Fetch W1->W8={d['host_fetch']['speedup_w8_over_w1']:.2f}x | "
                f"DSparse vs Host-Fetch @W8={d['host_fetch']['ms'][-1]/d['dsparse']['ms'][-1]:.2f}x | "
                f"HitRate(DSparse)={d['dsparse']['hit_rate_pct']}"
            )

    pref = plot_prefill_scaling(args.exp_root / "scaling_prefill", out_dir)
    if pref is not None:
        summary["prefill_scaling"] = pref
        print("\n=== Fig. C: Prefill Scaling (L=128K) ===")
        for ext, d in pref.items():
            print(
                f"  Ext={int(ext)//1024}K: DSparse W1->W8={d['dsparse']['speedup_w8_over_w1']:.2f}x | "
                f"Host-Fetch W1->W8={d['host_fetch']['speedup_w8_over_w1']:.2f}x | "
                f"DSparse ms={d['dsparse']['ms']} | Host-Fetch ms={d['host_fetch']['ms']} | "
                f"GPU-Res ms={d['gpu_resident']['ms']}"
            )

    idx = plot_indexer_scaling(args.exp_root / "scaling_indexer", out_dir)
    if idx is not None:
        summary["indexer_scaling"] = idx
        print(f"\n=== Fig. D: Distributed Indexer Scaling (N=64, base W1/64K={idx['base_w1_64k_ms']:.4f} ms) ===")
        for lbl, d in idx["by_context"].items():
            print(f"  L={lbl:4s}: W1->W8={d['speedup_w8_over_w1']:.2f}x | ms={d['ms']} | norm={d['norm']}")

    summary_path = out_dir / "scaling_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved scaling summary and figures to {out_dir}")


if __name__ == "__main__":
    main()
