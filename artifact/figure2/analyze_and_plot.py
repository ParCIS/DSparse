#!/usr/bin/env python3
"""Analyze CUPTI profiler traces and plot Figure 2 (glm_indexer_proportion.{pdf,png})."""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PREFIX_LABELS = ["16K", "32K", "64K", "128K"]
PREFIX_X = [16, 32, 64, 128]


def _union_ms(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    intervals.sort()
    tot = 0.0
    cs, ce = intervals[0]
    for s, e in intervals[1:]:
        if s <= ce:
            ce = max(ce, e)
        else:
            tot += ce - cs
            cs, ce = s, e
    tot += ce - cs
    return tot / 1000.0


def parse_prefill_2k(prefill_root: str, label: str) -> dict:
    paths = sorted(glob.glob(os.path.join(prefill_root, f"L{label}_prefill2k", "*-TP-0*.trace.json.gz")))
    non_dec = [p for p in paths if "DECODE" not in os.path.basename(p)]
    path = non_dec[0] if non_dec else paths[0]
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        evs = json.load(f)["traceEvents"]

    idx_spans = defaultdict(list)
    cpu_rt = {}
    kernels = []
    for e in evs:
        if e.get("ph") != "X":
            continue
        cat = str(e.get("cat", "")).lower()
        name = e.get("name", "")
        if name == "DSA_INDEXER_FORWARD":
            idx_spans[e["tid"]].append((e["ts"], e["ts"] + e["dur"]))
        elif "cuda" in cat or cat == "runtime":
            cid = e.get("args", {}).get("correlation")
            if cid is not None:
                cpu_rt[cid] = (e["tid"], e["ts"])
        elif cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            kernels.append(e)

    def in_idx(tid, ts) -> bool:
        for s, en in idx_spans.get(tid, ()):
            if s <= ts <= en:
                return True
        return False

    n_mla = sum(1 for k in kernels if "flash_fwd_splitkv_mla" in k["name"])
    n_steps = max(1, n_mla // 78)
    all_iv = [(k["ts"], k["ts"] + k["dur"]) for k in kernels]
    idx_iv = []
    for k in kernels:
        cid = k.get("args", {}).get("correlation")
        if cid in cpu_rt and in_idx(*cpu_rt[cid]):
            idx_iv.append((k["ts"], k["ts"] + k["dur"]))

    tot_ms = _union_ms(all_iv) / n_steps
    idx_ms = _union_ms(idx_iv) / n_steps
    return {
        "steps": n_steps,
        "total_ms": round(tot_ms, 3),
        "indexer_ms": round(idx_ms, 3),
        "share_pct": round(idx_ms / tot_ms * 100.0, 2),
    }


def parse_decode_step(decode_root: str, label: str) -> dict:
    paths = sorted(glob.glob(os.path.join(decode_root, f"L{label}_decode", "*-TP-0-DECODE.trace.json.gz")))
    path = paths[0]
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        evs = json.load(f)["traceEvents"]

    kernels = sorted(
        [
            e
            for e in evs
            if e.get("ph") == "X"
            and str(e.get("cat", "")).lower() in ("kernel", "gpu_memcpy", "gpu_memset")
        ],
        key=lambda e: e["ts"],
    )
    chunks, cur = [], [kernels[0]]
    for k in kernels[1:]:
        if k["ts"] - (cur[-1]["ts"] + cur[-1]["dur"]) > 400:
            chunks.append(cur)
            cur = [k]
        else:
            cur.append(k)
    chunks.append(cur)
    steps = [c for c in chunks if len(c) > 2000]

    tots, idxs, pcts = [], [], []
    for s in steps:
        tw = (max(k["ts"] + k["dur"] for k in s) - min(k["ts"] for k in s)) / 1000.0
        tpos = [i for i, k in enumerate(s) if "topk_transform_decode_kernel" in k["name"]]
        assert len(tpos) == 21, f"Expected 21 indexer layers, found {len(tpos)}"
        iw = 0.0
        for tp in tpos:
            st = next(
                j
                for j in range(tp - 1, max(-1, tp - 22), -1)
                if "nvjet_sm90_tss_64x8_64x16_1x1_h" in s[j]["name"]
            )
            blk = s[st : tp + 1]
            iw += (max(k["ts"] + k["dur"] for k in blk) - min(k["ts"] for k in blk)) / 1000.0
        tots.append(tw)
        idxs.append(iw)
        pcts.append(iw / tw * 100.0)

    return {
        "steps": len(steps),
        "total_ms": round(float(np.median(tots)), 3),
        "indexer_ms": round(float(np.median(idxs)), 3),
        "share_pct": round(float(np.median(pcts)), 2),
    }


def plot_fig2(results: dict, out_dir: Path, copy_to: Path | None = None):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.labelsize": 12.5,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    prefill_y = [results["prefill"][L]["share_pct"] for L in PREFIX_LABELS]
    decode_y = [results["decode"][L]["share_pct"] for L in PREFIX_LABELS]

    fig, ax = plt.subplots(figsize=(5.4, 3.4), dpi=300)
    C_BLUE = "#0072B2"
    C_ORANGE = "#D55E00"

    ax.plot(
        PREFIX_X, prefill_y, color=C_BLUE, lw=2.0, marker="s", markersize=6.8,
        markerfacecolor="white", markeredgewidth=1.8, label="Prefill"
    )
    ax.plot(
        PREFIX_X, decode_y, color=C_ORANGE, lw=2.0, linestyle="--", marker="^", markersize=7.2,
        markerfacecolor="white", markeredgewidth=1.8, label="Decoding"
    )

    for i, (xv, py, dy) in enumerate(zip(PREFIX_X, prefill_y, decode_y)):
        if py < dy:
            p_off = -16
            d_off = 9 if i < 2 else 10
        else:
            p_off = 10
            d_off = -16
        if PREFIX_LABELS[i] == "64K":
            p_off = -17
            d_off = 10
        ax.annotate(f"{py:.1f}%", (xv, py), textcoords="offset points", xytext=(0, p_off),
                    ha="center", fontsize=10.2, color=C_BLUE)
        ax.annotate(f"{dy:.1f}%", (xv, dy), textcoords="offset points", xytext=(0, d_off),
                    ha="center", fontsize=10.2, color=C_ORANGE)

    ax.set_xlabel("Cached prefix length (#tokens)")
    ax.set_ylabel("Indexer proportion (%)")
    ax.set_xticks(PREFIX_X)
    ax.set_xticklabels(PREFIX_LABELS)
    ax.set_xlim(10, 134)
    ax.set_ylim(0, 30)
    ax.set_yticks([0, 10, 20, 30])
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.7)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#CCCCCC")

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "glm_indexer_proportion.pdf"
    png_path = out_dir / "glm_indexer_proportion.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    if copy_to is not None:
        copy_to.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(copy_to, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


def main():
    default_root = Path(os.environ.get("RESULTS_ROOT", "results")) / "figure2"
    ap = argparse.ArgumentParser()
    ap.add_argument("--prof-dir", default=str(default_root / "prof_traces"))
    ap.add_argument("--decode-prof-dir", default=None)
    ap.add_argument("--prefill-prof-dir", default=None)
    ap.add_argument("--out-dir", type=Path, default=default_root / "figures")
    ap.add_argument("--copy-pdf-to", type=Path, default=None)
    args = ap.parse_args()

    decode_dir = args.decode_prof_dir or args.prof_dir
    prefill_dir = args.prefill_prof_dir or args.prof_dir

    results = {"prefill": {}, "decode": {}}
    print("| Prefix | Prefill Total (ms) | Prefill Indexer (ms) | Prefill Share | Decode Total (ms) | Decode Indexer (ms) | Decode Share |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for L in PREFIX_LABELS:
        pf = parse_prefill_2k(prefill_dir, L)
        dc = parse_decode_step(decode_dir, L)
        results["prefill"][L] = pf
        results["decode"][L] = dc
        print(
            f"| {L} | {pf['total_ms']:.2f} | {pf['indexer_ms']:.2f} | **{pf['share_pct']:.1f}%** "
            f"| {dc['total_ms']:.2f} | {dc['indexer_ms']:.2f} | **{dc['share_pct']:.1f}%** |"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "fig2_results.json").write_text(json.dumps(results, indent=2) + "\n")
    plot_fig2(results, args.out_dir, args.copy_pdf_to)


if __name__ == "__main__":
    main()
