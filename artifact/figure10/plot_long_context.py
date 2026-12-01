#!/usr/bin/env python3
"""Plot Section 9.3 long-context Weka replay progression (TTFT & decode latency).

Reads `profile_export.jsonl` for each serving method (`dsparse`, `tp`, `dpa`, `echo`, `hisparse`)
and writes:
  - `long_context_weka_glm52.{pdf,png}`: 2-panel split-X-axis (TTFT & Median ITL / TPOT)
  - `summary_table.md`: Completed turns, max context, mean TTFT/TPOT, and P50/P90 metrics.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter

try:
    import orjson as _json
    _loads = _json.loads
except ImportError:
    _loads = json.loads

METHODS = [
    ("dsparse",  "DSparse",  "#c44e3a", "o"),
    ("tp",       "TP8",      "#3c7a6b", "s"),
    ("dpa",      "DPA8",     "#2f5d8a", "^"),
    ("echo",     "ECHO",     "#b85fa8", "D"),
    ("hisparse", "HiSparse", "#8c564b", "P"),
]
SPLIT_LEFT = 55
SPLIT_RIGHT = 140
RC_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.labelsize": 9.7,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.90,
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "text.color": "#000000",
}


@dataclass(slots=True)
class MethodSeries:
    turns: np.ndarray
    isl: np.ndarray
    ttft_s: np.ndarray
    tpot_ms: np.ndarray

    @property
    def n(self) -> int:
        return int(self.turns.size)

    @property
    def max_isl_k(self) -> float:
        return float(self.isl.max()) / 1024.0


def _metric(metrics: dict[str, Any], key: str, unit: str = "") -> float:
    v = metrics.get(key)
    if v is None:
        return float("nan")
    val, src_unit = (v.get("value"), v.get("unit", "")) if isinstance(v, dict) else (v, "")
    if val is None:
        return float("nan")
    out = float(val)
    if unit == "s" and src_unit == "ms":
        return out / 1000.0
    if unit == "ms" and src_unit == "s":
        return out * 1000.0
    return out


def load_method_series(jsonl_path: Path) -> MethodSeries | None:
    """Load ordered successful profiling turns up to the first fatal error."""
    if not jsonl_path.exists():
        return None
    recs: list[tuple[int, dict[str, Any]]] = []
    with jsonl_path.open("rb") as f:
        for seq, raw in enumerate(f):
            raw = raw.strip()
            if not raw:
                continue
            rec = _loads(raw)
            meta = rec.get("metadata", {})
            if meta.get("benchmark_phase") not in (None, "profiling"):
                continue
            ts = meta.get("request_start_ns")
            recs.append((int(ts) if isinstance(ts, int) else seq, rec))
    recs.sort(key=lambda x: x[0])

    isl, ttft_s, tpot_ms = [], [], []
    for _, rec in recs:
        if rec.get("error"):
            break
        m = rec.get("metrics", {})
        cur_isl = _metric(m, "input_sequence_length")
        if np.isnan(cur_isl):
            continue
        isl.append(cur_isl)
        ttft_s.append(_metric(m, "time_to_first_token", "s"))
        tpot_ms.append(_metric(m, "inter_token_latency", "ms"))

    if not isl:
        return None
    return MethodSeries(
        turns=np.arange(1, len(isl) + 1, dtype=np.int32),
        isl=np.asarray(isl, dtype=np.float64),
        ttft_s=np.asarray(ttft_s, dtype=np.float64),
        tpot_ms=np.asarray(tpot_ms, dtype=np.float64),
    )


def _configure_log_y(
    ax: plt.Axes, values: list[np.ndarray], floor: float, lo_mult: float, hi_mult: float, candidates: list[float]
) -> None:
    ax.set_yscale("log")
    if not values:
        return
    cat = np.concatenate(values)
    cat = cat[np.isfinite(cat) & (cat > 0)]
    if not cat.size:
        return
    ymin, ymax = max(floor, float(cat.min()) * lo_mult), float(cat.max()) * hi_mult
    ax.set_ylim(ymin, ymax)
    ticks = [t for t in candidates if ymin <= t <= ymax]
    if ticks:
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
    ax.yaxis.set_minor_formatter(NullFormatter())


def _add_context_top_axis(
    ax: plt.Axes,
    tick_turns: list[int],
    isl_by_turn: np.ndarray | None,
    hide_spine: str,
    include_zero: bool = False,
) -> None:
    top = ax.twiny()
    top.set_xlim(ax.get_xlim())
    top.spines[hide_spine].set_visible(False)
    top.spines["top"].set_color("#000000")
    if isl_by_turn is None or not isl_by_turn.size:
        return
    ticks: list[int] = []
    labels: list[str] = []
    if include_zero:
        ticks.append(0)
        labels.append("0")
    for t in tick_turns:
        if 1 <= t <= isl_by_turn.size:
            ticks.append(t)
            labels.append(f"{isl_by_turn[t - 1] / 1024.0:.0f}K")
    if ticks:
        top.set_xticks(ticks)
        top.set_xticklabels(labels, fontsize=9.0, color="#000000")
        top.tick_params(axis="x", pad=2.0)


def _draw_scale_break(ax_l: plt.Axes, ax_r: plt.Axes, width_ratios: tuple[float, float]) -> None:
    avg_w = 0.5 * (width_ratios[0] + width_ratios[1])
    d_base, dy = 0.0065, 0.025
    for ax, x0, wr in ((ax_l, 1.0, width_ratios[0]), (ax_r, 0.0, width_ratios[1])):
        d = d_base * (avg_w / wr)
        kw = {"transform": ax.transAxes, "color": "#555555", "clip_on": False, "lw": 0.95}
        for y0 in (0.0, 1.0):
            ax.plot((x0 - d, x0 + d), (y0 - dy, y0 + dy), **kw)


def plot_figure(
    data: dict[str, MethodSeries],
    trace_meta: dict[str, Any] | None,
    out_dir: Path,
    methods: list[tuple[str, str, str, str]],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    total_turns = trace_meta["num_turns"] if trace_meta else max((s.n for s in data.values()), default=1)
    ref = max(data.values(), key=lambda s: s.n, default=None)
    isl_by_turn = (
        ref.isl if ref is not None
        else np.asarray([t["in"] for t in trace_meta["turns"]], dtype=np.float64) if trace_meta and "turns" in trace_meta
        else None
    )

    with plt.rc_context(RC_STYLE):
        fig = plt.figure(figsize=(9.2, 3.40))
        width_ratios = (1.22, 1.06)
        gs = GridSpec(2, 2, figure=fig, width_ratios=list(width_ratios), wspace=0.015, hspace=0.14)
        ax_ttft_l = fig.add_subplot(gs[0, 0])
        ax_ttft_r = fig.add_subplot(gs[0, 1], sharey=ax_ttft_l)
        ax_tpot_l = fig.add_subplot(gs[1, 0], sharex=ax_ttft_l)
        ax_tpot_r = fig.add_subplot(gs[1, 1], sharex=ax_ttft_r, sharey=ax_tpot_l)

        ttft_all, tpot_all, stops, handles, labels = [], [], [], [], []
        for key, label, color, marker in methods:
            s = data.get(key)
            if s is None:
                continue
            y_dec = s.tpot_ms
            vis_mask = (s.turns <= SPLIT_LEFT) | (s.turns >= SPLIT_RIGHT)
            ttft_all.append(s.ttft_s[vis_mask])
            tpot_all.append(y_dec[vis_mask])

            zones = (
                (ax_ttft_l, ax_tpot_l, s.turns <= SPLIT_LEFT, 6, True, False),
                (ax_ttft_r, ax_tpot_r, s.turns >= SPLIT_RIGHT, 6, False, True),
            )
            for ax_a, ax_b, mask, div, record_legend, offset_start in zones:
                if not np.any(mask):
                    continue
                x, ya, yb = s.turns[mask], s.ttft_s[mask], y_dec[mask]
                step = max(14 if offset_start else 1, x.size // div)
                start = max(1, step // 2) if offset_start and x.size > 2 else 0
                markevery = [i for i in range(start, x.size, step) if x[i] not in (SPLIT_LEFT, SPLIT_RIGHT)]
                kw = {"color": color, "marker": marker, "markevery": markevery, "markersize": 4.2, "lw": 1.4, "alpha": 0.94, "zorder": 3}
                (line,) = ax_a.plot(x, ya, **kw)
                ax_b.plot(x, yb, **kw)
                if record_legend:
                    handles.append(line)
                    labels.append(label)

            stop_x = int(s.turns[-1])
            stops.append((stop_x, s.max_isl_k, label, color))
            for ax in ((ax_ttft_l, ax_tpot_l) if stop_x <= SPLIT_LEFT else (ax_ttft_r, ax_tpot_r)):
                ax.axvline(stop_x, color=color, linestyle="--", lw=1.0, alpha=0.68, zorder=2)

        ax_ttft_l.set_xlim(0, SPLIT_LEFT)
        ax_ttft_r.set_xlim(SPLIT_RIGHT, total_turns + 18)
        ax_ttft_l.set_xticks([1, 10, 20, 30, 40, 50])
        ax_ttft_r.set_xticks([150, 200, 250, 315])

        for ax_l, ax_r in ((ax_ttft_l, ax_ttft_r), (ax_tpot_l, ax_tpot_r)):
            ax_l.spines["right"].set_visible(False)
            ax_r.spines["left"].set_visible(False)
            ax_r.tick_params(axis="y", which="both", left=False, labelleft=False)
            for ax in (ax_l, ax_r):
                ax.grid(True, which="major", linestyle="--", color="#d8d8d8", lw=0.65, zorder=0)
            _draw_scale_break(ax_l, ax_r, width_ratios)
        for ax in (ax_ttft_l, ax_ttft_r):
            ax.tick_params(axis="x", labelbottom=False)

        _configure_log_y(ax_ttft_l, ttft_all, 0.22, 0.78, 4.4, [0.25, 1, 5, 20, 100])
        _configure_log_y(ax_tpot_l, tpot_all, 8.0, 0.85, 1.35, [10, 20, 40, 100, 300])

        stop_turns_l = sorted(sx for sx, *_ in stops if sx <= SPLIT_LEFT)
        stop_turns_r = sorted(sx for sx, *_ in stops if sx > SPLIT_LEFT)
        _add_context_top_axis(ax_ttft_l, stop_turns_l, isl_by_turn, "right", include_zero=True)
        _add_context_top_axis(ax_ttft_r, stop_turns_r, isl_by_turn, "left")

        for stop_x, _stop_k, label, color in sorted(stops, key=lambda x: x[0]):
            (ax_ttft_l if stop_x <= SPLIT_LEFT else ax_ttft_r).annotate(
                f"{label}\n{stop_x} turns",
                xy=(stop_x, 0.95), xycoords=("data", "axes fraction"),
                color=color, fontsize=7.6, fontweight="bold", ha="center", va="top",
                multialignment="center", linespacing=1.08, zorder=5,
                bbox={"boxstyle": "round,pad=0.16,rounding_size=0.18", "fc": "#ffffff", "ec": color, "lw": 0.75, "alpha": 0.96},
            )

        ax_ttft_l.set_ylabel("TTFT (s, log)", fontsize=9.7, labelpad=4)
        ax_tpot_l.set_ylabel("TPOT (ms, log)", fontsize=9.7, labelpad=4)
        left_m, right_m = 0.072, 0.992
        mid_x = 0.5 * (left_m + right_m)
        fig.text(mid_x, 0.880, "Input context length (K tokens)", ha="center", va="bottom", fontsize=9.7, color="#000000")
        fig.supxlabel("Session turn", fontsize=9.7, color="#000000", x=mid_x, y=0.015)

        if handles:
            fig.legend(
                handles, labels, loc="upper center", ncol=len(handles),
                frameon=False, fontsize=9.0, bbox_to_anchor=(mid_x, 1.002), columnspacing=1.5, handletextpad=0.45,
            )

        fig.subplots_adjust(left=left_m, right=right_m, top=0.810, bottom=0.132)
        fig.align_ylabels([ax_ttft_l, ax_tpot_l])
        fig.savefig(out_dir / "glm_long_session.pdf", bbox_inches="tight", pad_inches=0.03)
        fig.savefig(out_dir / "glm_long_session.png", dpi=240, bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)


def build_summary(
    data: dict[str, MethodSeries],
    trace_meta: dict[str, Any] | None,
    methods: list[tuple[str, str, str, str]],
) -> str:
    total_turns = trace_meta["num_turns"] if trace_meta else max((s.n for s in data.values()), default=0)
    common_k = min((s.n for s in data.values()), default=0)
    short_id = trace_meta["short_id"] if trace_meta else "unknown"

    lines = [
        f"Trace: `{short_id}` (total turns: `{total_turns}`, common completed turns across all present methods: `1..{common_k}`)\n",
        f"| Method | Completed Turns | Max Input (K) | Common 1..{common_k} Mean TTFT (s) | Common 1..{common_k} P90 TPOT (ms) | Full Mean TTFT (s) | Full Mean TPOT (ms) | Full P50 / P90 TPOT (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for key, label, _, _ in methods:
        s = data.get(key)
        if s is None:
            lines.append(f"| {label} | - | - | - | - | - | - | - |")
            continue
        p50_tpot, p90_tpot = np.nanpercentile(s.tpot_ms, [50, 90])
        common_p90_tpot = float(np.nanpercentile(s.tpot_ms[:common_k], 90))
        lines.append(
            f"| {label} | {s.n} / {total_turns} | {s.max_isl_k:.1f} | "
            f"{float(np.nanmean(s.ttft_s[:common_k])):.2f} | {common_p90_tpot:.2f} | "
            f"{float(np.nanmean(s.ttft_s)):.2f} | {float(np.nanmean(s.tpot_ms)):.2f} | "
            f"{p50_tpot:.2f} / {p90_tpot:.2f} |"
        )
    return "\n".join(lines)


def main() -> None:
    default_root = Path(os.environ.get("RESULTS_ROOT", "results")) / "figure10"
    default_meta = Path(os.environ.get("DATA_ROOT", "data")) / "weka_long_context" / "debc7f69e2c2_meta.json"
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=default_root / "results")
    ap.add_argument("--out-dir", type=Path, default=default_root / "figures")
    ap.add_argument("--trace-meta", type=Path, default=default_meta)
    ap.add_argument("--exclude-hisparse", action="store_true", help="Exclude HiSparse from the figure and summary table.")
    args = ap.parse_args()

    methods = [m for m in METHODS if not (args.exclude_hisparse and m[0] == "hisparse")]
    trace_meta = _loads(args.trace_meta.read_bytes()) if args.trace_meta.exists() else None
    data = {k: s for k, _, _, _ in methods if (s := load_method_series(args.results_dir / k / "profile_export.jsonl")) is not None}
    if not data:
        print(f"No profile_export.jsonl found under {args.results_dir}")
        return

    summary = build_summary(data, trace_meta, methods)
    print(summary)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary_table.md").write_text(summary + "\n")
    plot_figure(data, trace_meta, args.out_dir, methods)
    print(f"\nSaved figure and summary to {args.out_dir}")


if __name__ == "__main__":
    main()
