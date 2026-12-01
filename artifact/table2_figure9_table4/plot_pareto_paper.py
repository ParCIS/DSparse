#!/usr/bin/env python3
"""Publication-quality Throughput vs. P90 E2E Interactivity Pareto plot
for GLM-5.2-AWQ-INT4 on SemiAnalysis AgentX (Weka traces, 8xH100).

Follows official SemiAnalysis AgentX / InferenceX metrics:
- X-axis (default `e2e_p90`): P90 E2E Normalized Interactivity
          = `e2e_normalized_interactivity_p90` = 1 / P90(request_latency_s / OSL)
  (optional `fr_itl_p90`: Pure-decode P90 Interactivity
          = 1000 / full_response_inter_token_latency["p90"])
- Y-axis: Total Token Throughput per GPU (`total_token_throughput / num_gpus`, K tok/s/GPU)
          or Output Token Throughput per GPU (`output_token_throughput / num_gpus`, tok/s/GPU)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedFormatter, FixedLocator


# Visual specification matching paper Figure 9 palette + harmonious ochre for HiSparse
METHOD_STYLES: dict[str, dict[str, Any]] = {
    "dsparse": {
        "label": "DSparse",
        "color": "#cc503e",
        "ls": "-",
        "marker": "o",
        "ms_scale": 1.00,
        "zorder": 7,
    },
    "dpa_hicache": {
        "label": "DPA8 + HiCache",
        "color": "#276b9b",
        "ls": "-",
        "marker": "^",
        "ms_scale": 1.06,
        "zorder": 6,
    },
    "dpa": {
        "label": "DPA8",
        "color": "#276b9b",
        "ls": (0, (3.2, 1.6)),
        "marker": "v",
        "ms_scale": 1.10,
        "zorder": 5,
    },
    "tp_hicache": {
        "label": "TP8 + HiCache",
        "color": "#3b8572",
        "ls": "-",
        "marker": "s",
        "ms_scale": 0.90,
        "zorder": 4,
    },
    "tp": {
        "label": "TP8",
        "color": "#3b8572",
        "ls": (0, (3.2, 1.6)),
        "marker": "D",
        "ms_scale": 1.00,
        "zorder": 3,
    },
    "echo": {
        "label": "ECHO",
        "color": "#9470ac",
        "ls": (0, (3.2, 1.6)),
        "marker": "P",
        "ms_scale": 1.06,
        "zorder": 5,
    },
    "hisparse": {
        "label": "HiSparse",
        "color": "#cf8523",
        "ls": (0, (3.5, 1.4, 1.0, 1.4)),
        "marker": "X",
        "ms_scale": 1.04,
        "zorder": 4,
    },
}

LEGEND_ROW1 = ["dsparse", "dpa_hicache", "dpa"]
LEGEND_ROW2 = ["tp_hicache", "tp", "hisparse", "echo"]

# Progressive marker diameters (pt) for C in {1, 4, 8, 16, 32}
# Harmonious visual scale: ~1.4x-1.55x area growth per step (4.6x total area C1->C32)
CONCURRENCY_MS: dict[int, float] = {
    1: 4.0,
    4: 5.0,
    8: 6.1,
    16: 7.3,
    32: 8.6,
}


def _get(d: dict[str, Any], key: str, stat: str = "avg") -> float | None:
    v = d.get(key)
    if v is None:
        return None
    if isinstance(v, dict):
        return v.get(stat)
    return float(v)


def load_results(
    results_dir: Path,
    concurrencies: list[int],
    num_gpus: int = 8,
    x_metric: str = "e2e_p90",
    y_metric: str = "total",
    exclude: set[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    excluded = exclude or set()
    rows: dict[str, list[dict[str, Any]]] = {}
    for method in METHOD_STYLES:
        if method in excluded:
            continue
        m_rows = []
        for c in concurrencies:
            run_dir = results_dir / method / f"c{c}"
            summary_path = run_dir / "profile_export_aiperf.json"
            if not summary_path.exists():
                continue
            d = json.loads(summary_path.read_text())
            if x_metric == "fr_itl_p90":
                fr_itl_p90 = _get(d, "full_response_inter_token_latency", stat="p90")
                p90_inter = (1000.0 / fr_itl_p90) if (fr_itl_p90 is not None and fr_itl_p90 > 0) else None
            else:
                p90_inter = _get(d, "e2e_normalized_interactivity_p90")
            if y_metric == "total":
                raw_tput = _get(d, "total_token_throughput")
                # Express total throughput per GPU in K tok/s/GPU (1K = 1,000 for rate)
                tput_gpu = (raw_tput / num_gpus / 1000.0) if raw_tput is not None else None
            else:
                raw_tput = _get(d, "output_token_throughput")
                tput_gpu = (raw_tput / num_gpus) if raw_tput is not None else None
            err = _get(d, "request_error_rate") or 0.0
            if tput_gpu is not None and p90_inter is not None:
                m_rows.append({
                    "concurrency": c,
                    "tput_gpu": tput_gpu,
                    "inter": p90_inter,
                    "error_rate": err,
                })
        if m_rows:
            rows[method] = m_rows
    return rows


def _draw_series(
    ax: plt.Axes,
    rows: dict[str, list[dict[str, Any]]],
    lw: float = 1.20,
    ms_factor: float = 1.0,
    mew: float = 0.50,
) -> None:
    """Plot lines and progressively sized markers on `ax`."""
    for method, style in METHOD_STYLES.items():
        pts = rows.get(method, [])
        if not pts:
            continue
        xs = [p["inter"] for p in pts]
        ys = [p["tput_gpu"] for p in pts]
        ax.plot(
            xs,
            ys,
            color=style["color"],
            linestyle=style["ls"],
            linewidth=lw,
            zorder=style["zorder"],
            solid_capstyle="round",
        )
        for p in pts:
            c = p["concurrency"]
            base_ms = CONCURRENCY_MS.get(c, 5.0)
            ms = base_ms * style["ms_scale"] * ms_factor
            ax.plot(
                p["inter"],
                p["tput_gpu"],
                marker=style["marker"],
                markersize=ms,
                markerfacecolor=style["color"],
                markeredgecolor="white",
                markeredgewidth=mew,
                linestyle="None",
                zorder=style["zorder"] + 0.5,
            )


def plot_pareto_paper(
    rows: dict[str, list[dict[str, Any]]],
    concurrencies: list[int],
    out_pdf: Path,
    out_png: Path | None = None,
    x_metric: str = "e2e_p90",
    y_metric: str = "total",
    zoom: str = "auto",
    zoom_scale: str = "linear",
    model: str = "glm52",
) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.8,
        "axes.labelsize": 9.8,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "axes.linewidth": 0.85,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.4,
        "ytick.major.size": 3.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    # Balanced landscape figure (~1.45 aspect ratio, matching paper wide figures)
    fig = plt.figure(figsize=(5.15, 3.35), dpi=300)
    ax = fig.add_axes([0.115, 0.205, 0.855, 0.640])

    show_zoom = True if zoom == "auto" else (zoom == "on")
    resolved_zoom_scale = (
        ("linear" if x_metric == "fr_itl_p90" else "linear")
        if zoom_scale == "auto"
        else zoom_scale
    )

    if x_metric == "fr_itl_p90":
        x_lim = (-1.0, 65.0)
        x_ticks = [0, 10, 20, 30, 40, 50, 60]
        x_label = "P90 interactivity (tok/s/user)"
        zoom_x0, zoom_x1 = -0.5, 20.5
        zoom_rect_x0 = -0.5
        zoom_xticks = [0, 5, 10, 15, 20]
        zoom_xticklabels = ["0", "5", "10", "15", "20"]
    else:
        x_lim = (-0.8, 41.5)
        x_ticks = [0, 10, 20, 30, 40]
        x_label = "P90 E2E interactivity (tok/s/user)"
        # Identical zoom window across GLM-5.2 and DeepSeek-V3.2 for side-by-side symmetry
        zoom_x0, zoom_x1 = -0.07, 1.65
        zoom_rect_x0 = -0.42
        zoom_xticks = [0.0, 0.5, 1.0, 1.5]
        zoom_xticklabels = ["0", "0.5", "1.0", "1.5"]

    if y_metric == "total":
        y_lim = (0.0, 5.1)
        y_ticks = [0, 1, 2, 3, 4, 5]
        y_label = "Total throughput (K tok/s/GPU)"
        zoom_y0, zoom_y1 = 0.20, 1.32
        zoom_yticks = [0.4, 0.6, 0.8, 1.0, 1.2]
        zoom_box = [0.57, 0.495, 0.42, 0.460] if x_metric == "fr_itl_p90" else [0.605, 0.545, 0.385, 0.415]
    else:
        y_lim = (0.0, 54.0)
        y_ticks = [0, 10, 20, 30, 40, 50]
        y_label = "Output throughput (tok/s/GPU)"
        zoom_y0, zoom_y1 = 2.0, 25.8
        zoom_yticks = [5, 10, 15, 20, 25]
        zoom_box = [0.57, 0.500, 0.42, 0.455] if x_metric == "fr_itl_p90" else [0.605, 0.535, 0.385, 0.425]

    if show_zoom:
        # Shaded zoom highlight box on main plot
        zoom_rect = Rectangle(
            (zoom_rect_x0, zoom_y0),
            zoom_x1 - zoom_rect_x0,
            zoom_y1 - zoom_y0,
            facecolor="#dde3ea",
            alpha=0.55,
            edgecolor="#9aa6b5",
            linestyle=":",
            linewidth=1.0,
            zorder=1,
        )
        ax.add_patch(zoom_rect)

    # Plot curves & markers on main axes
    _draw_series(ax, rows, lw=1.45, ms_factor=1.0, mew=0.55)

    # Main axes formatting
    ax.set_xlim(*x_lim)
    ax.set_ylim(*y_lim)
    ax.set_xticks(x_ticks)
    ax.set_yticks(y_ticks)
    ax.yaxis.grid(True, linestyle="-", linewidth=0.60, color="#e6e8ec", zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel(x_label, labelpad=4.5)
    ax.set_ylabel(y_label, labelpad=5.5)

    if show_zoom:
        # Upper-right Zoom inset positioned cleanly in empty upper-right quadrant
        ax_zoom = ax.inset_axes(zoom_box)
        ax_zoom.set_facecolor("white")
        _draw_series(ax_zoom, rows, lw=1.35, ms_factor=1.0, mew=0.55)

        if resolved_zoom_scale == "log":
            ax_zoom.set_xscale("log")
            if x_metric == "fr_itl_p90":
                ax_zoom.set_xlim(0.85, 14.0)
                ax_zoom.xaxis.set_major_locator(FixedLocator([1.0, 2.0, 5.0, 10.0]))
                ax_zoom.xaxis.set_major_formatter(FixedFormatter(["1", "2", "5", "10"]))
            elif model == "dsv32":
                ax_zoom.set_xlim(0.16, 4.2)
                ax_zoom.xaxis.set_major_locator(FixedLocator([0.2, 0.5, 1.0, 3.0]))
                ax_zoom.xaxis.set_major_formatter(FixedFormatter(["0.2", "0.5", "1", "3"]))
            else:
                ax_zoom.set_xlim(0.09, 7.5)
                ax_zoom.xaxis.set_major_locator(FixedLocator([0.1, 0.5, 1.0, 5.0]))
                ax_zoom.xaxis.set_major_formatter(FixedFormatter(["0.1", "0.5", "1", "5"]))
            ax_zoom.xaxis.set_minor_locator(FixedLocator([]))
            zoom_title = "Zoom (log x)"
        else:
            ax_zoom.set_xlim(zoom_x0, zoom_x1)
            ax_zoom.xaxis.set_major_locator(FixedLocator(zoom_xticks))
            ax_zoom.xaxis.set_major_formatter(FixedFormatter(zoom_xticklabels))
            zoom_title = "Zoom"

        ax_zoom.set_ylim(zoom_y0, zoom_y1)
        ax_zoom.set_yticks(zoom_yticks)
        ax_zoom.tick_params(axis="both", labelsize=7.4, length=2.5, width=0.70, pad=2.2)
        ax_zoom.spines["left"].set_linewidth(0.75)
        ax_zoom.spines["bottom"].set_linewidth(0.75)
        ax_zoom.spines["top"].set_visible(False)
        ax_zoom.spines["right"].set_visible(False)
        ax_zoom.yaxis.grid(True, linestyle="-", linewidth=0.50, color="#e6e8ec", zorder=0)
        ax_zoom.set_axisbelow(True)
        ax_zoom.set_title(zoom_title, fontsize=8.4, pad=3.0)

    # Two-row balanced top legend (filtered to present methods)
    def _make_handles(keys: list[str]) -> list[Line2D]:
        out = []
        for k in keys:
            if k not in rows:
                continue
            st = METHOD_STYLES[k]
            out.append(
                Line2D(
                    [0], [0],
                    color=st["color"],
                    linestyle=st["ls"],
                    linewidth=1.45,
                    marker=st["marker"],
                    markersize=5.8 * st["ms_scale"],
                    markerfacecolor=st["color"],
                    markeredgecolor="white",
                    markeredgewidth=0.50,
                    label=st["label"],
                )
            )
        return out

    row1_handles = _make_handles(LEGEND_ROW1)
    row2_handles = _make_handles(LEGEND_ROW2)
    if len(row1_handles) == 3 and len(row2_handles) == 3:
        # Clean symmetric 2x3 grid matching Figure 9
        grid_handles = [
            row1_handles[0], row2_handles[0],
            row1_handles[1], row2_handles[1],
            row1_handles[2], row2_handles[2],
        ]
        fig.legend(
            handles=grid_handles,
            loc="upper center",
            bbox_to_anchor=(0.54, 0.992),
            ncol=3,
            frameon=False,
            fontsize=8.6,
            handlelength=2.80,
            handletextpad=0.42,
            columnspacing=1.25,
            labelspacing=0.45,
            borderaxespad=0.0,
        )
    else:
        fig.legend(
            handles=row1_handles,
            loc="upper center",
            bbox_to_anchor=(0.54, 0.992),
            ncol=len(row1_handles),
            frameon=False,
            fontsize=8.5,
            handlelength=2.80,
            handletextpad=0.40,
            columnspacing=1.25,
            borderaxespad=0.0,
        )
        fig.legend(
            handles=row2_handles,
            loc="upper center",
            bbox_to_anchor=(0.54, 0.930),
            ncol=len(row2_handles),
            frameon=False,
            fontsize=8.5,
            handlelength=2.80,
            handletextpad=0.40,
            columnspacing=1.05,
            borderaxespad=0.0,
        )

    # Bottom concurrency marker-size legend: "C:  • 1  • 4  • 8  • 16  • 32"
    c_handles: list[Line2D] = [
        Line2D([0], [0], linestyle="None", marker="", label="C:")
    ]
    for c in concurrencies:
        c_handles.append(
            Line2D(
                [0], [0],
                linestyle="None",
                marker="o",
                markersize=CONCURRENCY_MS.get(c, 5.5),
                markerfacecolor="#7b8087",
                markeredgecolor="white",
                markeredgewidth=0.45,
                label=str(c),
            )
        )
    fig.legend(
        handles=c_handles,
        loc="lower center",
        bbox_to_anchor=(0.54, 0.012),
        ncol=len(c_handles),
        frameon=False,
        fontsize=8.6,
        handlelength=0.95,
        handletextpad=0.45,
        columnspacing=0.95,
        borderaxespad=0.0,
    )

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04)
    if out_png is not None:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {out_pdf}" + (f" and {out_png}" if out_png else ""))


ALL_METHODS_ORDER = [
    "dsparse",
    "dpa_hicache",
    "dpa",
    "tp_hicache",
    "tp",
    "hisparse",
    "echo",
]

MODEL_TITLES: dict[str, str] = {
    "glm52": "GLM-5.2",
    "dsv32": "DeepSeek-V3.2",
}


def plot_pareto_combined(
    model_rows: list[tuple[str, dict[str, list[dict[str, Any]]]]],
    concurrencies: list[int],
    out_pdf: Path,
    out_png: Path | None = None,
    x_metric: str = "e2e_p90",
    y_metric: str = "total",
    zoom: str = "auto",
    zoom_scale: str = "linear",
) -> None:
    """Side-by-side 1x2 publication figure combining GLM-5.2 and DeepSeek-V3.2."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.1,
        "axes.labelsize": 9.8,
        "xtick.labelsize": 9.1,
        "ytick.labelsize": 9.1,
        "axes.linewidth": 0.90,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(9.5, 3.12), dpi=300)
    panel_boxes = [
        [0.062, 0.248, 0.428, 0.565],
        [0.550, 0.248, 0.428, 0.565],
    ]

    show_zoom = True if zoom == "auto" else (zoom == "on")
    if x_metric == "fr_itl_p90":
        x_lim = (-1.0, 65.0)
        x_ticks = [0, 10, 20, 30, 40, 50, 60]
        x_label = "P90 interactivity (tok/s/user)"
        zoom_x0, zoom_x1 = -0.5, 20.5
        zoom_rect_x0 = -0.5
        zoom_xticks = [0.0, 5.0, 10.0, 15.0, 20.0]
        zoom_xticklabels = ["0", "5", "10", "15", "20"]
    else:
        x_lim = (-0.8, 41.5)
        x_ticks = [0, 10, 20, 30, 40]
        x_label = "P90 E2E interactivity (tok/s/user)"
        zoom_x0, zoom_x1 = -0.07, 1.65
        zoom_rect_x0 = -0.42
        zoom_xticks = [0.0, 0.5, 1.0, 1.5]
        zoom_xticklabels = ["0", "0.5", "1.0", "1.5"]

    if y_metric == "total":
        y_lim = (0.0, 5.1)
        y_ticks = [0, 1, 2, 3, 4, 5]
        y_label = "Total throughput (K tok/s/GPU)"
        zoom_y0, zoom_y1 = 0.20, 1.32
        zoom_yticks = [0.4, 0.6, 0.8, 1.0, 1.2]
    else:
        y_lim = (0.0, 54.0)
        y_ticks = [0, 10, 20, 30, 40, 50]
        y_label = "Output throughput (tok/s/GPU)"
        zoom_y0, zoom_y1 = 2.0, 25.8
        zoom_yticks = [5, 10, 15, 20, 25]

    zoom_box = [0.57, 0.505, 0.42, 0.455] if x_metric == "fr_itl_p90" else [0.605, 0.530, 0.385, 0.440]
    sub_labels = ["(a)", "(b)"]

    present_methods: set[str] = set()
    for idx, ((model_key, rows), box) in enumerate(zip(model_rows, panel_boxes)):
        present_methods.update(rows.keys())
        ax = fig.add_axes(box)

        if show_zoom:
            zoom_rect = Rectangle(
                (zoom_rect_x0, zoom_y0),
                zoom_x1 - zoom_rect_x0,
                zoom_y1 - zoom_y0,
                facecolor="#dde3ea",
                alpha=0.55,
                edgecolor="#9aa6b5",
                linestyle=":",
                linewidth=1.0,
                zorder=1,
            )
            ax.add_patch(zoom_rect)

        _draw_series(ax, rows, lw=1.45, ms_factor=1.0, mew=0.55)

        ax.set_xlim(*x_lim)
        ax.set_ylim(*y_lim)
        ax.set_xticks(x_ticks)
        ax.set_yticks(y_ticks)
        ax.yaxis.grid(True, linestyle="-", linewidth=0.60, color="#e6e8ec", zorder=0)
        ax.set_axisbelow(True)
        ax.set_xlabel(x_label, labelpad=4.5)
        if idx == 0:
            ax.set_ylabel(y_label, labelpad=5.0)

        if show_zoom:
            ax_zoom = ax.inset_axes(zoom_box)
            ax_zoom.set_facecolor("white")
            _draw_series(ax_zoom, rows, lw=1.35, ms_factor=1.0, mew=0.55)
            if zoom_scale == "log":
                ax_zoom.set_xscale("log")
                ax_zoom.set_xlim(0.09, 2.0)
                ax_zoom.xaxis.set_major_locator(FixedLocator([0.1, 0.5, 1.0]))
                ax_zoom.xaxis.set_major_formatter(FixedFormatter(["0.1", "0.5", "1"]))
                ax_zoom.xaxis.set_minor_locator(FixedLocator([]))
                z_title = "Zoom (log x)"
            else:
                ax_zoom.set_xlim(zoom_x0, zoom_x1)
                ax_zoom.xaxis.set_major_locator(FixedLocator(zoom_xticks))
                ax_zoom.xaxis.set_major_formatter(FixedFormatter(zoom_xticklabels))
                z_title = "Zoom"
            ax_zoom.set_ylim(zoom_y0, zoom_y1)
            ax_zoom.set_yticks(zoom_yticks)
            ax_zoom.tick_params(axis="both", labelsize=7.6, length=2.5, width=0.70, pad=2.2)
            ax_zoom.spines["left"].set_linewidth(0.75)
            ax_zoom.spines["bottom"].set_linewidth(0.75)
            ax_zoom.spines["top"].set_visible(False)
            ax_zoom.spines["right"].set_visible(False)
            ax_zoom.yaxis.grid(True, linestyle="-", linewidth=0.50, color="#e6e8ec", zorder=0)
            ax_zoom.set_axisbelow(True)
            ax_zoom.set_title(z_title, fontsize=8.6, pad=3.0)

        panel_title = f"{sub_labels[idx]} {MODEL_TITLES.get(model_key, model_key)}"
        fig.text(
            box[0] + box[2] / 2.0,
            0.022,
            panel_title,
            ha="center",
            va="bottom",
            fontsize=9.8,
        )

    # Unified single-row top legend for all 7 methods
    method_handles: list[Line2D] = []
    for k in ALL_METHODS_ORDER:
        if k not in present_methods:
            continue
        st = METHOD_STYLES[k]
        method_handles.append(
            Line2D(
                [0], [0],
                color=st["color"],
                linestyle=st["ls"],
                linewidth=1.50,
                marker=st["marker"],
                markersize=6.0 * st["ms_scale"],
                markerfacecolor=st["color"],
                markeredgecolor="white",
                markeredgewidth=0.50,
                label=st["label"],
            )
        )
    fig.legend(
        handles=method_handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.996),
        ncol=len(method_handles),
        frameon=False,
        fontsize=9.1,
        handlelength=3.10,
        handletextpad=0.42,
        columnspacing=1.05,
        borderaxespad=0.0,
    )

    # Compact second header row for concurrency marker sizes
    c_handles: list[Line2D] = [
        Line2D([0], [0], linestyle="None", marker="", label="Concurrency C:")
    ]
    for c in concurrencies:
        c_handles.append(
            Line2D(
                [0], [0],
                linestyle="None",
                marker="o",
                markersize=CONCURRENCY_MS.get(c, 5.5),
                markerfacecolor="#7b8087",
                markeredgecolor="white",
                markeredgewidth=0.45,
                label=str(c),
            )
        )
    fig.legend(
        handles=c_handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.910),
        ncol=len(c_handles),
        frameon=False,
        fontsize=9.0,
        handlelength=0.95,
        handletextpad=0.45,
        columnspacing=1.05,
        borderaxespad=0.0,
    )

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04)
    if out_png is not None:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {out_pdf}" + (f" and {out_png}" if out_png else ""))


def main() -> None:
    default_base = Path(os.environ.get("RESULTS_ROOT", "results")) / "table2_figure9_table4"
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["glm52", "dsv32", "combined"], default="combined")
    ap.add_argument("--models", choices=["glm52", "dsv32"], nargs=2, default=["glm52", "dsv32"])
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument("--glm52-dir", type=Path, default=default_base / "glm52")
    ap.add_argument("--dsv32-dir", type=Path, default=default_base / "dsv32")
    ap.add_argument("--out-pdf", type=Path, default=None)
    ap.add_argument("--out-png", type=Path, default=None)
    ap.add_argument("--x-metric", choices=["e2e_p90", "fr_itl_p90"], default="e2e_p90")
    ap.add_argument("--y-metric", choices=["total", "output"], default="total")
    ap.add_argument("--zoom", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--zoom-scale", choices=["auto", "log", "linear"], default="linear")
    ap.add_argument("--exclude", type=str, nargs="*", default=[])
    ap.add_argument("--concurrencies", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    ap.add_argument("--num-gpus", type=int, default=8)
    args = ap.parse_args()

    if args.model == "combined":
        dir_map = {"glm52": args.glm52_dir, "dsv32": args.dsv32_dir}
        model_rows = []
        for m in args.models:
            rdir = dir_map[m]
            rows = load_results(
                rdir,
                args.concurrencies,
                num_gpus=args.num_gpus,
                x_metric=args.x_metric,
                y_metric=args.y_metric,
                exclude=set(args.exclude or []),
            )
            if not rows:
                raise SystemExit(f"No results found under {rdir}")
            model_rows.append((m, rows))
        out_dir = default_base / "figures"
        out_pdf = args.out_pdf or (out_dir / "agentx_pareto.pdf")
        out_png = args.out_png or (out_dir / "agentx_pareto.png")
        plot_pareto_combined(
            model_rows,
            args.concurrencies,
            out_pdf,
            out_png,
            x_metric=args.x_metric,
            y_metric=args.y_metric,
            zoom=args.zoom,
            zoom_scale=args.zoom_scale,
        )
        return

    default_rdir = args.glm52_dir if args.model == "glm52" else args.dsv32_dir
    results_dir = args.results_dir or default_rdir
    out_dir = default_base / "figures"
    out_pdf = args.out_pdf or (out_dir / f"agentx_pareto_{args.model}.pdf")
    out_png = args.out_png or (out_dir / f"agentx_pareto_{args.model}.png")

    rows = load_results(
        results_dir,
        args.concurrencies,
        num_gpus=args.num_gpus,
        x_metric=args.x_metric,
        y_metric=args.y_metric,
        exclude=set(args.exclude or []),
    )
    if not rows:
        raise SystemExit(f"No results found under {results_dir}")
    plot_pareto_paper(
        rows,
        args.concurrencies,
        out_pdf,
        out_png,
        x_metric=args.x_metric,
        y_metric=args.y_metric,
        zoom=args.zoom,
        zoom_scale=args.zoom_scale,
        model=args.model,
    )


if __name__ == "__main__":
    main()
