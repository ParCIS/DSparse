#!/usr/bin/env python3
"""Export Table 2 (executable KV capacity) and Table 4 (C=32 speedups & KV hit rates)."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

METHODS = [
    ("tp",          "TP8",            False, False),
    ("dpa",         "DPA8",           False, False),
    ("tp_hicache",  "TP8 + HiCache",  False, False),
    ("dpa_hicache", "DPA8 + HiCache", False, False),
    ("hisparse",    "HiSparse",       False, True),
    ("echo",        "ECHO",           False, False),
    ("dsparse",     "DSparse",        True,  True),
]

HISPARSE_H2D_RATIO = {"glm52": 2, "dsv32": 3}


def _fmt_tokens(n: int | None) -> str:
    if n is None:
        return "-"
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.2f}M"
    return f"{round(n / 1024.0):.0f}K"


def _find_server_log(results_dir: Path, method: str) -> Path | None:
    candidates = [
        results_dir / method / "sglang_server.log",
        results_dir / method / "c1" / "sglang_server.log",
        results_dir / method / "c32" / "sglang_server.log",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _parse_kv_capacity(results_dir: Path, model_tag: str, method: str) -> tuple[int | None, int | None]:
    """Parse measured per-rank and total executable KV capacity (tokens) from server logs."""
    log_path = _find_server_log(results_dir, method)
    if log_path is None:
        return None, None
    text = log_path.read_text(errors="replace")

    if method == "dsparse":
        m = re.search(r"max_total_tokens=(\d+)", text)
        if not m:
            m = re.search(r"dsa_cache_host_tokens=(\d+)", text)
        toks = int(m.group(1)) if m else None
        return toks, toks

    if method == "echo":
        m = re.search(r"NSA Host KV Cache is allocated\.\s*#tokens:\s*(\d+)", text)
        if not m:
            m = re.search(r"max_total_tokens=(\d+)", text)
        per_rank = int(m.group(1)) if m else None
        return per_rank, (per_rank * 8 if per_rank is not None else None)

    m = re.search(r"KV Cache is allocated\..*?#tokens:\s*(\d+)", text)
    per_rank = int(m.group(1)) if m else None
    if per_rank is None:
        return None, None

    if method in ("tp", "tp_hicache"):
        return per_rank, per_rank
    if method in ("dpa", "dpa_hicache"):
        return per_rank, per_rank * 8
    if method == "hisparse":
        ratio = HISPARSE_H2D_RATIO.get(model_tag, 2)
        m_cfg = re.search(r'"host_to_device_ratio"\s*:\s*(\d+)', text)
        if m_cfg:
            ratio = int(m_cfg.group(1))
        return per_rank, per_rank * ratio * 8
    return per_rank, per_rank


def export_table2(glm52_dir: Path, dsv32_dir: Path, out_path: Path) -> str:
    lines = [
        "# Table 2 (§3.3): Executable KV Capacity and Bounded HBM Footprint",
        "",
        "| Method | GLM-5.2 Per-rank | GLM-5.2 Total | DeepSeek-V3.2 Per-rank | DeepSeek-V3.2 Total | Bounded Prefill | Bounded Decode |",
        "| :--- | ---: | ---: | ---: | ---: | :---: | :---: |",
    ]
    for mkey, label, bp, bd in METHODS:
        g_per, g_tot = _parse_kv_capacity(glm52_dir, "glm52", mkey)
        d_per, d_tot = _parse_kv_capacity(dsv32_dir, "dsv32", mkey)
        lines.append(
            f"| {label} | {_fmt_tokens(g_per)} | {_fmt_tokens(g_tot)} | "
            f"{_fmt_tokens(d_per)} | {_fmt_tokens(d_tot)} | "
            f"{'Yes' if bp else 'No'} | {'Yes' if bd else 'No'} |"
        )
    text = "\n".join(lines) + "\n"
    out_path.write_text(text)
    return text


def _load_c32_metrics(results_dir: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for mkey, _, _, _ in METHODS:
        p = results_dir / mkey / "c32" / "profile_export_aiperf.json"
        if not p.exists():
            continue
        d: dict[str, Any] = json.loads(p.read_text())
        tput = d.get("total_token_throughput", {}).get("avg")
        inter = d.get("e2e_normalized_interactivity_p90", {}).get("avg")
        hit_d = d.get("overall_usage_prompt_cache_read_pct") or d.get("prompt_cache_hit_rate") or {}
        hit = hit_d.get("avg") if isinstance(hit_d, dict) else hit_d
        if tput is not None and inter is not None:
            out[mkey] = {"tput": float(tput), "inter": float(inter), "hit": float(hit or 0.0)}
    return out


def export_table4(glm52_dir: Path, dsv32_dir: Path, out_path: Path) -> str:
    g = _load_c32_metrics(glm52_dir)
    d = _load_c32_metrics(dsv32_dir)

    def _cell(metrics: dict[str, dict[str, float]], mkey: str) -> tuple[str, str, str]:
        if mkey not in metrics or "dsparse" not in metrics:
            return "-", "-", "-"
        base = metrics[mkey]
        ds = metrics["dsparse"]
        return (
            f"{ds['tput'] / base['tput']:.2f}x",
            f"{ds['inter'] / base['inter']:.2f}x",
            f"{round(base['hit']):d}%",
        )

    lines = [
        "# Table 4 (§9.2): DSparse Speedups and KV-Cache Hit Rates at C=32",
        "",
        "| Method | GLM-5.2 Tput | GLM-5.2 Inter | GLM-5.2 Hit | DeepSeek-V3.2 Tput | DeepSeek-V3.2 Inter | DeepSeek-V3.2 Hit |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mkey, label, _, _ in METHODS:
        gt, gi, gh = _cell(g, mkey)
        dt, di, dh = _cell(d, mkey)
        lines.append(f"| {label} | {gt} | {gi} | {gh} | {dt} | {di} | {dh} |")
    text = "\n".join(lines) + "\n"
    out_path.write_text(text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glm52-dir", type=Path, required=True)
    ap.add_argument("--dsv32-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t2 = export_table2(args.glm52_dir, args.dsv32_dir, args.out_dir / "table2_kv_capacity.md")
    t4 = export_table4(args.glm52_dir, args.dsv32_dir, args.out_dir / "table4_speedup_c32.md")
    print(t2)
    print(t4)
    print(f"Saved Table 2 and Table 4 under {args.out_dir}")


if __name__ == "__main__":
    main()
