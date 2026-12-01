#!/usr/bin/env python3
"""Compute Table 1 workload statistics for SemiAnalysis AgentX Weka traces."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
import orjson


def _proc_line(raw: bytes):
    row = orjson.loads(raw)
    all_reqs = []
    for r in row.get("requests", []):
        if r.get("type") == "subagent":
            all_reqs.extend(r.get("requests", []))
        else:
            all_reqs.append(r)
    if not all_reqs:
        return None

    seen: set[int] = set()
    inps, exts, outs = [], [], []
    tot_in = tot_cached = 0
    for r in all_reqs:
        in_t = int(r["in"])
        out_t = int(r["out"])
        h = 1469598103934665603
        matched = 0
        for idx, bid in enumerate(r.get("hash_ids", [])):
            h = ((h ^ bid) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
            if h in seen:
                matched = idx + 1
            else:
                seen.add(h)
        cached = min(in_t, matched * 64)
        inps.append(in_t)
        exts.append(max(0, in_t - cached))
        outs.append(out_t)
        tot_in += in_t
        tot_cached += cached

    return (
        len(all_reqs),
        all_reqs[0]["in"],
        all_reqs[-1]["in"] + all_reqs[-1]["out"],
        max(r["in"] + r["out"] for r in all_reqs),
        inps,
        exts,
        outs,
        tot_in,
        tot_cached,
    )


def _fmt_row(name: str, vals: list[float], is_tokens: bool = True) -> str:
    arr = np.asarray(vals, dtype=np.float64)
    qs = [arr.mean(), np.percentile(arr, 50), np.percentile(arr, 90), np.percentile(arr, 99), arr.max()]
    cells = []
    for i, v in enumerate(qs):
        if not is_tokens:
            cells.append(f"{v:.1f}" if i == 0 else f"{int(round(v)):,}")
        elif v >= 1024:
            cells.append(f"{v / 1024.0:.1f}K")
        else:
            cells.append(f"{int(round(v))}")
    return f"| {name:<24} | " + " | ".join(f"{c:>7}" for c in cells) + " |"


def main() -> None:
    default_input = Path(
        os.environ.get("WEKA_TRACES_JSONL", "data/cc-traces-weka-062126/traces.jsonl")
    )
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input",
        type=Path,
        default=default_input,
        help="Path to traces.jsonl or directory of per-session *.json files",
    )
    ap.add_argument("--out", type=Path, default=None, help="Optional Markdown output path")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    if args.input.is_dir():
        raw_lines = [p.read_bytes() for p in sorted(args.input.glob("*.json"))]
    else:
        raw_lines = args.input.read_bytes().splitlines()

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        results = [r for r in ex.map(_proc_line, raw_lines, chunksize=4) if r is not None]

    turns, starts, finals, peaks, inps, exts, outs = [], [], [], [], [], [], []
    tot_in = tot_cached = 0
    for t, s, fn, pk, ip, ex_l, ou, ti, tc in results:
        turns.append(t)
        starts.append(s)
        finals.append(fn)
        peaks.append(pk)
        inps.extend(ip)
        exts.extend(ex_l)
        outs.extend(ou)
        tot_in += ti
        tot_cached += tc

    lines = [
        f"Dataset: `{args.input}`",
        f"Sessions: {len(results):,} | Total requests: {len(inps):,} | Prefix-cache hit rate: {tot_cached / tot_in * 100:.2f}%",
        "",
        "| Metric                   |    Mean |     P50 |     P90 |     P99 |     Max |",
        "|--------------------------|--------:|--------:|--------:|--------:|--------:|",
        _fmt_row("Turns / session (T)", turns, is_tokens=False),
        _fmt_row("Peak context", peaks),
        _fmt_row("Input / turn (L_t+E_t)", inps),
        _fmt_row("Extend / turn (E_t)", exts),
        _fmt_row("Output / turn (D_t)", outs),
    ]
    report = "\n".join(lines) + "\n"
    print(report, end="")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report)
        print(f"Saved Table 1 statistics to {args.out}")


if __name__ == "__main__":
    main()
