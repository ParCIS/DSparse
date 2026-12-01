#!/usr/bin/env python3
"""Export a single long-context Weka trace for turn-by-turn AgentX benchmarking."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import orjson
from aiperf.dataset.loader.weka_trace import WekaTraceLoader
from aiperf.dataset.loader.weka_trace_models import WekaTrace


def main() -> None:
    default_src = Path(os.environ.get("WEKA_TRACES_JSONL", "data/cc-traces-weka-062126/traces.jsonl"))
    default_out = Path(os.environ.get("DATA_ROOT", "data")) / "weka_long_context"
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=default_src)
    ap.add_argument("--trace-id", type=str, default="debc7f69e2c2")
    ap.add_argument("--out-dir", type=Path, default=default_out)
    args = ap.parse_args()

    matched_raw: bytes | None = None
    matched_row: dict | None = None
    with args.src.open("rb") as f:
        for line in f:
            row = orjson.loads(line)
            if str(row.get("id", "")).startswith(args.trace_id):
                matched_raw = line.strip()
                matched_row = row
                break

    if matched_raw is None or matched_row is None:
        raise SystemExit(f"Trace ID prefix '{args.trace_id}' not found in {args.src}")

    wt = WekaTrace.model_validate(matched_row)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    trace_file = args.out_dir / f"{wt.id[:12]}.json"
    trace_file.write_bytes(matched_raw)
    assert WekaTraceLoader.can_load(data=matched_row, filename=trace_file), "WekaTraceLoader rejected trace!"

    seen: set[int] = set()
    turns_meta = []
    tot_in = tot_cached = tot_out = 0
    turn_idx = 0
    for r in matched_row.get("requests", []):
        if r.get("type") == "subagent":
            continue
        turn_idx += 1
        in_t = int(r["in"])
        out_t = int(r["out"])
        h = 1469598103934665603
        matched_blocks = 0
        for idx, bid in enumerate(r.get("hash_ids", [])):
            h = ((h ^ bid) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
            if h in seen:
                matched_blocks = idx + 1
            else:
                seen.add(h)
        cached_t = min(in_t, matched_blocks * wt.block_size)
        extend_t = max(0, in_t - cached_t)
        tot_in += in_t
        tot_cached += cached_t
        tot_out += out_t
        turns_meta.append({
            "turn": turn_idx, "in": in_t, "out": out_t,
            "cached": cached_t, "extend": extend_t, "total": in_t + out_t,
        })

    peak_turn = max(turns_meta, key=lambda x: x["total"])
    max_ext_turn = max(turns_meta, key=lambda x: x["extend"])
    summary = {
        "id": wt.id,
        "short_id": wt.id[:12],
        "trace_file": str(trace_file),
        "block_size": wt.block_size,
        "num_turns": len(turns_meta),
        "start_input_tokens": turns_meta[0]["in"],
        "final_input_tokens": turns_meta[-1]["in"],
        "peak_total_tokens": peak_turn["total"],
        "peak_turn": peak_turn["turn"],
        "max_extend_tokens": max_ext_turn["extend"],
        "max_extend_turn": max_ext_turn["turn"],
        "total_input_tokens": tot_in,
        "total_cached_tokens": tot_cached,
        "total_output_tokens": tot_out,
        "theoretical_prefix_cache_hit_pct": round(100.0 * tot_cached / tot_in, 2) if tot_in else 0.0,
        "turns": turns_meta,
    }
    meta_file = args.out_dir / f"{wt.id[:12]}_meta.json"
    meta_file.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Exported trace {wt.id[:12]} ({summary['num_turns']} turns, peak {summary['peak_total_tokens']/1024:.1f}K) -> {trace_file}")


if __name__ == "__main__":
    main()
