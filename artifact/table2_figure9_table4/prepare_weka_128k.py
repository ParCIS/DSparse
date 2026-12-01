#!/usr/bin/env python3
"""Filter unmodified SemiAnalysis Weka sessions with peak context <= 128K (82 traces)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import orjson
from aiperf.dataset.loader.weka_trace_models import WekaTrace


def prepare_weka(src: Path, out: Path, min_ctx: int, max_ctx: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.json"):
        old.unlink()

    kept: list[tuple[int, str, bytes]] = []
    max_main = max_sub = 0
    with src.open("rb") as f:
        for line in f:
            row = orjson.loads(line)
            trace_max = m_max = s_max = 0
            for r in row.get("requests", []):
                if r.get("type") == "subagent":
                    for sr in r.get("requests", []):
                        tot = sr.get("in", 0) + sr.get("out", 0)
                        s_max = max(s_max, tot)
                        trace_max = max(trace_max, tot)
                else:
                    tot = r.get("in", 0) + r.get("out", 0)
                    m_max = max(m_max, tot)
                    trace_max = max(trace_max, tot)
            if min_ctx <= trace_max <= max_ctx:
                wt = WekaTrace.model_validate(row)
                kept.append((trace_max, wt.id, line.strip()))
                max_main = max(max_main, m_max)
                max_sub = max(max_sub, s_max)

    kept.sort(key=lambda x: x[1])
    for i, (_, tid, raw) in enumerate(kept):
        (out / f"{i:03d}_{tid}.json").write_bytes(raw)

    print(
        f"Exported {len(kept)} unmodified Weka traces ([{min_ctx}, {max_ctx}]) to {out} "
        f"[max_main={max_main}, max_subagent={max_sub}]"
    )


def main() -> None:
    default_src = Path(os.environ.get("WEKA_TRACES_JSONL", "data/cc-traces-weka-062126/traces.jsonl"))
    default_out = Path(os.environ.get("DATA_ROOT", "data")) / "cc-traces-weka-062126-128k"
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=default_src)
    ap.add_argument("--out", type=Path, default=default_out)
    ap.add_argument("--min-context-length", type=int, default=0)
    ap.add_argument("--max-context-length", type=int, default=131072)
    args = ap.parse_args()
    prepare_weka(args.src, args.out, args.min_context_length, args.max_context_length)


if __name__ == "__main__":
    main()
