#!/usr/bin/env python3
"""Prepare 32 distinct 128K-token LongBench-v2 documents for Figure 11 (B=16 distinct decode)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from tokenizers import Tokenizer


def main() -> None:
    default_data = os.environ.get("LONGBENCH_V2_JSON", "data/LongBench-v2/data.json")
    default_model = os.environ.get("GLM52_MODEL", "models/GLM-5.2-AWQ-INT4")
    default_out = Path(os.environ.get("DATA_ROOT", "data")) / "longbench_v2_decode" / "longbench_v2_128k.jsonl"

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=default_data)
    ap.add_argument("--model", default=default_model)
    ap.add_argument("--target-tokens", type=int, default=131072)
    ap.add_argument("--count", type=int, default=32)
    ap.add_argument("--out", type=Path, default=default_out)
    args = ap.parse_args()

    tok = Tokenizer.from_file(os.path.join(args.model, "tokenizer.json"))
    rows = json.load(open(args.data))

    selected: list[dict] = []
    seen_heads: set[tuple[int, ...]] = set()
    for row in rows:
        ctx = row.get("context", "")
        if len(ctx) < 350_000:
            continue
        ids = tok.encode(ctx, add_special_tokens=False).ids
        if len(ids) < args.target_tokens:
            continue
        head = tuple(ids[:16])
        if head in seen_heads:
            continue
        seen_heads.add(head)
        selected.append({
            "idx": len(selected),
            "id": str(row.get("_id", len(selected))),
            "domain": row.get("domain", ""),
            "sub_domain": row.get("sub_domain", ""),
            "input_len": args.target_tokens,
            "input_ids": ids[: args.target_tokens],
        })
        if len(selected) >= args.count:
            break

    if len(selected) < args.count:
        raise SystemExit(f"Only found {len(selected)} distinct >={args.target_tokens}-token docs (need {args.count})")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for item in selected:
            f.write(json.dumps(item) + "\n")
    print(f"Wrote {len(selected)} distinct {args.target_tokens}-token prompts to {args.out}")


if __name__ == "__main__":
    main()
