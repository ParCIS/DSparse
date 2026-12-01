#!/usr/bin/env python3
"""Select 12 diverse 128K prompts from LongBench-v2 (2 per domain across all 6 domains)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from tokenizers import Tokenizer

TARGET_DOMAINS = [
    "Single-Document QA",
    "Multi-Document QA",
    "Long In-context Learning",
    "Code Repository Understanding",
    "Long Structured Data Understanding",
    "Long-dialogue History Understanding",
]
TARGET_TOKENS = 131072  # 128K (1K = 1,024)
PAGE_MARGIN = 64        # keep prompt_tokens = 131,008 aligned to page_size=64


def main():
    default_trace = Path(os.environ.get("TOPK_TRACE_DIR", "results/figure4_table3_figure6/topk_traces"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("LONGBENCH_V2_JSON", "data/LongBench-v2/data.json"))
    ap.add_argument("--model", default=os.environ.get("GLM52_MODEL", "models/GLM-5.2-AWQ-INT4"))
    ap.add_argument("--per-domain", type=int, default=2)
    ap.add_argument("--out", type=Path, default=default_trace / "prompts_128k.json")
    args = ap.parse_args()

    tok = Tokenizer.from_file(os.path.join(args.model, "tokenizer.json"))
    rows = json.load(open(args.data))

    by_dom: dict[str, list[dict]] = {d: [] for d in TARGET_DOMAINS}
    seen_prefix: set[str] = set()

    for row in rows:
        dom = row.get("domain")
        if dom not in by_dom or len(by_dom[dom]) >= args.per_domain:
            continue
        ctx = row.get("context", "")
        if len(ctx) < 420_000:
            continue
        prefix_sig = ctx[:2000]
        if prefix_sig in seen_prefix:
            continue
        ids = tok.encode(ctx, add_special_tokens=False).ids
        if len(ids) < TARGET_TOKENS:
            continue

        seen_prefix.add(prefix_sig)
        keep = TARGET_TOKENS - PAGE_MARGIN  # 131,008 tokens
        prompt = tok.decode(ids[:keep])
        actual_len = len(tok.encode(prompt, add_special_tokens=False).ids)
        while actual_len > TARGET_TOKENS - PAGE_MARGIN:
            keep -= (actual_len - (TARGET_TOKENS - PAGE_MARGIN)) + 4
            prompt = tok.decode(ids[:keep])
            actual_len = len(tok.encode(prompt, add_special_tokens=False).ids)

        rid = str(row.get("_id", len(by_dom[dom])))[:8]
        short_dom = dom.replace(" ", "_").replace("-", "_")
        tag = f"{short_dom}_{rid}_L128K"
        by_dom[dom].append({
            "tag": tag,
            "id": rid,
            "domain": dom,
            "actual_tokens": actual_len,
            "prompt": prompt,
        })
        print(f"  Selected [{dom}] {tag} ({actual_len:,} tokens)", flush=True)

        if all(len(v) >= args.per_domain for v in by_dom.values()):
            break

    items = [item for d in TARGET_DOMAINS for item in by_dom[d]]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(items, ensure_ascii=False))
    print(f"Wrote {len(items)} prompts across {len(TARGET_DOMAINS)} domains to {args.out}", flush=True)


if __name__ == "__main__":
    main()
