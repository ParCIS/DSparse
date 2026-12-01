#!/usr/bin/env python3
"""Replay prepared 128K LongBench-v2 prompts (prefill only) to collect top-k traces."""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request


def post_completion(url: str, model: str, prompt: str, max_tokens: int = 1) -> dict:
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read().decode("utf-8"))


def write_tag(tag_file: str, tag: str):
    tmp = tag_file + ".tmp"
    with open(tmp, "w") as f:
        f.write(tag + "\n")
    os.replace(tmp, tag_file)


def main():
    default_trace = os.environ.get("TOPK_TRACE_DIR", "results/figure4_table3_figure6/topk_traces")
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-url", default="http://127.0.0.1:30000")
    ap.add_argument("--model", default=os.environ.get("GLM52_MODEL", "models/GLM-5.2-AWQ-INT4"))
    ap.add_argument("--prompts", default=os.path.join(default_trace, "prompts_128k.json"))
    ap.add_argument("--trace-dir", default=default_trace)
    args = ap.parse_args()

    os.makedirs(args.trace_dir, exist_ok=True)
    tag_file = os.path.join(args.trace_dir, "current_tag.txt")
    items = json.load(open(args.prompts))
    print(f"Collecting top-k traces for {len(items)} 128K LongBench-v2 prompts...", flush=True)

    write_tag(tag_file, "SKIP")
    post_completion(args.server_url, args.model, "Warmup.", max_tokens=1)

    for i, item in enumerate(items, 1):
        tag = item["tag"]
        write_tag(tag_file, tag)
        t0 = time.time()
        res = post_completion(args.server_url, args.model, item["prompt"], max_tokens=1)
        dt = time.time() - t0
        u = res.get("usage", {})
        print(
            f"[{i:2d}/{len(items)}] {tag:48s} | prompt_tokens={u.get('prompt_tokens')} | {dt:5.1f}s",
            flush=True,
        )

    write_tag(tag_file, "SKIP")
    print("All top-k traces collected cleanly.", flush=True)


if __name__ == "__main__":
    main()
