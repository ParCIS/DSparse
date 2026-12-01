#!/usr/bin/env python3
"""Profile Figure 2 (2K extend prefill + 1-step CUDA-graphed decode) across 16K-128K prefixes."""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request

from tokenizers import Tokenizer

PREFIX_LENS = [16384, 32768, 65536, 131072]


def post_json(url: str, path: str, body: dict | None = None, timeout: int = 600):
    data = json.dumps(body).encode("utf-8") if body is not None else b""
    req = urllib.request.Request(
        f"{url.rstrip('/')}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8", errors="replace")
        try:
            return json.loads(raw)
        except Exception:
            return raw


def send_ids(url: str, model: str, token_ids: list[int], max_tokens: int) -> dict:
    return post_json(
        url,
        "/v1/completions",
        {
            "model": model,
            "prompt": token_ids,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "ignore_eos": True,
        },
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-url", default="http://127.0.0.1:30000")
    ap.add_argument("--model", default=os.environ.get("GLM52_MODEL", "models/GLM-5.2-AWQ-INT4"))
    ap.add_argument("--longbench-json", default=os.environ.get("LONGBENCH_V2_JSON", "data/LongBench-v2/data.json"))
    ap.add_argument("--out-root", default=os.path.join(os.environ.get("RESULTS_ROOT", "results"), "figure2", "prof_traces"))
    ap.add_argument("--extend-len", type=int, default=2048)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--decode-steps", type=int, default=8)
    args = ap.parse_args()

    tok = Tokenizer.from_file(os.path.join(args.model, "tokenizer.json"))
    data = json.load(open(args.longbench_json))
    pool_ids: list[int] = []
    for row in data:
        if len(pool_ids) >= 160000:
            break
        ctx = row.get("context", "")
        if len(ctx) > 40000:
            pool_ids.extend(tok.encode(ctx).ids)
    assert len(pool_ids) >= 150000, f"Need >= 150K tokens, got {len(pool_ids)}"

    send_ids(args.server_url, args.model, pool_ids[:512], max_tokens=4)

    for L in PREFIX_LENS:
        lbl = f"{L // 1024}K"
        post_json(args.server_url, "/flush_cache")
        time.sleep(0.5)
        prefix = pool_ids[:L]
        send_ids(args.server_url, args.model, prefix, max_tokens=1)
        send_ids(args.server_url, args.model, prefix + pool_ids[L : L + args.extend_len], max_tokens=1)

        # 1) Profile 2K extend prefill (stage-gated EXTEND)
        pf_dir = os.path.join(args.out_root, f"L{lbl}_prefill2k")
        os.makedirs(pf_dir, exist_ok=True)
        post_json(
            args.server_url,
            "/start_profile",
            {
                "output_dir": pf_dir,
                "num_steps": args.repeats,
                "activities": ["CPU", "GPU"],
                "with_stack": False,
                "record_shapes": False,
                "profile_by_stage": True,
                "profile_prefix": f"L{lbl}_prefill2k",
            },
        )
        for rep in range(args.repeats):
            off = L + (rep + 1) * args.extend_len
            res = send_ids(args.server_url, args.model, prefix + pool_ids[off : off + args.extend_len], max_tokens=1)
            print(f"[Prefill L={lbl} r{rep}] usage={res.get('usage')}", flush=True)
        try:
            post_json(args.server_url, "/stop_profile")
        except Exception:
            pass
        time.sleep(1.5)

        # 2) Profile B=1 decode steps (stage-gated DECODE)
        dec_dir = os.path.join(args.out_root, f"L{lbl}_decode")
        os.makedirs(dec_dir, exist_ok=True)
        post_json(
            args.server_url,
            "/start_profile",
            {
                "output_dir": dec_dir,
                "num_steps": args.decode_steps,
                "activities": ["CPU", "GPU"],
                "with_stack": False,
                "record_shapes": False,
                "profile_by_stage": True,
                "profile_prefix": f"L{lbl}_decode",
            },
        )
        suf = pool_ids[L + 10000 : L + 10064]
        res_d = send_ids(args.server_url, args.model, prefix + suf, max_tokens=args.decode_steps + 8)
        print(f"[Decode  L={lbl}] usage={res_d.get('usage')}", flush=True)
        try:
            post_json(args.server_url, "/stop_profile")
        except Exception:
            pass
        time.sleep(1.5)


if __name__ == "__main__":
    main()
