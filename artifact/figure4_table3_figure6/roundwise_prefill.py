#!/usr/bin/env python3
"""Table 3 (§5.2): Round-wise KV reuse statistics for 2K extend prefill."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from common import (
    DEFAULT_OUT_DIR,
    DEFAULT_TRACE_DIR,
    LANDMARKS,
    discover_prompts,
    load_landmark_trace,
)

PREFILL_CAPS = (4096, 8192, 12288, 16384)


def _sim_layer_roundwise(topk_np: np.ndarray, c_buf: int) -> tuple[int, int, int, int, int]:
    Q = topk_np.shape[0]
    rounds: list[set[int]] = []
    cur_set: set[int] = set()

    for q in range(Q):
        row = topk_np[q].tolist()
        if not cur_set:
            cur_set = set(row)
        else:
            new_items = [x for x in row if x not in cur_set]
            if len(cur_set) + len(new_items) <= c_buf:
                cur_set.update(new_items)
            else:
                rounds.append(cur_set)
                cur_set = set(row)
    if cur_set:
        rounds.append(cur_set)

    bufs: list[set[int]] = [rounds[0], set()]
    keep_sum = copy_sum = load_sum = 0

    for r in range(1, len(rounds)):
        w_r = rounds[r]
        b_n = bufs[r % 2]
        b_c = bufs[(r - 1) % 2]

        k_keep = len(w_r & b_n)
        rem = w_r - b_n
        k_copy = len(rem & b_c)
        k_load = len(rem) - k_copy

        keep_sum += k_keep
        copy_sum += k_copy
        load_sum += k_load
        bufs[r % 2] = w_r

    return keep_sum, copy_sum, load_sum, len(rounds), Q


def _eval_one_prompt(args: tuple[Path, str, int]) -> dict:
    pdir, landmark, extend_len = args
    topk_all, meta = load_landmark_trace(pdir, landmark)
    weights = meta["layer_weights"]
    Q = min(extend_len, topk_all.shape[1])

    res = {}
    for c_buf in PREFILL_CAPS:
        w_keep = w_copy = w_load = w_rounds = w_q_per_round = total_w = 0.0
        for lidx, w in enumerate(weights):
            ks, cs, ls, n_rounds, n_q = _sim_layer_roundwise(topk_all[lidx, :Q], c_buf)
            w_keep += w * ks
            w_copy += w * cs
            w_load += w * ls
            w_rounds += w * n_rounds
            w_q_per_round += w * (n_q / n_rounds)
            total_w += w
        res[c_buf] = (w_keep, w_copy, w_load, w_rounds, w_q_per_round, total_w)
    return res


def evaluate_landmark(trace_dir: Path, landmark: str, extend_len: int, workers: int = 16) -> dict:
    prompt_dirs = discover_prompts(trace_dir, landmark)
    tasks = [(pdir, landmark, extend_len) for pdir in prompt_dirs]
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
        per_prompt = list(ex.map(_eval_one_prompt, tasks))

    out = {}
    for c_buf in PREFILL_CAPS:
        w_keep = sum(p[c_buf][0] for p in per_prompt)
        w_copy = sum(p[c_buf][1] for p in per_prompt)
        w_load = sum(p[c_buf][2] for p in per_prompt)
        w_rounds = sum(p[c_buf][3] for p in per_prompt)
        w_qpr = sum(p[c_buf][4] for p in per_prompt)
        total_w = sum(p[c_buf][5] for p in per_prompt)

        tot_prep = max(w_keep + w_copy + w_load, 1.0)
        mean_rounds = w_rounds / total_w
        out[c_buf] = {
            "keep_pct": w_keep / tot_prep * 100.0,
            "copy_pct": w_copy / tot_prep * 100.0,
            "load_pct": w_load / tot_prep * 100.0,
            "mean_rounds": mean_rounds,
            "mean_queries_per_round": extend_len / mean_rounds,
            "mean_queries_per_round_layer_avg": w_qpr / total_w,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", type=Path, default=DEFAULT_TRACE_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--landmark", default="64K", help="Prefix landmark (default: 64K for Table 3)")
    ap.add_argument("--extend-len", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--all-landmarks", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    target_lms = LANDMARKS if args.all_landmarks else (args.landmark,)

    all_res = {}
    lines = [
        f"# Table 3 (§5.2): Round-Wise KV Reuse ({args.extend_len}-token extend prefill, 78-layer weighted)",
        "",
    ]

    for lm in target_lms:
        res = evaluate_landmark(args.trace_dir, lm, args.extend_len, workers=args.workers)
        all_res[lm] = res
        lines.append(f"## Prefix = {lm}")
        lines.append("")
        lines.append("| Buffer capacity | K_keep (%) | K_copy (%) | K_load (%) | Rounds/launch | Queries/round |")
        lines.append("|---:|---:|---:|---:|---:|---:|")
        print(f"\n=== Prefix {lm} ({args.extend_len}-token extend prefill) ===", flush=True)
        for c_buf in PREFILL_CAPS:
            r = res[c_buf]
            row = (
                f"| {c_buf // 1024}K | {r['keep_pct']:.2f} | {r['copy_pct']:.2f} | "
                f"{r['load_pct']:.2f} | {r['mean_rounds']:.2f} | {r['mean_queries_per_round']:.2f} |"
            )
            lines.append(row)
            print(row, flush=True)
        lines.append("")

    (args.out_dir / "table3_prefill_reuse.md").write_text("\n".join(lines) + "\n")
    (args.out_dir / "roundwise_prefill.json").write_text(json.dumps(all_res, indent=2) + "\n")
    print(f"Saved Table 3 outputs to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
