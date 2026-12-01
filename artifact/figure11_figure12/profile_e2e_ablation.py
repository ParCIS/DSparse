#!/usr/bin/env python3
"""End-to-End Ablation & Module-Breakdown profiler (Section 9.4.1, Fig. A).

Supports:
  - Prefill: repeated unique `extend_len`-token extensions over a cached `prefix_len` prefix.
  - Decode:  `B` concurrent requests, either sharing a prefix (B=1) or using `B` 100% distinct
             non-overlapping `prefix_len`-token documents from `--distinct-jsonl` (zero prefix
             sharing across requests, eliminating artificial H100 L2 cache reuse).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import os
import statistics
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

from tokenizers import Tokenizer


def post_json(url: str, path: str, body: dict | None = None, timeout: int = 1800):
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


def send_completion(url: str, model: str, token_ids: list[int], max_tokens: int) -> dict:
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


def stream_completion(
    url: str,
    model: str,
    token_ids: list[int],
    max_tokens: int,
    *,
    on_token_index: dict[int, callable] | None = None,
) -> dict:
    parsed = urllib.parse.urlparse(url)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(parsed.hostname, parsed.port, timeout=1800)
    payload = json.dumps(
        {
            "model": model,
            "prompt": token_ids,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode("utf-8")
    conn.request(
        "POST",
        "/v1/completions",
        body=payload,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    resp = conn.getresponse()
    if resp.status != 200:
        err = resp.read().decode("utf-8", errors="replace")
        conn.close()
        raise RuntimeError(f"HTTP {resp.status} from /v1/completions: {err[:500]}")

    token_ts: list[float] = []
    usage: dict | None = None
    callbacks = on_token_index or {}
    fired: set[int] = set()

    while True:
        raw_line = resp.readline()
        if not raw_line:
            break
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            break
        try:
            obj = json.loads(data_str)
        except json.JSONDecodeError:
            continue
        if obj.get("usage"):
            usage = obj["usage"]
        choices = obj.get("choices") or []
        if choices and choices[0].get("text") is not None:
            now = time.perf_counter()
            token_ts.append(now)
            idx = len(token_ts)
            if idx in callbacks and idx not in fired:
                fired.add(idx)
                callbacks[idx]()

    t_end = time.perf_counter()
    conn.close()

    if not token_ts:
        raise RuntimeError("No tokens received from streaming /v1/completions")

    ttft_ms = (token_ts[0] - t_start) * 1000.0 if False else 0.0
    itls_ms = [(token_ts[i] - token_ts[i - 1]) * 1000.0 for i in range(1, len(token_ts))]
    return {
        "token_ts": token_ts,
        "itls_ms": itls_ms,
        "num_tokens": len(token_ts),
        "total_ms": (t_end - token_ts[0]) * 1000.0 if token_ts else 0.0,
        "usage": usage,
    }


def stream_completion_timed(
    url: str,
    model: str,
    token_ids: list[int],
    max_tokens: int,
    *,
    on_token_index: dict[int, callable] | None = None,
) -> dict:
    t0 = time.perf_counter()
    res = stream_completion(url, model, token_ids, max_tokens, on_token_index=on_token_index)
    res["ttft_ms"] = (res["token_ts"][0] - t0) * 1000.0
    res["wall_ms"] = (res["token_ts"][-1] - t0) * 1000.0
    return res


def load_distinct_prompts(jsonl_path: str, prefix_len: int, need_count: int) -> list[list[int]]:
    prompts: list[list[int]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            ids = row["input_ids"]
            if len(ids) >= prefix_len:
                prompts.append(ids[:prefix_len])
            if len(prompts) >= need_count:
                break
    if len(prompts) < need_count:
        raise RuntimeError(f"Need {need_count} prompts of len>={prefix_len} in {jsonl_path}, got {len(prompts)}")
    return prompts


def load_token_pool(model_path: str, longbench_json: str, min_tokens: int) -> list[int]:
    tok = Tokenizer.from_file(os.path.join(model_path, "tokenizer.json"))
    data = json.load(open(longbench_json))
    pool_ids: list[int] = []
    for row in data:
        if len(pool_ids) >= min_tokens:
            break
        ctx = row.get("context", "")
        if len(ctx) > 40000:
            pool_ids.extend(tok.encode(ctx).ids)
    if len(pool_ids) < min_tokens:
        raise RuntimeError(f"Need >= {min_tokens} tokens, got {len(pool_ids)}")
    return pool_ids


def run_prefill_bench(args: argparse.Namespace, pool_ids: list[int], prefix: list[int]) -> dict:
    L, E = args.prefix_len, args.extend_len
    n_clean = args.prefill_repeats
    n_prof = args.profile_prefill_repeats

    # Deterministic, non-overlapping suffixes:
    #   - clean_warmup_suf: warms up the server before clean measurement
    #   - eval_suffixes[0..n_clean-1]: identical inputs used for both clean & profiled runs
    #   - prof_warmup_suf: absorbs /start_profile initialization overhead on step 0
    clean_warmup_suf = pool_ids[L : L + E]
    eval_suffixes = [pool_ids[L + (rep + 1) * E : L + (rep + 2) * E] for rep in range(max(n_clean, n_prof))]
    prof_warmup_off = L + (max(n_clean, n_prof) + 1) * E
    prof_warmup_suf = pool_ids[prof_warmup_off : prof_warmup_off + E]

    post_json(args.server_url, "/flush_cache")
    time.sleep(0.5)
    t0 = time.perf_counter()
    res0 = send_completion(args.server_url, args.model, prefix, max_tokens=1)
    print(f"[Prime] L={L} done in {time.perf_counter() - t0:.2f}s | usage={res0.get('usage')}", flush=True)

    warm = stream_completion_timed(args.server_url, args.model, prefix + clean_warmup_suf, max_tokens=1)
    print(f"[Prefill Warmup] TTFT={warm['ttft_ms']:.2f} ms | usage={warm.get('usage')}", flush=True)

    ttfts: list[float] = []
    usages: list[dict | None] = []
    for rep in range(n_clean):
        res = stream_completion_timed(args.server_url, args.model, prefix + eval_suffixes[rep], max_tokens=1)
        ttfts.append(res["ttft_ms"])
        usages.append(res.get("usage"))
        print(f"[Prefill Clean r{rep}] TTFT={res['ttft_ms']:.2f} ms | usage={res.get('usage')}", flush=True)

    pf_prof_dir = os.path.join(args.prof_dir, "prefill")
    os.makedirs(pf_prof_dir, exist_ok=True)
    prof_ttfts: list[float] = []
    prof_warmup_ttft: float | None = None
    if n_prof > 0:
        # Flush and re-prime the exact same cached prefix so profiled repeats execute the
        # exact same extend-prefill inputs as clean runs without hitting suffixes cached in Phase 1.
        post_json(args.server_url, "/flush_cache")
        time.sleep(0.5)
        tp0 = time.perf_counter()
        res_p0 = send_completion(args.server_url, args.model, prefix, max_tokens=1)
        print(f"[Prof Re-Prime] L={L} done in {time.perf_counter() - tp0:.2f}s | usage={res_p0.get('usage')}", flush=True)

        post_json(
            args.server_url,
            "/start_profile",
            {
                "output_dir": pf_prof_dir,
                "num_steps": n_prof + 1,  # step 0 is throwaway warmup absorbing CUPTI init spike
                "activities": ["CPU", "GPU"],
                "with_stack": False,
                "record_shapes": False,
                "profile_by_stage": True,
                "profile_prefix": f"{args.config}_prefill",
            },
        )
        warm_p = stream_completion_timed(args.server_url, args.model, prefix + prof_warmup_suf, max_tokens=1)
        prof_warmup_ttft = warm_p["ttft_ms"]
        print(f"[Prefill Prof Warmup] TTFT={prof_warmup_ttft:.2f} ms | usage={warm_p.get('usage')}", flush=True)

        for rep in range(n_prof):
            res = stream_completion_timed(args.server_url, args.model, prefix + eval_suffixes[rep], max_tokens=1)
            prof_ttfts.append(res["ttft_ms"])
            print(f"[Prefill Prof  r{rep}] TTFT={res['ttft_ms']:.2f} ms | usage={res.get('usage')}", flush=True)
        try:
            post_json(args.server_url, "/stop_profile")
        except Exception:
            pass
        time.sleep(2.0)

    return {
        "prefix_len": L,
        "extend_len": E,
        "same_inputs_as_clean": (n_prof == n_clean),
        "profile_skip_first_step": (n_prof > 0),
        "clean_ttfts_ms": [round(x, 3) for x in ttfts],
        "clean_ttft_median_ms": round(statistics.median(ttfts), 3),
        "clean_ttft_mean_ms": round(statistics.mean(ttfts), 3),
        "profiled_warmup_ttft_ms": round(prof_warmup_ttft, 3) if prof_warmup_ttft is not None else None,
        "profiled_ttfts_ms": [round(x, 3) for x in prof_ttfts],
        "profiled_ttft_median_ms": round(statistics.median(prof_ttfts), 3) if prof_ttfts else None,
        "profiled_ttft_mean_ms": round(statistics.mean(prof_ttfts), 3) if prof_ttfts else None,
        "prof_dir": pf_prof_dir,
        "last_usage": usages[-1] if usages else None,
    }


def run_decode_bench_distinct(args: argparse.Namespace) -> dict:
    """Run B 100%-distinct non-overlapping L-token documents concurrently in Decode."""
    L = args.prefix_len
    B = args.decode_batch_size
    warmup_n = args.decode_warmup_steps
    measure_n = args.decode_measure_steps
    prof_n = args.profile_decode_steps

    # Load 2*B distinct 128K documents: first B as independent session prefixes,
    # next B as sources for distinct 64-token clean & profiled query suffixes.
    all_docs = load_distinct_prompts(args.distinct_jsonl, L, max(2 * B, B + 1))
    prefixes = all_docs[:B]
    suffix_docs = all_docs[B : 2 * B] if len(all_docs) >= 2 * B else all_docs[:B]

    # Verify zero prefix overlap across all B prefixes (first 16 tokens unique)
    heads = {tuple(p[:16]) for p in prefixes}
    assert len(heads) == B, f"Expected {B} distinct prefixes, got {len(heads)}"

    # Prime all B distinct 128K prefixes ONCE into Radix cache so clean & prof Decode
    # both hit 100% cached distinct prefixes and launch into exact B-way concurrent Decode together.
    post_json(args.server_url, "/flush_cache")
    time.sleep(0.5)
    t_prime = time.perf_counter()
    for i, pref in enumerate(prefixes):
        tp0 = time.perf_counter()
        res_p = send_completion(args.server_url, args.model, pref, max_tokens=1)
        if i in (0, B // 2, B - 1):
            print(
                f"[Prime {i+1}/{B}] L={L} in {time.perf_counter() - tp0:.2f}s | usage={res_p.get('usage')}",
                flush=True,
            )
    print(f"[Prime All {B} Distinct Prefixes] total={time.perf_counter() - t_prime:.1f}s", flush=True)

    # 1) Clean unprofiled steady-state Decode ITL at exact batch_size == B
    total_clean_tokens = warmup_n + measure_n + 1

    def _run_clean_one(i: int) -> dict:
        suf = suffix_docs[i][:64]
        return stream_completion_timed(args.server_url, args.model, prefixes[i] + suf, max_tokens=total_clean_tokens)

    with ThreadPoolExecutor(max_workers=B) as ex:
        clean_res_list = list(ex.map(_run_clean_one, range(B)))

    # Verify all B requests hit their distinct 128K cached prefixes
    cached_counts = [
        ((r.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        for r in clean_res_list
    ]
    print(f"[Decode Clean B={B}] cached_tokens min={min(cached_counts)} max={max(cached_counts)}", flush=True)

    win_start = max(r["token_ts"][min(warmup_n, len(r["token_ts"]) - 1)] for r in clean_res_list)
    win_end = min(r["token_ts"][-1] for r in clean_res_list)
    steady_itls: list[float] = []
    cold_itls: list[float] = []
    for r in clean_res_list:
        ts = r["token_ts"]
        cold_itls.extend(r["itls_ms"][:8])
        for k in range(1, len(ts)):
            if ts[k - 1] >= win_start and ts[k] <= win_end:
                steady_itls.append((ts[k] - ts[k - 1]) * 1000.0)
    if not steady_itls:
        for r in clean_res_list:
            steady_itls.extend(r["itls_ms"][warmup_n : warmup_n + measure_n])

    med_itl = statistics.median(steady_itls)
    mean_itl = statistics.mean(steady_itls)
    p90_itl = sorted(steady_itls)[int(0.9 * (len(steady_itls) - 1))]
    print(
        f"[Decode Clean B={B} Distinct] tokens/req={clean_res_list[0]['num_tokens']} "
        f"steady_samples={len(steady_itls)} ITL median={med_itl:.3f} ms mean={mean_itl:.3f} ms p90={p90_itl:.3f} ms",
        flush=True,
    )

    # 2) Steady-state CUPTI profile: trigger /start_profile AFTER all B requests reach warmup_n tokens
    dec_prof_dir = os.path.join(args.prof_dir, "decode")
    os.makedirs(dec_prof_dir, exist_ok=True)
    prof_started = threading.Event()
    prof_err: list[str] = []
    ready_lock = threading.Lock()
    ready_count = [0]
    triggered = [False]

    def _trigger_profile_once():
        with ready_lock:
            ready_count[0] += 1
            if ready_count[0] < B or triggered[0]:
                return
            triggered[0] = True

        def _worker():
            try:
                post_json(
                    args.server_url,
                    "/start_profile",
                    {
                        "output_dir": dec_prof_dir,
                        "num_steps": prof_n,
                        "activities": ["CPU", "GPU"],
                        "with_stack": False,
                        "record_shapes": False,
                        "profile_by_stage": True,
                        "profile_prefix": f"{args.config}_decode",
                    },
                )
            except Exception as exc:
                prof_err.append(str(exc))
            finally:
                prof_started.set()

        threading.Thread(target=_worker, daemon=True).start()

    total_prof_tokens = warmup_n + prof_n + 24

    def _run_prof_one(i: int) -> dict:
        suf = suffix_docs[i][64:128]
        return stream_completion_timed(
            args.server_url,
            args.model,
            prefixes[i] + suf,
            max_tokens=total_prof_tokens,
            on_token_index={warmup_n: _trigger_profile_once},
        )

    with ThreadPoolExecutor(max_workers=B) as ex:
        prof_res_list = list(ex.map(_run_prof_one, range(B)))

    prof_started.wait(timeout=30.0)
    try:
        post_json(args.server_url, "/stop_profile")
    except Exception:
        pass
    time.sleep(2.0)

    if prof_err:
        print(f"[Decode Prof] WARNING: /start_profile error: {prof_err[0]}", flush=True)
    prof_cached = [
        ((r.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        for r in prof_res_list
    ]
    prof_win_start = max(r["token_ts"][min(warmup_n, len(r["token_ts"]) - 1)] for r in prof_res_list)
    prof_win_end = min(r["token_ts"][min(warmup_n + prof_n, len(r["token_ts"]) - 1)] for r in prof_res_list)
    prof_steady_itls: list[float] = []
    for r in prof_res_list:
        ts = r["token_ts"]
        for k in range(1, len(ts)):
            if ts[k - 1] >= prof_win_start and ts[k] <= prof_win_end:
                prof_steady_itls.append((ts[k] - ts[k - 1]) * 1000.0)
    if not prof_steady_itls:
        for r in prof_res_list:
            prof_steady_itls.extend(r["itls_ms"][warmup_n : warmup_n + prof_n])
    prof_med_itl = statistics.median(prof_steady_itls) if prof_steady_itls else None
    prof_mean_itl = statistics.mean(prof_steady_itls) if prof_steady_itls else None
    print(
        f"[Decode Prof  B={B} Distinct] tokens/req={prof_res_list[0]['num_tokens']} "
        f"cached_min={min(prof_cached)} ITL median={prof_med_itl:.3f} ms mean={prof_mean_itl:.3f} ms "
        f"wall={max(r['wall_ms'] for r in prof_res_list):.1f} ms"
        if prof_med_itl is not None and prof_mean_itl is not None
        else f"[Decode Prof  B={B} Distinct] tokens/req={prof_res_list[0]['num_tokens']} "
        f"cached_min={min(prof_cached)} wall={max(r['wall_ms'] for r in prof_res_list):.1f} ms",
        flush=True,
    )

    return {
        "context_len": L + 64,
        "batch_size": B,
        "distinct_prefixes": True,
        "warmup_steps": warmup_n,
        "measure_steps": len(steady_itls),
        "clean_itl_median_ms": round(med_itl, 3),
        "clean_itl_mean_ms": round(mean_itl, 3),
        "clean_itl_p90_ms": round(p90_itl, 3),
        "clean_cold_first8_median_ms": round(statistics.median(cold_itls), 3) if len(cold_itls) >= 8 else None,
        "profiled_itl_median_ms": round(prof_med_itl, 3) if prof_med_itl is not None else None,
        "profiled_itl_mean_ms": round(prof_mean_itl, 3) if prof_mean_itl is not None else None,
        "cached_tokens_min": min(cached_counts),
        "prof_cached_tokens_min": min(prof_cached),
        "prof_dir": dec_prof_dir,
        "profile_error": prof_err[0] if prof_err else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", choices=("both", "prefill", "decode"), default="decode")
    ap.add_argument("--server-url", default="http://127.0.0.1:30000")
    ap.add_argument("--model", default=os.environ.get("GLM52_MODEL", "models/GLM-5.2-AWQ-INT4"))
    ap.add_argument("--longbench-json", default=os.environ.get("LONGBENCH_V2_JSON", "data/LongBench-v2/data.json"))
    ap.add_argument("--distinct-jsonl", default=os.path.join(os.environ.get("DATA_ROOT", "data"), "longbench_v2_decode", "longbench_v2_128k.jsonl"))
    ap.add_argument("--prefix-len", type=int, default=131072)
    ap.add_argument("--extend-len", type=int, default=2048)
    ap.add_argument("--prefill-repeats", type=int, default=5)
    ap.add_argument("--profile-prefill-repeats", type=int, default=5)
    ap.add_argument("--decode-batch-size", type=int, default=16)
    ap.add_argument("--decode-warmup-steps", type=int, default=48)
    ap.add_argument("--decode-measure-steps", type=int, default=64)
    ap.add_argument("--profile-decode-steps", type=int, default=16)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--prof-dir", required=True)
    args = ap.parse_args()

    # Warmup short request so runtime/CUDA graph is settled
    send_completion(args.server_url, args.model, [100] * 128, max_tokens=2)

    results: dict = {
        "config": args.config,
        "mode": args.mode,
        "prefix_len": args.prefix_len,
        "extend_len": args.extend_len,
        "decode_batch_size": args.decode_batch_size,
    }

    if args.mode in ("both", "prefill"):
        min_tok = args.prefix_len + max(40000, (args.prefill_repeats + args.profile_prefill_repeats + 4) * args.extend_len)
        pool_ids = load_token_pool(args.model, args.longbench_json, min_tok)
        results["prefill"] = run_prefill_bench(args, pool_ids, pool_ids[: args.prefix_len])

    if args.mode in ("both", "decode"):
        results["decode"] = run_decode_bench_distinct(args)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.out_dir / "metrics.json"
    out_file.write_text(json.dumps(results, indent=2) + "\n")
    print(f"[DONE] Wrote {out_file}", flush=True)


if __name__ == "__main__":
    main()
