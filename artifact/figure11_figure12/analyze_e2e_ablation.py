#!/usr/bin/env python3
"""Analyze 8-rank CUPTI traces and plot Section 9.4.1 Fig. A (glm_ablation_breakdown.{pdf,png}).

4-bar pure-TP8 staircase for both Extend-Prefill (128K + 4K, B=1) and
Decode (128K, B=16 distinct sessions, zero prefix sharing).
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

NUM_MODEL_LAYERS = 78

PREFILL_BARS = [
    ("dsparse_tp8_hp_no_reuse", "Base"),
    ("dsparse_tp8_hp_reuse", "+Round-wise\nKV Reuse"),
    ("dsparse_w8_no_dli", "+Sequence\nParallelism"),
    ("dsparse_w8_full", "+Distributed\nIndexer"),
]

DECODE_BARS = [
    ("dsparse_tp8_hp_no_reuse", "Base"),
    ("dsparse_tp8_hp_reuse", "+Step-wise\nKV Reuse"),
    ("dsparse_w8_no_dli_decode", "+Top-$k$\nParallelism"),
    ("dsparse_w8_full", "+Distributed\nIndexer"),
]

INDEXER_PATTERNS = [
    r"fp8_mqa_logits",
    r"fp8_paged_mqa_logits",
    r"paged_mqa_logits",
    r"mqa_logits",
    r"pack_local_candidates",
    r"pack_decode_candidates",
    r"select_global_topk",
    r"select_partition_topk",
    r"topk_transform",
    r"topk_kernel.*FastTopKParams",
    r"fast_topk",
    r"radix_topk",
    r"dsa_dist_.*topk",
    r"fused_store_index_k",
    r"get_k_and_s",
    r"index_k",
    r"indexer",
    r"hadamard",
    r"rotate_activation",
]

H2D_PATTERNS = [
    r"decode_cache_fill",
    r"stage_fresh_rows",
    r"stage_fresh_kv",
    r"publish_host_ready",
    r"finish_decode_step",
]

SPARSE_ATTN_PATTERNS = [
    r"prefill_executor_kernel",
    r"build_ragged_chunk_bits",
    r"premerge_ragged_super_chunks",
    r"build_ragged_request_rounds",
    r"build_ragged_execution_schedule",
    r"build_ragged_desired_bits",
    r"prepare_ragged_prefill",
    r"remap_ragged_prefill",
    r"dsa_cache_prefill",
    r"flash_fwd_splitkv_mla",
    r"flash_splitkv_mla",
    r"flash_mla",
    r"splitkv_mla",
    r"combine_kernel",
    r"dsa_dist_pack_a2a",
    r"dsa_dist_merge_packed_a2a",
    r"pack_a2a_kernel",
    r"merge_packed_a2a",
    r"get_decoding_sched_meta",
    r"prepare_sglang_decode_step",
]

FFN_PATTERNS = [
    r"marlin_moe",
    r"fused_moe",
    r"moe_sum_reduce",
    r"moe_align_block_size",
    r"grouped_topk",
    r"topk_softmax",
    r"topk_gating",
    r"act_and_mul",
    r"silu_and_mul",
    r"swiglu",
    r"grouped_gemm",
]

_COMPILED_RULES = [
    ("indexer", [re.compile(p, re.IGNORECASE) for p in INDEXER_PATTERNS]),
    ("h2d", [re.compile(p, re.IGNORECASE) for p in H2D_PATTERNS]),
    ("sparse_attn", [re.compile(p, re.IGNORECASE) for p in SPARSE_ATTN_PATTERNS]),
    ("ffn", [re.compile(p, re.IGNORECASE) for p in FFN_PATTERNS]),
]

_SENDRECV_RE = re.compile(r"ncclDevKernel_SendRecv", re.IGNORECASE)
_DLI_BEFORE_A2A_RE = re.compile(
    r"pack_local_candidates|pack_decode_candidates|select_partition_topk",
    re.IGNORECASE,
)
_DLI_AFTER_A2A_RE = re.compile(
    r"select_global_topk|select_partition_topk",
    re.IGNORECASE,
)
_PER_LAYER_ATTN_RE = re.compile(
    r"prefill_executor_kernel|flash_fwd_splitkv_mla_fp8_sparse_kernel",
    re.IGNORECASE,
)
_PREFILL_EXEC_RE = re.compile(r"prefill_executor_kernel", re.IGNORECASE)
_DECODE_H2D_RE = re.compile(r"decode_cache_fill", re.IGNORECASE)
_FUSED_STORE_IDX_RE = re.compile(r"fused_store_indexer_cache", re.IGNORECASE)
_PAGED_MQA_LOGITS_RE = re.compile(r"fp8_paged_mqa_logits", re.IGNORECASE)
_GET_K_AND_S_RE = re.compile(r"_get_k_and_s_triton_kernel", re.IGNORECASE)
_MARLIN_RE = re.compile(r"device::marlin::Marlin", re.IGNORECASE)
_IDX_WEIGHTS_PROJ_DEC_RE = re.compile(r"nvjet_sm90_tss_64x\d+_64x16_1x1_h", re.IGNORECASE)
_IDX_WK_DEC_RE = re.compile(r"nvjet_sm90_tst_(64x8|32x64|64x16|64x32|16x64)_64x16_.*splitK", re.IGNORECASE)
_LAYERNORM_RE = re.compile(r"layernormLayerNormKernel", re.IGNORECASE)
_H2D_SPLIT_LINE_RE = re.compile(
    r"\[PREFILL_H2D_SPLIT\]\s+pass=\d+\s+rows=(\d+)\s+attn_cyc=(\d+)\s+h2d_cyc=(\d+)\s+h2d_frac=([0-9.]+)"
)
_TP_RANK_RE = re.compile(r"-TP-(\d+)(?:-|\.)")


def mark_indexer_setup_indices(kernels: list[dict], phase: str) -> set[int]:
    """Identify Indexer setup kernels (wq_b, wk, k_norm, RoPE, _act_quant,
    weights_proj) aligned with Figure 2's full DSAIndexer.forward scope.
    Works across B=1, B=16, and B=32 cuBLAS GEMM tile choices.
    """
    extra: set[int] = set()
    n = len(kernels)
    if phase == "decode":
        for i, k in enumerate(kernels):
            if not _PAGED_MQA_LOGITS_RE.search(k["name"]):
                continue
            lo = max(0, i - 16)
            # Reliable structural anchor across all batch sizes:
            # In DSAIndexer.forward_dsa_cache_decode:
            #   wq_b -> wk (+ optional splitKreduce) -> k_norm (LayerNorm) -> RoPE -> 2x hadamard -> _act_quant -> fused_store -> weights_proj (+ splitKreduce) -> mul_unsqueeze -> fp8_paged_mqa_logits
            ln_idx = None
            wproj_idx = None
            for j in range(i - 1, lo - 1, -1):
                nm = kernels[j]["name"]
                if ln_idx is None and _LAYERNORM_RE.search(nm):
                    ln_idx = j
                if wproj_idx is None and _IDX_WEIGHTS_PROJ_DEC_RE.search(nm):
                    wproj_idx = j
            wqb_idx = None
            if ln_idx is not None:
                # Walk backward past wk (+ optional splitKreduce) to land on Indexer wq_b
                j = ln_idx - 1
                if j >= lo and "splitKreduce" in kernels[j]["name"]:
                    j -= 1
                # j is wk; j - 1 is wq_b
                if j - 1 >= lo:
                    wqb_idx = j - 1
            starts = [x for x in (wproj_idx, wqb_idx) if x is not None]
            if starts:
                st = min(starts)
                for j in range(st, i):
                    extra.add(j)
    else:
        for i, k in enumerate(kernels):
            if not _FUSED_STORE_IDX_RE.search(k["name"]):
                continue
            lo = max(0, i - 13)
            st = None
            for j in range(i - 1, lo - 1, -1):
                if _MARLIN_RE.search(kernels[j]["name"]):
                    st = j + 1
                    break
            if st is not None:
                for j in range(st, i):
                    extra.add(j)
            hi = min(n, i + 7)
            for j in range(i + 1, hi):
                if _GET_K_AND_S_RE.search(kernels[j]["name"]):
                    for m in range(i + 1, j):
                        extra.add(m)
                    break
    return extra


def load_prefill_h2d_fracs(
    h2d_split_root: Path | None, extend_len: int = 4096
) -> dict[str, float]:
    fracs: dict[str, float] = {}
    if h2d_split_root is None or not h2d_split_root.exists():
        return fracs
    expected_rows = {
        "dsparse_tp8_hp_no_reuse": extend_len,
        "dsparse_tp8_hp_reuse": extend_len,
        "dsparse_w8_full": extend_len // 8,
    }
    for cfg, target_rows in expected_rows.items():
        log_path = h2d_split_root / cfg / "sglang_server.log"
        if not log_path.exists():
            continue
        vals: list[float] = []
        for line in log_path.read_text(errors="replace").splitlines():
            m = _H2D_SPLIT_LINE_RE.search(line)
            if m and int(m.group(1)) == target_rows:
                vals.append(float(m.group(4)))
        if vals:
            use_vals = vals[1:] if len(vals) >= 4 else vals
            fracs[cfg] = float(np.median(use_vals))
    if "dsparse_w8_full" in fracs and "dsparse_w8_no_dli" not in fracs:
        fracs["dsparse_w8_no_dli"] = fracs["dsparse_w8_full"]
    return fracs


def classify_kernel(name: str, prev_sig_name: str = "", next_sig_name: str = "") -> str:
    if _SENDRECV_RE.search(name):
        if _DLI_BEFORE_A2A_RE.search(prev_sig_name) or _DLI_AFTER_A2A_RE.search(next_sig_name):
            return "indexer"
        # Attention output redistribution all-to-all (prefill sequence parallelism and
        # decode top-k parallelism) is accounted for in Other alongside TP AllReduce.
        return "other"
    for bucket, patterns in _COMPILED_RULES:
        for pat in patterns:
            if pat.search(name):
                return bucket
    return "other"


def _union_us(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    intervals.sort()
    tot = 0.0
    cs, ce = intervals[0]
    for s, e in intervals[1:]:
        if s <= ce:
            ce = max(ce, e)
        else:
            tot += ce - cs
            cs, ce = s, e
    tot += ce - cs
    return tot


def find_stage_traces(prof_dir: Path, phase: str) -> list[Path]:
    if not prof_dir.exists():
        return []
    all_traces = sorted(glob.glob(str(prof_dir / "*.trace.json.gz")))
    if not all_traces:
        return []
    stage_tag = "DECODE" if phase == "decode" else "EXTEND"
    dp0 = [p for p in all_traces if "DP-0" in os.path.basename(p)]
    candidates = dp0 if dp0 else all_traces
    staged = [p for p in candidates if stage_tag in os.path.basename(p).upper()]
    if staged:
        candidates = staged
    elif phase == "prefill":
        non_dec = [p for p in candidates if "DECODE" not in os.path.basename(p).upper()]
        if non_dec:
            candidates = non_dec
    by_rank: dict[int, str] = {}
    for p in sorted(candidates):
        m = _TP_RANK_RE.search(os.path.basename(p))
        rk = int(m.group(1)) if m else 0
        by_rank[rk] = p
    return [Path(by_rank[k]) for k in sorted(by_rank.keys())]


def _load_gpu_kernels(trace_path: Path) -> list[dict]:
    with gzip.open(trace_path, "rt", encoding="utf-8", errors="replace") as f:
        evs = json.load(f)["traceEvents"]
    return sorted(
        [
            e
            for e in evs
            if e.get("ph") == "X"
            and str(e.get("cat", "")).lower() in ("kernel", "gpu_memcpy", "gpu_memset")
            and float(e.get("dur", 0.0)) > 0.0
        ],
        key=lambda e: float(e["ts"]),
    )


def _split_trace_steps(kernels: list[dict], expected_steps: int) -> list[list[dict]]:
    """Split a rank-0 kernel timeline into `expected_steps` step slices at largest gaps."""
    if expected_steps <= 1 or len(kernels) <= expected_steps:
        return [kernels]
    gaps = sorted(
        [
            (float(kernels[i]["ts"]) - (float(kernels[i - 1]["ts"]) + float(kernels[i - 1]["dur"])), i)
            for i in range(1, len(kernels))
        ],
        reverse=True,
    )
    cuts = sorted(idx for _, idx in gaps[: expected_steps - 1])
    slices: list[list[dict]] = []
    prev = 0
    for c in cuts:
        slices.append(kernels[prev:c])
        prev = c
    slices.append(kernels[prev:])
    # Verify every slice covers one full model pass (NUM_MODEL_LAYERS attention calls)
    counts = [sum(1 for k in s if _PER_LAYER_ATTN_RE.search(k["name"])) for s in slices]
    if all(c == NUM_MODEL_LAYERS for c in counts):
        return slices
    return [kernels]


def parse_trace_breakdown(
    trace_paths: list[Path],
    phase: str,
    *,
    prefill_exec_h2d_frac: float = 0.0,
    profiled_ttfts_ms: list[float] | None = None,
    skip_first_step: bool = False,
    profiled_itl_mean_ms: float | None = None,
) -> dict:
    rank0_path = trace_paths[0]
    raw_kernels = _load_gpu_kernels(rank0_path)
    if not raw_kernels:
        raise RuntimeError(f"No GPU kernel events found in {rank0_path}")

    attn_calls = sum(1 for k in raw_kernels if _PER_LAYER_ATTN_RE.search(k["name"]))
    total_steps = max(1, round(attn_calls / NUM_MODEL_LAYERS))

    drop_step0 = False
    non_gpu_ms: float | None = None
    kernels = raw_kernels
    n_steps = total_steps

    if phase == "prefill" and total_steps >= 2:
        step_slices = _split_trace_steps(raw_kernels, total_steps)
        if len(step_slices) == total_steps:
            step_gpu_ms = [
                _union_us([(float(k["ts"]), float(k["ts"]) + float(k["dur"])) for k in s]) / 1000.0
                for s in step_slices
            ]
            paired_pt: list[float] | None = None
            if skip_first_step:
                drop_step0 = True
                if profiled_ttfts_ms:
                    if len(profiled_ttfts_ms) == total_steps - 1:
                        paired_pt = list(profiled_ttfts_ms)
                    elif len(profiled_ttfts_ms) == total_steps:
                        paired_pt = list(profiled_ttfts_ms[1:])
            elif profiled_ttfts_ms and len(profiled_ttfts_ms) == total_steps:
                diffs = [profiled_ttfts_ms[i] - step_gpu_ms[i] for i in range(total_steps)]
                steady_med = float(np.median(diffs[1:]))
                # Detect /start_profile initialization spike on step 0 (>2x steady non-GPU overhead)
                if diffs[0] > 2.0 * max(1.0, steady_med):
                    drop_step0 = True
                    paired_pt = list(profiled_ttfts_ms[1:])
                else:
                    paired_pt = list(profiled_ttfts_ms)

            if drop_step0:
                kernels = [k for s in step_slices[1:] for k in s]
                n_steps = total_steps - 1
                used_step_gpu = step_gpu_ms[1:]
            else:
                used_step_gpu = step_gpu_ms

            if paired_pt and len(paired_pt) == len(used_step_gpu):
                non_gpu_ms = max(0.0, float(np.mean([pt - sg for pt, sg in zip(paired_pt, used_step_gpu)])))

    n_k = len(kernels)
    next_sig_names = [""] * n_k
    nxt = ""
    for i in range(n_k - 1, -1, -1):
        next_sig_names[i] = nxt
        nm = kernels[i]["name"]
        if not _SENDRECV_RE.search(nm) and str(kernels[i].get("cat", "")).lower() == "kernel":
            nxt = nm

    by_bucket: dict[str, list[tuple[float, float]]] = defaultdict(list)
    exec_iv: list[tuple[float, float]] = []
    decode_h2d_iv: list[tuple[float, float]] = []
    all_iv: list[tuple[float, float]] = []

    idx_setup_indices = mark_indexer_setup_indices(kernels, phase)

    prev_sig_name = ""
    for i, k in enumerate(kernels):
        name = k["name"]
        s = float(k["ts"])
        e = s + float(k["dur"])
        all_iv.append((s, e))
        if phase == "prefill" and _PREFILL_EXEC_RE.search(name):
            exec_iv.append((s, e))
        if phase == "decode" and _DECODE_H2D_RE.search(name):
            decode_h2d_iv.append((s, e))
        b = classify_kernel(name, prev_sig_name, next_sig_names[i])
        if b == "other" and i in idx_setup_indices:
            b = "indexer"
        by_bucket[b].append((s, e))
        if not _SENDRECV_RE.search(name) and str(k.get("cat", "")).lower() == "kernel":
            prev_sig_name = name

    gpu_total_ms = _union_us(all_iv) / 1000.0 / n_steps
    buckets_gpu_ms = {
        b: _union_us(by_bucket[b]) / 1000.0 / n_steps
        for b in ("indexer", "h2d", "sparse_attn", "ffn", "other")
    }

    rank0_exec_ms = _union_us(exec_iv) / 1000.0 / n_steps
    crit_exec_ms = rank0_exec_ms
    rank0_decode_h2d_ms = _union_us(decode_h2d_iv) / 1000.0 / n_steps
    crit_decode_h2d_ms = rank0_decode_h2d_ms

    # Straggler wait from per-rank H2D / prefill executor imbalance is absorbed
    # by the first collective immediately following it (in other).
    wait_bucket = "other"

    if len(trace_paths) > 1 and (rank0_exec_ms > 0.0 or rank0_decode_h2d_ms > 0.0):
        target_re = _PREFILL_EXEC_RE if phase == "prefill" else _DECODE_H2D_RE
        skip_layers = NUM_MODEL_LAYERS if (phase == "prefill" and drop_step0) else 0
        per_rank_durs: list[list[float]] = []
        for idx_p, tp_path in enumerate(trace_paths):
            ks = raw_kernels if idx_p == 0 else _load_gpu_kernels(tp_path)
            durs = [float(k["dur"]) for k in ks if target_re.search(k["name"])]
            if skip_layers and len(durs) >= skip_layers + NUM_MODEL_LAYERS:
                durs = durs[skip_layers:]
            if durs:
                per_rank_durs.append(durs)
        if len(per_rank_durs) > 1:
            min_len = min(len(d) for d in per_rank_durs)
            if min_len >= NUM_MODEL_LAYERS:
                mat = np.array([d[:min_len] for d in per_rank_durs], dtype=np.float64)
                crit_ms = float(mat.max(axis=0).sum()) / 1000.0 / max(1, round(min_len / NUM_MODEL_LAYERS))
                if phase == "decode" and rank0_decode_h2d_ms > 0.0:
                    delta = max(0.0, crit_ms - rank0_decode_h2d_ms)
                    crit_decode_h2d_ms = crit_ms
                    buckets_gpu_ms["h2d"] += delta
                    buckets_gpu_ms[wait_bucket] = max(0.0, buckets_gpu_ms[wait_bucket] - delta)
                elif phase == "prefill" and rank0_exec_ms > 0.0:
                    delta = max(0.0, crit_ms - rank0_exec_ms)
                    crit_exec_ms = crit_ms
                    buckets_gpu_ms["sparse_attn"] += delta
                    buckets_gpu_ms[wait_bucket] = max(0.0, buckets_gpu_ms[wait_bucket] - delta)

    if phase == "prefill" and crit_exec_ms > 0.0 and prefill_exec_h2d_frac > 0.0:
        exec_h2d_ms = crit_exec_ms * prefill_exec_h2d_frac
        buckets_gpu_ms["sparse_attn"] = max(0.0, buckets_gpu_ms["sparse_attn"] - exec_h2d_ms)
        buckets_gpu_ms["h2d"] += exec_h2d_ms

    if phase == "decode" and profiled_itl_mean_ms is not None:
        non_gpu_ms = max(0.0, float(profiled_itl_mean_ms) - sum(buckets_gpu_ms.values()))

    return {
        "trace_file": str(rank0_path),
        "num_ranks_parsed": len(trace_paths),
        "attn_calls": attn_calls,
        "num_steps_total": total_steps,
        "num_steps": n_steps,
        "dropped_step0": drop_step0,
        "gpu_total_ms": round(gpu_total_ms, 3),
        "non_gpu_ms": round(non_gpu_ms, 3) if non_gpu_ms is not None else None,
        "prefill_exec_crit_ms": round(crit_exec_ms, 3),
        "decode_h2d_crit_ms": round(crit_decode_h2d_ms, 3),
        "buckets_gpu_ms": {k: round(v, 3) for k, v in buckets_gpu_ms.items()},
    }


def align_to_e2e(
    e2e_ms: float,
    gpu_buckets: dict[str, float],
    non_gpu_ms: float | None = None,
) -> dict[str, float]:
    all_keys = ("indexer", "h2d", "sparse_attn", "ffn", "other")
    if non_gpu_ms is not None:
        # Anchor the measured non-GPU host/CPU-gap overhead and proportionally scale all
        # 5 GPU buckets to (e2e_ms - non_gpu) so clean-vs-profiled variance is not dumped into Other.
        anchored_non_gpu = min(max(0.0, float(non_gpu_ms)), e2e_ms)
        target_gpu = max(0.0, e2e_ms - anchored_non_gpu)
        gpu_sum = sum(gpu_buckets.get(k, 0.0) for k in all_keys)
        if gpu_sum > 0.0:
            scale = target_gpu / gpu_sum
            aligned = {k: gpu_buckets.get(k, 0.0) * scale for k in all_keys}
            aligned["other"] += anchored_non_gpu
        else:
            aligned = {k: 0.0 for k in all_keys}
            aligned["other"] = e2e_ms
        return {k: round(v, 3) for k, v in aligned.items()}

    core_keys = ("indexer", "h2d", "sparse_attn", "ffn")
    aligned = {k: gpu_buckets.get(k, 0.0) for k in core_keys}
    core_sum = sum(aligned[k] for k in core_keys)
    if core_sum > e2e_ms and core_sum > 0:
        scale = e2e_ms / core_sum
        for k in core_keys:
            aligned[k] *= scale
        aligned["other"] = 0.0
    else:
        aligned["other"] = max(0.0, e2e_ms - core_sum)
    return {k: round(v, 3) for k, v in aligned.items()}


def _plot_single_breakdown(
    summary: dict,
    bar_spec: list[tuple[str, str]],
    phase_key: str,
    ylabel: str,
    out_dir: Path,
    stem: str,
    copy_to: Path | None = None,
) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.8,
        "axes.labelsize": 11.3,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 10.5,
        "axes.linewidth": 1.1,
        "xtick.major.width": 1.1,
        "ytick.major.width": 1.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    COLORS = {
        "other": "#D8DFE6",
        "ffn": "#8EB0D8",
        "sparse_attn": "#F2BC4E",
        "h2d": "#EB8142",
        "indexer": "#4EB896",
    }
    LINE_COLOR = {
        "other": "#4B5563",
        "ffn": "#3B5F8F",
        "sparse_attn": "#9A6700",
        "h2d": "#B54800",
        "indexer": "#007050",
    }
    LABELS = {
        "other": "Other",
        "ffn": "FFN",
        "sparse_attn": "Sparse Attention",
        "h2d": "KV H2D",
        "indexer": "Indexer",
    }
    STACK_ORDER = ("other", "ffn", "sparse_attn", "h2d", "indexer")
    LEGEND_ORDER = ("indexer", "h2d", "sparse_attn", "ffn", "other")

    present = [(cfg, lbl) for cfg, lbl in bar_spec if cfg in summary[phase_key]]
    if not present:
        return

    fig, ax = plt.subplots(figsize=(5.35, 2.85), dpi=300)

    bar_w = 0.48
    x = np.arange(len(present), dtype=float) * 1.18
    seg_boxes: list[list[tuple[str, float, float, float]]] = [[] for _ in present]
    bottoms = np.zeros(len(present))

    for key in STACK_ORDER:
        vals = np.array([summary[phase_key][cfg]["aligned_ms"].get(key, 0.0) for cfg, _ in present])
        ax.bar(
            x, vals, width=bar_w, bottom=bottoms,
            color=COLORS[key], edgecolor="white", linewidth=0.75,
            label=LABELS[key],
        )
        for idx_b, (b0, v) in enumerate(zip(bottoms, vals)):
            if v > 0.05:
                seg_boxes[idx_b].append((key, float(b0), float(b0 + v), float(v)))
        bottoms += vals

    ymax = float(max(bottoms)) if len(bottoms) else 1.0
    base_e2e = float(summary[phase_key][present[0][0]]["e2e_ms"])
    y_base = float(bottoms[0])
    inside_min_h = ymax * 0.072
    min_callout_gap = ymax * 0.068

    # Horizontal dashed reference line from top-right of Base across all bars
    # (matching Figure 13/14 speedup-arrow style)
    arrow_color = "#C44E3A"
    if len(present) > 1:
        ax.plot(
            [x[0] + bar_w / 2.0, x[-1]],
            [y_base, y_base],
            color=arrow_color,
            linestyle="--",
            linewidth=0.95,
            alpha=0.75,
            zorder=2,
        )

    for idx_b, ((cfg, _), xi, tot) in enumerate(zip(present, x, bottoms)):
        fmt_tot = f"{tot:.0f}" if phase_key == "prefill" else f"{tot:.1f}"
        ax.text(
            xi, tot + ymax * 0.022, fmt_tot,
            ha="center", va="bottom", fontsize=10.6, color="#111111", zorder=5,
        )
        if idx_b > 0:
            cur_e2e = float(summary[phase_key][cfg]["e2e_ms"])
            sp = base_e2e / cur_e2e
            y_arrow_end = tot + ymax * 0.125
            if y_base > y_arrow_end:
                ax.annotate(
                    "",
                    xy=(xi, y_arrow_end),
                    xytext=(xi, y_base),
                    arrowprops=dict(
                        arrowstyle="-|>",
                        color=arrow_color,
                        lw=1.05,
                        mutation_scale=7.5,
                        shrinkA=0,
                        shrinkB=0,
                    ),
                    zorder=4,
                )
            ax.text(
                xi, y_base + ymax * 0.024, f"{sp:.2f}×",
                ha="center", va="bottom", fontsize=9.8, fontweight="bold",
                color=arrow_color, zorder=6,
            )

        callouts: list[tuple[str, float, str]] = []
        for key, y0, y1, v in seg_boxes[idx_b]:
            ymid = 0.5 * (y0 + y1)
            v_str = f"{v:.0f}" if phase_key == "prefill" else f"{v:.1f}"
            if (y1 - y0) >= inside_min_h:
                ax.text(
                    xi, ymid, v_str,
                    ha="center", va="center", fontsize=9.4, color="#111111",
                )
            else:
                callouts.append((key, ymid, v_str))

        if callouts:
            callouts.sort(key=lambda t: t[1])
            ys = [t[1] for t in callouts]
            for k in range(1, len(ys)):
                if ys[k] - ys[k - 1] < min_callout_gap:
                    ys[k] = ys[k - 1] + min_callout_gap
            orig_mid = 0.5 * (callouts[0][1] + callouts[-1][1])
            new_mid = 0.5 * (ys[0] + ys[-1])
            shift = new_mid - orig_mid
            max_down = max(0.0, ys[0] - ymax * 0.032)
            actual_shift = min(shift, max_down) if shift > 0 else shift
            ys = [y - actual_shift for y in ys]
            # Keep Base's top callout cleanly below the dashed reference line at y_base
            if idx_b == 0 and ys[-1] > y_base - ymax * 0.068:
                ys[-1] = y_base - ymax * 0.068
            for (key, y_orig, v_str), y_txt in zip(callouts, ys):
                x_edge = xi + bar_w / 2.0
                x_tip = x_edge + 0.075
                ax.plot(
                    [x_edge + 0.008, x_tip], [y_orig, y_txt],
                    color=LINE_COLOR[key], linewidth=0.95, clip_on=False,
                )
                ax.text(
                    x_tip + 0.025, y_txt, v_str,
                    ha="left", va="center", fontsize=9.0, color="#111111",
                )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in present])
    ax.set_xlim(x[0] - 0.42, x[-1] + 0.68)
    ax.set_ylabel(ylabel, labelpad=3)
    ax.set_ylim(0, ymax * 1.16)
    ax.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.75)
    ax.set_axisbelow(True)

    h, l = ax.get_legend_handles_labels()
    handle_by_label = dict(zip(l, h))
    handles = [handle_by_label[LABELS[k]] for k in LEGEND_ORDER if LABELS[k] in handle_by_label]
    labels = [LABELS[k] for k in LEGEND_ORDER if LABELS[k] in handle_by_label]
    ax.legend(
        handles, labels, loc="upper center", ncol=len(labels),
        frameon=False, bbox_to_anchor=(0.45, 1.16),
        columnspacing=0.62, handlelength=0.95, handletextpad=0.28,
    )

    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    if copy_to is not None:
        copy_to.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(copy_to, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


def plot_ablation_breakdown(
    summary: dict,
    out_dir: Path,
    decode_batch_size: int = 16,
    copy_dir: Path | None = None,
) -> None:
    _plot_single_breakdown(
        summary,
        PREFILL_BARS,
        "prefill",
        "E2E latency (ms)",
        out_dir,
        "glm_ablation_prefill",
        copy_to=(copy_dir / "glm_ablation_prefill.pdf") if copy_dir is not None else None,
    )
    _plot_single_breakdown(
        summary,
        DECODE_BARS,
        "decode",
        "E2E latency (ms)",
        out_dir,
        "glm_ablation_decode",
        copy_to=(copy_dir / "glm_ablation_decode.pdf") if copy_dir is not None else None,
    )


def main():
    ap = argparse.ArgumentParser()
    default_base = Path(os.environ.get("RESULTS_ROOT", "results")) / "figure11_figure12"
    ap.add_argument("--prefill-root", type=Path, default=default_base / "e2e_prefill" / "results")
    ap.add_argument("--h2d-split-root", type=Path, default=default_base / "e2e_prefill" / "h2d_split")
    ap.add_argument("--prefill-extend-len", type=int, default=4096)
    ap.add_argument("--decode-root", type=Path, default=default_base / "e2e_decode_b16")
    ap.add_argument("--out-dir", type=Path, default=default_base / "figures")
    ap.add_argument("--decode-batch-size", type=int, default=16)
    ap.add_argument("--copy-pdf-dir", type=Path, default=None)
    ap.add_argument("--replot-only", action="store_true")
    args = ap.parse_args()

    summary_path = args.out_dir / "e2e_ablation_summary.json"
    if args.replot_only and summary_path.exists():
        summary = json.loads(summary_path.read_text())
        plot_ablation_breakdown(summary, args.out_dir, decode_batch_size=args.decode_batch_size, copy_dir=args.copy_pdf_dir)
        return

    prefill_h2d_fracs = load_prefill_h2d_fracs(args.h2d_split_root, extend_len=args.prefill_extend_len)
    print(f"Loaded Prefill executor H2D fractions: {prefill_h2d_fracs}")

    summary: dict = {"prefill": {}, "decode": {}, "prefill_h2d_fracs": prefill_h2d_fracs}

    for phase, root, bar_spec, e2e_field in (
        ("prefill", args.prefill_root, PREFILL_BARS, "clean_ttft_median_ms"),
        ("decode", args.decode_root, DECODE_BARS, "clean_itl_median_ms"),
    ):
        for cfg, _ in bar_spec:
            mpath = root / cfg / "metrics.json"
            if not mpath.exists():
                continue
            metrics = json.loads(mpath.read_text())
            if phase not in metrics:
                continue
            pinfo = metrics[phase]
            if phase == "prefill" and pinfo.get("same_inputs_as_clean") and "clean_ttft_mean_ms" in pinfo:
                e2e_ms = float(pinfo["clean_ttft_mean_ms"])
            else:
                e2e_ms = float(pinfo[e2e_field])
            prof_dir = Path(pinfo["prof_dir"])
            if not prof_dir.exists():
                cand = root / cfg / "prof_traces" / prof_dir.name
                if cand.exists():
                    prof_dir = cand
            trace_paths = find_stage_traces(prof_dir, phase)
            if not trace_paths:
                print(f"[WARN] Missing {phase} trace for {cfg}")
                continue
            h2d_frac = prefill_h2d_fracs.get(cfg, 0.0) if phase == "prefill" else 0.0
            parsed = parse_trace_breakdown(
                trace_paths,
                phase,
                prefill_exec_h2d_frac=h2d_frac,
                profiled_ttfts_ms=pinfo.get("profiled_ttfts_ms") if phase == "prefill" else None,
                skip_first_step=bool(pinfo.get("profile_skip_first_step", False)) if phase == "prefill" else False,
                profiled_itl_mean_ms=pinfo.get("profiled_itl_mean_ms") if phase == "decode" else None,
            )
            aligned = align_to_e2e(e2e_ms, parsed["buckets_gpu_ms"], non_gpu_ms=parsed["non_gpu_ms"])
            gpu_sum = sum(parsed["buckets_gpu_ms"].values())
            gpu_scale = (
                round((e2e_ms - parsed["non_gpu_ms"]) / gpu_sum, 5)
                if parsed["non_gpu_ms"] is not None and gpu_sum > 0
                else None
            )
            summary[phase][cfg] = {
                "e2e_ms": e2e_ms,
                "gpu_total_ms": parsed["gpu_total_ms"],
                "non_gpu_ms": parsed["non_gpu_ms"],
                "gpu_scale": gpu_scale,
                "dropped_step0": parsed["dropped_step0"],
                "num_ranks_parsed": parsed["num_ranks_parsed"],
                "num_steps": parsed["num_steps"],
                "gpu_buckets_ms": parsed["buckets_gpu_ms"],
                "aligned_ms": aligned,
                "trace_file": parsed["trace_file"],
            }

    md_lines = [f"# GLM-5.2 End-to-End Ablation & Breakdown (Prefill 128K+{args.prefill_extend_len // 1024}K B=1, Decode 128K B={args.decode_batch_size} Distinct)\n"]
    for phase, spec, unit in (("prefill", PREFILL_BARS, "TTFT (ms)"), ("decode", DECODE_BARS, "ITL (ms)")):
        md_lines.append(f"## {phase.capitalize()} ({unit})\n")
        md_lines.append("| Config | Label | E2E (ms) | Indexer | KV H2D | Compute | FFN | Other |")
        md_lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for cfg, lbl in spec:
            if cfg not in summary[phase]:
                continue
            row = summary[phase][cfg]
            a = row["aligned_ms"]
            md_lines.append(
                f"| `{cfg}` | {lbl.replace(chr(10), ' ')} | **{row['e2e_ms']:.2f}** | {a['indexer']:.2f} | {a['h2d']:.2f} "
                f"| {a['sparse_attn']:.2f} | {a['ffn']:.2f} | {a['other']:.2f} |"
            )
        md_lines.append("")

    md_text = "\n".join(md_lines)
    print("\n" + md_text)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    (args.out_dir / "e2e_ablation_summary.md").write_text(md_text)
    plot_ablation_breakdown(summary, args.out_dir, decode_batch_size=args.decode_batch_size, copy_dir=args.copy_pdf_dir)


if __name__ == "__main__":
    main()
