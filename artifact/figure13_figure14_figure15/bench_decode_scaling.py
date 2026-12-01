#!/usr/bin/env python3
"""Section 9.4.2 Fig. B: Single-layer Host-Backed Sparse Attention Decode Scaling.

Benchmarks production GLM-5.2 (H_q=64, D_qk=576, D_v=512, FP8 KV, k=2048) single-layer
decode attention across W in {1, 2, 4, 8} GPUs and B in {1, 8, 32} requests at L=128K:
  - gpu_resident : full 128K KV resident in HBM, Top-k parallel FlashMLA + packed A2A/merge
  - host_fetch   : DSPARSE_NO_DECODE_REUSE=1, UVA decode_cache_fill (0% reuse) + FlashMLA + A2A/merge
  - dsparse      : Step-wise LRU reuse (4096/W buffer/GPU) + Hash Top-k Parallel + FlashMLA + A2A/merge

Driven by real GLM-5.2 LongBench-v2 128K Top-k traces (distinct trajectory per request).
Executed via CUDA Graph with PyNccl GraphAllToAllPlan matching production serving.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

DSPARSE_ROOT = Path(os.environ.get("DSPARSE_ROOT", str(Path(__file__).resolve().parents[2])))
for p in (str(DSPARSE_ROOT / "python"), str(DSPARSE_ROOT / "3rdparty" / "FlashMLA")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
import torch.distributed as dist

from sgl_kernel import flashmla_ops as _flashmla_ops  # noqa: F401
from sgl_kernel.flash_mla import flash_mla_with_kvcache, get_mla_metadata
from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator
from sglang.srt.distributed.parallel_state import GraphAllToAllPlan
from sglang.srt.layers.attention.dsa.host_kv_store import SharedRegisteredHostKV
from sglang.srt.layers.attention.dsa.quant_k_cache import quantize_k_cache_into
from distributed.a2a_layout import PackedA2AShape

Q_HEADS = 64
D_QK = 576
D_V = 512
K_TOPK = 2048
TOTAL_DECODE_BUF = 4096
BYTES_PER_TOKEN = 656
PAGE_SIZE = 64
MAX_CONTEXT = 131072  # 128K
START_POS_DEFAULT = 128896
DEFAULT_TRACE_DIR = Path(os.environ.get("TOPK_TRACE_DIR", "results/figure4_table3_figure6/topk_traces"))
NAIVE_HF_SO = Path(__file__).resolve().parent / "naive_host_fetch" / "naive_host_fetch.so"


def load_real_traces(trace_dir: Path) -> tuple[list[np.ndarray], list[int], int]:
    """Load all 10 LongBench-v2 128K Top-k traces ([21, 2048, 2048] int32)."""
    prompt_dirs = sorted(
        p for p in trace_dir.iterdir()
        if p.is_dir() and (p / "128K" / "topk_idx.npy").exists()
    )
    if not prompt_dirs:
        raise FileNotFoundError(f"No 128K traces under {trace_dir}")
    traces = []
    weights = None
    start_pos = START_POS_DEFAULT
    for pdir in prompt_dirs:
        arr = np.load(pdir / "128K" / "topk_idx.npy", mmap_mode="r")
        meta = json.loads((pdir / "128K" / "meta.json").read_text())
        traces.append(arr)
        if weights is None:
            weights = list(meta["layer_weights"])
            start_pos = int(meta["start_pos"])
    return traces, weights, start_pos


def build_weighted_layer_schedule(weights: list[int]) -> list[int]:
    """Build 78-entry layer schedule proportional to GLM-5.2 layer weights, interleaved."""
    # Spread layers evenly so any prefix of the schedule covers shallow, mid, and deep layers.
    n_layers = len(weights)
    order = []
    rem = list(weights)
    # Deterministic strided sweep (stride 5 coprime to 21)
    idx = 2
    while any(r > 0 for r in rem):
        if rem[idx] > 0:
            order.append(idx)
            rem[idx] -= 1
        idx = (idx + 5) % n_layers
    return order


def make_quantized_pattern(n_rows: int, device: torch.device, seed: int = 42) -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(seed)
    k_nope = torch.randn((n_rows, 512), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    k_rope = torch.randn((n_rows, 64), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    packed = torch.empty((n_rows, BYTES_PER_TOKEN), dtype=torch.uint8, device=device)
    quantize_k_cache_into(k_nope, k_rope, packed)
    return packed


def partition_topk_production(
    global_topk_np: np.ndarray,
    world_size: int,
    rank: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact production hash-based Top-k partition via dsa_dist_select_partition_topk.

    Args:
        global_topk_np: [T, B, 2048] int32
    Returns:
        rank_topk: [T, B, 1, 2048 // W] int32 on device
        valid_lens: [T, B] int32 on device
    """
    T, B, K = global_topk_np.shape
    assert K == K_TOPK
    width = K_TOPK // world_size
    if world_size == 1:
        rt = torch.from_numpy(np.ascontiguousarray(global_topk_np)).to(device, dtype=torch.int32)
        vl = torch.full((T, B), K_TOPK, dtype=torch.int32, device=device)
        return rt.unsqueeze(2).contiguous(), vl

    ops = torch.ops.sgl_kernel
    Q_total = T * B
    flat = np.ascontiguousarray(global_topk_np.reshape(Q_total, K_TOPK))
    out_topk = torch.empty((Q_total, width), dtype=torch.int32, device=device)
    out_valid = torch.empty((Q_total,), dtype=torch.int32, device=device)

    # Strictly descending positive IEEE-754 float32 scores as int32 bits preserve rank order.
    row_scores = torch.linspace(2048.0, 1.0, K_TOPK, dtype=torch.float32, device=device).view(torch.int32)
    chunk_q = 512
    for lo in range(0, Q_total, chunk_q):
        hi = min(lo + chunk_q, Q_total)
        q = hi - lo
        cand = torch.zeros((world_size * q * K_TOPK, 2), dtype=torch.int32, device=device)
        cand[: q * K_TOPK, 0] = row_scores.repeat(q)
        cand[: q * K_TOPK, 1] = torch.from_numpy(flat[lo:hi]).to(device, dtype=torch.int32).reshape(-1)
        recv_offsets = (
            torch.arange(world_size * q, dtype=torch.int32, device=device).view(world_size, q)
            * K_TOPK
        ).contiguous()
        source_offsets = torch.full((world_size, q), K_TOPK, dtype=torch.int32, device=device)
        source_offsets[0, :] = 0
        cand_lens = torch.full((q,), K_TOPK, dtype=torch.int32, device=device)
        payload = torch.empty((world_size, q, width + 1), dtype=torch.int32, device=device)
        ops.dsa_dist_select_partition_topk(
            cand, recv_offsets, source_offsets, cand_lens, payload, world_size
        )
        out_topk[lo:hi].copy_(payload[rank, :, :width])
        out_valid[lo:hi].copy_(payload[rank, :, width])
    torch.cuda.synchronize(device)
    if not bool((out_valid == width).all()):
        raise RuntimeError(f"Unexpected valid_lengths min={int(out_valid.min())} != {width}")
    return out_topk.view(T, B, 1, width).contiguous(), out_valid.view(T, B).contiguous()


def build_trial_batch_trace(
    traces: list[np.ndarray],
    layer_schedule: list[int],
    batch_size: int,
    trial_idx: int,
    total_steps: int,
) -> np.ndarray:
    """Select B distinct real (doc, layer) trajectories for one trial."""
    n_docs = len(traces)
    n_sched = len(layer_schedule)
    out = np.empty((total_steps, batch_size, K_TOPK), dtype=np.int32)
    for b in range(batch_size):
        slot = trial_idx * batch_size + b
        doc_idx = slot % n_docs
        layer_idx = layer_schedule[(slot + (slot // n_docs) * 3) % n_sched]
        out[:, b, :] = traces[doc_idx][layer_idx, :total_steps, :]
    return out


def make_a2a_plan(
    pynccl_comm: PyNcclCommunicator | None,
    world_size: int,
    rank: int,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None, GraphAllToAllPlan | None]:
    if world_size == 1:
        return None, None, None
    shape = PackedA2AShape(world_size, batch_size, Q_HEADS // world_size, D_V)
    send_bytes = torch.empty(shape.total_bytes, dtype=torch.uint8, device=device)
    recv_bytes = torch.empty(shape.total_bytes, dtype=torch.uint8, device=device)
    chunk = shape.total_bytes // world_size
    in_chunks = tuple(send_bytes.narrow(0, r * chunk, chunk) for r in range(world_size))
    out_chunks = tuple(recv_bytes.narrow(0, r * chunk, chunk) for r in range(world_size))
    plan = GraphAllToAllPlan(
        communicator=pynccl_comm,
        input_chunks=in_chunks,
        output_chunks=out_chunks,
        rank=rank,
    )
    return send_bytes, recv_bytes, plan


@torch.no_grad()
def benchmark_batch_size(
    mode: str,
    batch_size: int,
    traces: list[np.ndarray],
    layer_schedule: list[int],
    start_pos: int,
    warmup_steps: int,
    measure_steps: int,
    num_trials: int,
    world_size: int,
    rank: int,
    device: torch.device,
    pynccl_comm: PyNcclCommunicator | None,
) -> dict:
    ops = torch.ops.sgl_kernel
    naive_ops = None
    if mode == "host_fetch":
        torch.ops.load_library(str(NAIVE_HF_SO))
        naive_ops = torch.ops.dsparse_naive_hf
    width = K_TOPK // world_size
    capacity = TOTAL_DECODE_BUF // world_size
    total_steps = warmup_steps + measure_steps
    softmax_scale = D_QK ** -0.5

    q = torch.randn((batch_size, 1, Q_HEADS, D_QK), dtype=torch.bfloat16, device=device) * 0.1
    merged_out = torch.empty(
        (batch_size, Q_HEADS // world_size, D_V), dtype=torch.bfloat16, device=device
    )
    send_bytes, recv_bytes, a2a_plan = make_a2a_plan(
        pynccl_comm, world_size, rank, batch_size, device
    )
    l2_flush = torch.empty((64 * 1024 * 1024 // 4,), dtype=torch.int32, device=device)
    sync_scalar = torch.ones((1,), dtype=torch.int32, device=device)

    def gpu_barrier() -> None:
        if world_size > 1:
            with pynccl_comm.change_state(enable=True):
                pynccl_comm.all_reduce(sync_scalar, op=dist.ReduceOp.MAX)

    pattern_gpu = make_quantized_pattern(4096, device, seed=100 + batch_size)
    shared_host: SharedRegisteredHostKV | None = None
    device_kv: torch.Tensor | None = None

    # Fixed graph input buffers
    step_rank_topk = torch.empty((batch_size, 1, width), dtype=torch.int32, device=device)
    step_valid_lens = torch.full((batch_size,), width, dtype=torch.int32, device=device)
    step_seq_lens = torch.full((batch_size,), start_pos + 1, dtype=torch.int32, device=device)

    if mode == "gpu_resident":
        total_pages = batch_size * (MAX_CONTEXT // PAGE_SIZE)
        device_kv = torch.empty(
            (total_pages, PAGE_SIZE, 1, BYTES_PER_TOKEN), dtype=torch.uint8, device=device
        )
        flat_kv = device_kv.view(-1, BYTES_PER_TOKEN)
        for lo in range(0, flat_kv.size(0), 4096):
            hi = min(lo + 4096, flat_kv.size(0))
            flat_kv[lo:hi].copy_(pattern_gpu[: hi - lo])
        sched_meta, _ = get_mla_metadata()
    else:
        total_host_rows = batch_size * MAX_CONTEXT
        shared_host = SharedRegisteredHostKV(
            total_host_rows,
            group=dist.group.WORLD,
            ops=ops,
            prefix=f"dsparse-dec-{mode}-b{batch_size}-w{world_size}",
        )
        if rank == 0:
            pat_cpu = pattern_gpu.cpu()
            for lo in range(0, total_host_rows, 4096):
                hi = min(lo + 4096, total_host_rows)
                shared_host.tensor[lo:hi].copy_(pat_cpu[: hi - lo])
            del pat_cpu
        dist.barrier()

        pages_per_req = MAX_CONTEXT // PAGE_SIZE
        host_locs = torch.arange(
            batch_size * pages_per_req, dtype=torch.int32, device=device
        ).view(batch_size, pages_per_req).contiguous()

        phys_stride = capacity + 1
        device_rows = ((batch_size * phys_stride + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
        device_pool = torch.empty((device_rows, BYTES_PER_TOKEN), dtype=torch.uint8, device=device)
        physical_slots = torch.arange(
            batch_size * phys_stride, dtype=torch.int32, device=device
        ).view(batch_size, phys_stride).contiguous()
        fresh_kv = pattern_gpu[:batch_size].contiguous()

        cache_tokens = torch.full((1, batch_size, capacity), -1, dtype=torch.int32, device=device)
        lru_init = (
            torch.arange(capacity, dtype=torch.int16, device=device)
            .view(1, 1, capacity)
            .repeat(1, batch_size, 1)
            .contiguous()
        )
        lru_slots = lru_init.clone()
        num_real = torch.tensor([batch_size], dtype=torch.int32, device=device)
        metadata_status = torch.zeros(1, dtype=torch.int32, device=device)
        request_indices = torch.arange(batch_size, dtype=torch.int32, device=device)
        physical_topk = torch.empty((batch_size, 1, width), dtype=torch.int32, device=device)
        empty_metrics = torch.empty((0, 3), dtype=torch.int32, device=device)
        probe_metrics = torch.empty((batch_size, 3), dtype=torch.int32, device=device)
        status = torch.empty((batch_size,), dtype=torch.int32, device=device)

        num_sm_parts, sched_words, total_num_splits = map(
            int, ops._dsa_cache_decode_workspace_config(step_seq_lens, Q_HEADS)
        )
        scheduler = torch.empty((num_sm_parts, sched_words), dtype=torch.int32, device=device)
        splits = torch.empty((batch_size + 1,), dtype=torch.int32, device=device)
        ops._dsa_cache_decode_prepare_metadata(step_seq_lens, scheduler, splits, width, Q_HEADS)

        out_buf = torch.empty((batch_size, 1, Q_HEADS, D_V), dtype=torch.bfloat16, device=device)
        lse_buf = torch.empty((batch_size, 1, Q_HEADS), dtype=torch.float32, device=device)
        lse_accum = torch.empty((total_num_splits, 1, Q_HEADS), dtype=torch.float32, device=device)
        o_accum = torch.empty((total_num_splits, 1, Q_HEADS, D_V), dtype=torch.float32, device=device)
        device_pool_paged = device_pool.view(-1, PAGE_SIZE, 1, BYTES_PER_TOKEN)
        if mode == "host_fetch":
            sched_meta, _ = get_mla_metadata()

    # Prepare first trial trace to seed CUDA Graph warmup & capture
    trial_traces_gpu = []
    for tr in range(num_trials):
        raw_np = build_trial_batch_trace(traces, layer_schedule, batch_size, tr, total_steps)
        rt, vl = partition_topk_production(raw_np, world_size, rank, device)
        if mode == "gpu_resident":
            req_off = (torch.arange(batch_size, dtype=torch.int32, device=device) * MAX_CONTEXT).view(1, batch_size, 1, 1)
            rt = (rt + req_off).contiguous()
        trial_traces_gpu.append((rt, vl))

    step_rank_topk.copy_(trial_traces_gpu[0][0][0])
    step_valid_lens.copy_(trial_traces_gpu[0][1][0])
    step_seq_lens.fill_(start_pos + 1)

    def run_step() -> None:
        if mode == "gpu_resident":
            out_r, lse_r, _, _ = ops.sparse_decode_fwd.default(
                q,
                device_kv,
                step_rank_topk,
                None,
                None,
                sched_meta.tile_scheduler_metadata,
                sched_meta.num_splits,
                None,
                None,
                None,
                D_V,
                softmax_scale,
            )
            if world_size > 1:
                ops.dsa_dist_pack_a2a(
                    out_r[:, 0], lse_r.squeeze(-1), send_bytes, world_size
                )
                a2a_plan.run()
                ops.dsa_dist_merge_packed_a2a(recv_bytes, merged_out, world_size)
        elif mode == "host_fetch":
            naive_ops.naive_decode_fill(
                step_rank_topk,
                step_valid_lens,
                shared_host.tensor,
                device_pool,
                fresh_kv,
                host_locs,
                num_real,
                metadata_status,
                request_indices,
                step_seq_lens,
                physical_slots,
                physical_topk,
                status,
            )
            out_r, lse_r, _, _ = ops.sparse_decode_fwd.default(
                q,
                device_pool_paged,
                physical_topk,
                None,
                None,
                sched_meta.tile_scheduler_metadata,
                sched_meta.num_splits,
                None,
                None,
                None,
                D_V,
                softmax_scale,
            )
            if world_size > 1:
                ops.dsa_dist_pack_a2a(
                    out_r[:, 0], lse_r.squeeze(-1), send_bytes, world_size
                )
                a2a_plan.run()
                ops.dsa_dist_merge_packed_a2a(recv_bytes, merged_out, world_size)
        else:
            ops._dsa_cache_decode_preallocated(
                q,
                step_rank_topk,
                step_valid_lens,
                shared_host.tensor,
                device_pool,
                fresh_kv,
                host_locs,
                num_real,
                metadata_status,
                request_indices,
                step_seq_lens,
                cache_tokens,
                lru_slots,
                physical_slots,
                physical_topk,
                empty_metrics,
                status,
                out_buf,
                lse_buf,
                scheduler,
                splits,
                lse_accum,
                o_accum,
                0,
                softmax_scale,
            )
            if world_size > 1:
                ops.dsa_dist_pack_a2a(
                    out_buf[:, 0], lse_buf[:, 0], send_bytes, world_size
                )
                a2a_plan.run()
                ops.dsa_dist_merge_packed_a2a(recv_bytes, merged_out, world_size)

    # Initialize FlashMLASchedMeta eagerly once for gpu_resident and naive host_fetch
    if mode in ("gpu_resident", "host_fetch"):
        if mode == "host_fetch":
            naive_ops.naive_decode_fill(
                step_rank_topk,
                step_valid_lens,
                shared_host.tensor,
                device_pool,
                fresh_kv,
                host_locs,
                num_real,
                metadata_status,
                request_indices,
                step_seq_lens,
                physical_slots,
                physical_topk,
                status,
            )
        _, lse_probe = flash_mla_with_kvcache(
            q=q,
            k_cache=device_kv if mode == "gpu_resident" else device_pool_paged,
            block_table=None,
            cache_seqlens=None,
            head_dim_v=D_V,
            tile_scheduler_metadata=sched_meta,
            num_splits=None,
            softmax_scale=softmax_scale,
            causal=False,
            is_fp8_kvcache=True,
            indices=step_rank_topk if mode == "gpu_resident" else physical_topk,
        )
        assert lse_probe.squeeze(-1).is_contiguous(), "Expected contiguous [B, H_q] lse"
        torch.cuda.synchronize(device)

    # Warmup & capture CUDA Graph on a dedicated stream
    cap_stream = torch.cuda.Stream(device=device)
    cap_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(cap_stream):
        for _ in range(3):
            run_step()
    torch.cuda.current_stream(device).wait_stream(cap_stream)
    torch.cuda.synchronize(device)
    dist.barrier()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=cap_stream):
        run_step()
    torch.cuda.synchronize(device)
    dist.barrier()

    # Timed replay across trials
    trial_means_ms = []
    trial_medians_ms = []
    ev_starts = [torch.cuda.Event(enable_timing=True) for _ in range(measure_steps)]
    ev_ends = [torch.cuda.Event(enable_timing=True) for _ in range(measure_steps)]

    for tr in range(num_trials):
        rt_all, vl_all = trial_traces_gpu[tr]
        if mode != "gpu_resident":
            cache_tokens.fill_(-1)
            lru_slots.copy_(lru_init)
        torch.cuda.synchronize(device)
        dist.barrier()

        # Warmup LRU cache state
        for t in range(warmup_steps):
            step_rank_topk.copy_(rt_all[t])
            step_valid_lens.copy_(vl_all[t])
            step_seq_lens.fill_(start_pos + t + 1)
            graph.replay()
        torch.cuda.synchronize(device)
        dist.barrier()

        # Steady-state timed measurement (L2 flush + input copy + GPU barrier outside timing window)
        for i in range(measure_steps):
            t = warmup_steps + i
            step_rank_topk.copy_(rt_all[t])
            step_valid_lens.copy_(vl_all[t])
            step_seq_lens.fill_(start_pos + t + 1)
            l2_flush.zero_()
            gpu_barrier()
            ev_starts[i].record()
            graph.replay()
            ev_ends[i].record()
        torch.cuda.synchronize(device)

        if mode != "gpu_resident":
            st_max = int(status.max().item())
            if st_max != 0:
                raise RuntimeError(f"Decode cache fill error status={st_max}")

        step_ms = [ev_starts[i].elapsed_time(ev_ends[i]) for i in range(measure_steps)]
        trial_means_ms.append(float(np.mean(step_ms)))
        trial_medians_ms.append(float(np.median(step_ms)))

    # Probe exact steady-state hit rate on trial 0 (untimed)
    hit_rate_pct = None
    if mode == "host_fetch":
        hit_rate_pct = 0.0
    elif mode == "dsparse":
        rt_all, vl_all = trial_traces_gpu[0]
        cache_tokens.fill_(-1)
        lru_slots.copy_(lru_init)
        tot_hits = 0
        tot_misses = 0
        for t in range(total_steps):
            step_rank_topk.copy_(rt_all[t])
            step_valid_lens.copy_(vl_all[t])
            step_seq_lens.fill_(start_pos + t + 1)
            ops._dsa_cache_decode_fill(
                step_rank_topk,
                step_valid_lens,
                shared_host.tensor,
                device_pool,
                fresh_kv,
                host_locs,
                num_real,
                metadata_status,
                request_indices,
                step_seq_lens,
                cache_tokens,
                lru_slots,
                physical_slots,
                physical_topk,
                probe_metrics,
                status,
                0,
            )
            if t >= warmup_steps:
                m_cpu = probe_metrics.cpu()
                tot_hits += int(m_cpu[:, 0].sum().item())
                tot_misses += int(m_cpu[:, 1].sum().item())
        torch.cuda.synchronize(device)
        hit_rate_pct = 100.0 * tot_hits / max(1, tot_hits + tot_misses)

    local_mean = float(np.mean(trial_means_ms))
    local_median = float(np.mean(trial_medians_ms))
    gathered = [None for _ in range(world_size)]
    dist.all_gather_object(
        gathered,
        {"rank": rank, "mean_ms": local_mean, "median_ms": local_median, "hit_rate_pct": hit_rate_pct},
    )

    if shared_host is not None:
        shared_host.close()
    del graph, device_kv, trial_traces_gpu, l2_flush
    torch.cuda.empty_cache()

    max_mean_ms = max(g["mean_ms"] for g in gathered)
    avg_mean_ms = float(np.mean([g["mean_ms"] for g in gathered]))
    avg_hit = (
        float(np.mean([g["hit_rate_pct"] for g in gathered]))
        if hit_rate_pct is not None
        else None
    )
    return {
        "batch_size": batch_size,
        "world_size": world_size,
        "mode": mode,
        "num_trials": num_trials,
        "warmup_steps": warmup_steps,
        "measure_steps": measure_steps,
        "latency_ms": round(max_mean_ms, 5),
        "mean_across_ranks_ms": round(avg_mean_ms, 5),
        "hit_rate_pct": round(avg_hit, 2) if avg_hit is not None else None,
        "per_rank": gathered,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["gpu_resident", "host_fetch", "dsparse"])
    ap.add_argument("--batch-sizes", default="1,8,32")
    ap.add_argument("--warmup-steps", type=int, default=48)
    ap.add_argument("--measure-steps", type=int, default=400)
    ap.add_argument("--trace-dir", type=Path, default=DEFAULT_TRACE_DIR)
    ap.add_argument("--out-dir", type=Path, default=Path(os.environ.get("RESULTS_ROOT", "results")) / "figure13_figure14_figure15" / "scaling_decode")
    args = ap.parse_args()

    no_reuse_env = os.environ.get("DSPARSE_NO_DECODE_REUSE", "0") not in ("", "0")
    if args.mode == "host_fetch" and not no_reuse_env:
        raise RuntimeError("mode=host_fetch requires DSPARSE_NO_DECODE_REUSE=1")
    if args.mode == "dsparse" and no_reuse_env:
        raise RuntimeError("mode=dsparse requires DSPARSE_NO_DECODE_REUSE=0")

    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    pynccl_comm = PyNcclCommunicator(group=dist.group.WORLD, device=device) if world_size > 1 else None
    traces, weights, start_pos = load_real_traces(args.trace_dir)
    layer_schedule = build_weighted_layer_schedule(weights)

    batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    trials_by_bs = {1: 8, 8: 3, 32: 2}
    results = {}
    for bs in batch_sizes:
        n_trials = trials_by_bs.get(bs, 2)
        res = benchmark_batch_size(
            mode=args.mode,
            batch_size=bs,
            traces=traces,
            layer_schedule=layer_schedule,
            start_pos=start_pos,
            warmup_steps=args.warmup_steps,
            measure_steps=args.measure_steps,
            num_trials=n_trials,
            world_size=world_size,
            rank=rank,
            device=device,
            pynccl_comm=pynccl_comm,
        )
        results[str(bs)] = res
        if rank == 0:
            hr_str = f" hit={res['hit_rate_pct']:.2f}%" if res["hit_rate_pct"] is not None else ""
            print(
                f"[Decode Scaling] mode={args.mode:12s} W={world_size} B={bs:2d} "
                f"lat={res['latency_ms']*1000:.2f} us ({res['latency_ms']:.4f} ms){hr_str}",
                flush=True,
            )

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_path = args.out_dir / f"{args.mode}_w{world_size}.json"
        out_path.write_text(
            json.dumps(
                {
                    "mode": args.mode,
                    "world_size": world_size,
                    "context_len": MAX_CONTEXT,
                    "q_heads": Q_HEADS,
                    "k_topk": K_TOPK,
                    "decode_buffer_total": TOTAL_DECODE_BUF,
                    "results": results,
                },
                indent=2,
            )
            + "\n"
        )
        print(f"[SAVED] {out_path}", flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
