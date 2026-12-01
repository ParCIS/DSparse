#!/usr/bin/env python3
"""Section 9.4.3 Fig. D: Single-layer Distributed Indexer Scaling.

Benchmarks production GLM-5.2 Distributed Indexer (H^I=32, d^I=128, FP8 E4M3 + FP32 scales,
k=2048) with N=64 queries across L in {64K, 128K, 256K, 512K, 1M} and W in {1, 2, 4, 8}:
  - W=1 : deep_gemm.fp8_mqa_logits + fast_topk_v2 (strongest single-GPU baseline)
  - W>1 : deep_gemm.fp8_mqa_logits (on round-robin L/W shard)
          + dsa_dist_pack_local_topk_candidates
          + PyNccl all_to_all_single (real NVLink NCCL candidate exchange)
          + dsa_dist_select_global_topk

Flushes a 128 MB L2 buffer before every timed iteration to ensure realistic cold-HBM streaming.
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

import deep_gemm
import numpy as np
import torch
import torch.distributed as dist

from sgl_kernel import fast_topk_v2, flashmla_ops as _flashmla_ops  # noqa: F401
from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator
from sglang.srt.distributed.parallel_state import GraphAllToAllPlan
from distributed.dli.plan import build_dli_plan

H_INDEXER = 32
D_INDEXER = 128
K_TOPK = 2048


@torch.no_grad()
def benchmark_context_len(
    num_queries: int,
    context_len: int,
    warmup: int,
    iters: int,
    world_size: int,
    rank: int,
    device: torch.device,
    pynccl_comm: PyNcclCommunicator | None,
) -> dict:
    ops = torch.ops.sgl_kernel
    seq_lens_cpu = torch.full((num_queries,), context_len, dtype=torch.int32)
    dli = build_dli_plan(seq_lens_cpu, device, group=dist.group.WORLD)
    local_len = int(dli.local_token_counts[0].item())

    gen = torch.Generator(device=device).manual_seed(1337 + rank * 17 + context_len)
    q_fp8 = (
        torch.randn((num_queries, H_INDEXER, D_INDEXER), dtype=torch.bfloat16, device=device, generator=gen)
        * 0.5
    ).to(torch.float8_e4m3fn).contiguous()
    k_fp8 = (
        torch.randn((local_len, D_INDEXER), dtype=torch.bfloat16, device=device, generator=gen)
        * 0.5
    ).to(torch.float8_e4m3fn).contiguous()
    k_scale = (
        torch.rand((local_len,), dtype=torch.float32, device=device, generator=gen) * 0.8 + 0.6
    ).contiguous()
    kv_fp8 = (k_fp8, k_scale)
    weights = (
        torch.rand((num_queries, H_INDEXER), dtype=torch.float32, device=device, generator=gen) * 0.1 + 0.05
    ).contiguous()
    ks = torch.zeros((num_queries,), dtype=torch.int32, device=device)
    ke = torch.full((num_queries,), local_len, dtype=torch.int32, device=device)

    owner_score_starts = torch.zeros((num_queries,), dtype=torch.int32, device=device)
    score_positions = (
        rank + world_size * torch.arange(local_len, dtype=torch.int32, device=device)
    ).contiguous()
    send_offsets = (torch.arange(num_queries, dtype=torch.int32, device=device) * K_TOPK).contiguous()
    send_candidates = torch.empty((dli.candidates.total_send, 2), dtype=torch.int32, device=device)
    recv_candidates = (
        send_candidates
        if world_size == 1
        else torch.empty((dli.candidates.total_recv, 2), dtype=torch.int32, device=device)
    )
    owner_topk = torch.empty((dli.local_reducer_queries, K_TOPK), dtype=torch.int32, device=device)
    in_splits = list(dli.candidates.input_split_sizes)
    out_splits = list(dli.candidates.output_split_sizes)
    a2a_plan = None
    if world_size > 1:
        def _split_chunks(t: torch.Tensor, sizes: list[int]) -> tuple[torch.Tensor, ...]:
            off = 0
            res = []
            for sz in sizes:
                res.append(t.narrow(0, off, sz))
                off += sz
            return tuple(res)

        a2a_plan = GraphAllToAllPlan(
            communicator=pynccl_comm,
            input_chunks=_split_chunks(send_candidates, in_splits),
            output_chunks=_split_chunks(recv_candidates, out_splits),
            rank=rank,
        )

    l2_flush = torch.empty((128 * 1024 * 1024 // 4,), dtype=torch.int32, device=device)
    sync_scalar = torch.ones((1,), dtype=torch.int32, device=device)

    def gpu_barrier() -> None:
        if world_size > 1:
            with pynccl_comm.change_state(enable=True):
                pynccl_comm.all_reduce(sync_scalar, op=dist.ReduceOp.MAX)

    def run_dli_step() -> torch.Tensor:
        scores = deep_gemm.fp8_mqa_logits(
            q_fp8, kv_fp8, weights, ks, ke, clean_logits=False
        )
        if world_size == 1:
            return fast_topk_v2(scores, ke, K_TOPK)
        ops.dsa_dist_pack_local_topk_candidates(
            scores,
            dli.local_token_counts,
            owner_score_starts,
            score_positions,
            send_offsets,
            dli.candidates.candidate_lengths,
            send_candidates,
        )
        a2a_plan.run()
        ops.dsa_dist_select_global_topk(
            recv_candidates,
            dli.candidates.recv_offsets,
            dli.candidates.query_source_offsets,
            dli.candidates.query_candidate_lengths,
            owner_topk,
        )
        return owner_topk

    # Warmup & sanity check on capture stream, then capture CUDA Graph (eliminates Python ctypes launch stall)
    cap_stream = torch.cuda.Stream(device=device)
    cap_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(cap_stream):
        for _ in range(warmup):
            out_idx = run_dli_step()
    torch.cuda.current_stream(device).wait_stream(cap_stream)
    torch.cuda.synchronize(device)
    min_tok = int(out_idx.min().item())
    max_tok = int(out_idx.max().item())
    if min_tok < 0 or max_tok >= context_len:
        raise RuntimeError(f"Invalid topk token range [{min_tok}, {max_tok}] for L={context_len}")
    dist.barrier()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=cap_stream):
        run_dli_step()
    torch.cuda.synchronize(device)
    dist.barrier()

    # Main timed loop (L2 flush + GPU barrier outside timing window)
    ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        l2_flush.zero_()
        gpu_barrier()
        ev_s[i].record()
        graph.replay()
        ev_e[i].record()
    torch.cuda.synchronize(device)
    iter_ms = [ev_s[i].elapsed_time(ev_e[i]) for i in range(iters)]
    local_median_ms = float(np.median(iter_ms))
    local_mean_ms = float(np.mean(iter_ms))

    # Stage breakdown (15 iterations, eager with GPU barrier for diagnostic visibility)
    b_iters = min(15, iters)
    e0 = [torch.cuda.Event(enable_timing=True) for _ in range(b_iters)]
    e1 = [torch.cuda.Event(enable_timing=True) for _ in range(b_iters)]
    e2 = [torch.cuda.Event(enable_timing=True) for _ in range(b_iters)]
    e3 = [torch.cuda.Event(enable_timing=True) for _ in range(b_iters)]
    e4 = [torch.cuda.Event(enable_timing=True) for _ in range(b_iters)]
    for i in range(b_iters):
        l2_flush.zero_()
        gpu_barrier()
        e0[i].record()
        scores = deep_gemm.fp8_mqa_logits(
            q_fp8, kv_fp8, weights, ks, ke, clean_logits=False
        )
        e1[i].record()
        if world_size == 1:
            fast_topk_v2(scores, ke, K_TOPK)
            e2[i].record()
            e3[i].record()
            e4[i].record()
        else:
            ops.dsa_dist_pack_local_topk_candidates(
                scores,
                dli.local_token_counts,
                owner_score_starts,
                score_positions,
                send_offsets,
                dli.candidates.candidate_lengths,
                send_candidates,
            )
            e2[i].record()
            a2a_plan.run()
            e3[i].record()
            ops.dsa_dist_select_global_topk(
                recv_candidates,
                dli.candidates.recv_offsets,
                dli.candidates.query_source_offsets,
                dli.candidates.query_candidate_lengths,
                owner_topk,
            )
            e4[i].record()
    torch.cuda.synchronize(device)
    del graph
    score_ms = float(np.median([e0[i].elapsed_time(e1[i]) for i in range(b_iters)]))
    pack_or_topk_ms = float(np.median([e1[i].elapsed_time(e2[i]) for i in range(b_iters)]))
    a2a_ms = float(np.median([e2[i].elapsed_time(e3[i]) for i in range(b_iters)]))
    select_ms = float(np.median([e3[i].elapsed_time(e4[i]) for i in range(b_iters)]))

    gathered = [None for _ in range(world_size)]
    dist.all_gather_object(
        gathered,
        {
            "rank": rank,
            "median_ms": local_median_ms,
            "mean_ms": local_mean_ms,
            "score_ms": score_ms,
            "pack_or_topk_ms": pack_or_topk_ms,
            "a2a_ms": a2a_ms,
            "select_ms": select_ms,
        },
    )

    del q_fp8, k_fp8, k_scale, weights, send_candidates, recv_candidates, owner_topk, l2_flush
    torch.cuda.empty_cache()

    crit_ms = max(g["median_ms"] for g in gathered)
    return {
        "context_len": context_len,
        "num_queries": num_queries,
        "world_size": world_size,
        "latency_ms": round(crit_ms, 5),
        "mean_across_ranks_ms": round(float(np.mean([g["median_ms"] for g in gathered])), 5),
        "breakdown_ms": {
            "score": round(max(g["score_ms"] for g in gathered), 5),
            "pack_or_topk": round(max(g["pack_or_topk_ms"] for g in gathered), 5),
            "a2a": round(max(g["a2a_ms"] for g in gathered), 5),
            "select": round(max(g["select_ms"] for g in gathered), 5),
        },
        "per_rank": gathered,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-queries", type=int, default=64)
    ap.add_argument("--context-lens", default="65536,131072,262144,524288,1048576")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--out-dir", type=Path, default=Path(os.environ.get("RESULTS_ROOT", "results")) / "figure13_figure14_figure15" / "scaling_indexer")
    args = ap.parse_args()

    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    pynccl_comm = PyNcclCommunicator(group=dist.group.WORLD, device=device) if world_size > 1 else None
    context_lens = [int(x) for x in args.context_lens.split(",") if x.strip()]

    results = {}
    for ctx in context_lens:
        res = benchmark_context_len(
            num_queries=args.num_queries,
            context_len=ctx,
            warmup=args.warmup,
            iters=args.iters,
            world_size=world_size,
            rank=rank,
            device=device,
            pynccl_comm=pynccl_comm,
        )
        results[str(ctx)] = res
        if rank == 0:
            bd = res["breakdown_ms"]
            lbl = f"{ctx // 1048576}M" if ctx >= 1048576 else f"{ctx // 1024}K"
            print(
                f"[Indexer Scaling] W={world_size} N={args.num_queries} L={lbl:4s} "
                f"lat={res['latency_ms']:.4f} ms "
                f"(score={bd['score']:.3f} pack/topk={bd['pack_or_topk']:.3f} "
                f"a2a={bd['a2a']:.3f} sel={bd['select']:.3f})",
                flush=True,
            )

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_path = args.out_dir / f"indexer_w{world_size}.json"
        out_path.write_text(
            json.dumps(
                {
                    "world_size": world_size,
                    "num_queries": args.num_queries,
                    "h_indexer": H_INDEXER,
                    "d_indexer": D_INDEXER,
                    "k_topk": K_TOPK,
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
