#!/usr/bin/env python3
"""Section 9.4.2 Fig. C: Single-layer Host-Backed Sparse Attention Extend-Prefill Scaling.

Benchmarks production GLM-5.2 (H_q=64, D_qk=576, D_v=512, V_head=128, FP8 KV, k=2048)
single-layer extend-prefill attention across W in {1, 2, 4, 8} GPUs and
Extend in {2K, 4K, 8K} on an L=128K cached prefix:
  - gpu_resident : full 128K KV resident in HBM, sequence-parallel FlashMLA + W_vc + A2A
  - host_fetch   : DSPARSE_NO_PREFILL_REUSE=1, dsa_cache_prefill (no cross-round reuse/overlap) + W_vc + A2A
  - dsparse      : Round-wise KV reuse (16K dual-bank, double-buffered UVA) + Sequence Parallel + W_vc + A2A

Driven by all 21 real GLM-5.2 LongBench-v2 128K Top-k full layers (weighted by GLM-5.2's
78-layer weights [1, 1, 4, ..., 4] to yield the exact 78-layer mean single-layer latency).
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
from sglang.srt.layers.attention.dsa.dsa_distributed_prefill import _pynccl_all_to_all_single
from sglang.srt.layers.attention.dsa.host_kv_store import SharedRegisteredHostKV
from sglang.srt.layers.attention.dsa.quant_k_cache import quantize_k_cache_into
from dsa_cache.prefill import dsa_cache_prefill
from dsa_cache.state import DSAHostView
from dsa_cache.workspace import PrefillWorkspace
from distributed.mla.prefill import exchange_prefill_output

Q_HEADS = 64
D_QK = 576
D_V = 512
V_HEAD_DIM = 128
K_TOPK = 2048
BYTES_PER_TOKEN = 656
PAGE_SIZE = 64
PREFILL_ROUND_ROWS = 8
PREFIX_LEN = 131072  # 128K cached prefix
MAX_CONTEXT = PREFIX_LEN + 8192  # 128K prefix + up to 8K extend
DEFAULT_TRACE_DIR = Path(os.environ.get("TOPK_TRACE_DIR", "results/figure4_table3_figure6/topk_traces"))
NAIVE_HF_SO = Path(__file__).resolve().parent / "naive_host_fetch" / "naive_host_fetch.so"


def load_real_traces(trace_dir: Path) -> tuple[list[np.ndarray], list[int]]:
    """Load one real 128K trace from each of the 5 LongBench-v2 domains (even indices 0,2,4,6,8)."""
    prompt_dirs = sorted(
        p for p in trace_dir.iterdir()
        if p.is_dir() and (p / "128K" / "topk_idx.npy").exists()
    )
    if len(prompt_dirs) < 10:
        raise FileNotFoundError(f"Expected 10 128K traces under {trace_dir}, found {len(prompt_dirs)}")
    # Pick 1 representative document from each of the 5 distinct LongBench-v2 domains.
    selected = [prompt_dirs[i] for i in (0, 2, 4, 6, 8)]
    traces = []
    weights = None
    for pdir in selected:
        arr = np.load(pdir / "128K" / "topk_idx.npy")  # [21, 2048, 2048]
        meta = json.loads((pdir / "128K" / "meta.json").read_text())
        traces.append(arr)
        if weights is None:
            weights = list(meta["layer_weights"])
    return traces, weights


def make_quantized_pattern(n_rows: int, device: torch.device, seed: int = 42) -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(seed)
    k_nope = torch.randn((n_rows, 512), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    k_rope = torch.randn((n_rows, 64), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    packed = torch.empty((n_rows, BYTES_PER_TOKEN), dtype=torch.uint8, device=device)
    quantize_k_cache_into(k_nope, k_rope, packed)
    return packed


def build_doc_layer_topk_for_extend(
    doc_trace: np.ndarray, layer_idx: int, extend_len: int
) -> np.ndarray:
    """Construct [extend_len, 2048] homogeneous real 128K Top-k rows from one document & layer.

    Uses palindromic continuation [seg, seg[::-1], ...] so consecutive queries preserve real
    LongBench-v2 temporal locality with zero cross-document discontinuity or rank imbalance.
    """
    seg = doc_trace[layer_idx]  # [2048, 2048]
    seg_rev = seg[::-1]
    n_chunks = (extend_len + 2047) // 2048
    parts = [seg if (i % 2 == 0) else seg_rev for i in range(n_chunks)]
    return np.ascontiguousarray(np.concatenate(parts, axis=0)[:extend_len], dtype=np.int32)


@torch.no_grad()
def benchmark_extend_len(
    mode: str,
    extend_len: int,
    traces: list[np.ndarray],
    layer_weights: list[int],
    warmup: int,
    reps: int,
    world_size: int,
    rank: int,
    device: torch.device,
    pynccl_comm: PyNcclCommunicator | None,
    shared_host: SharedRegisteredHostKV | None,
    device_kv: torch.Tensor | None,
) -> dict:
    ops = torch.ops.sgl_kernel
    naive_ops = None
    if mode == "host_fetch":
        torch.ops.load_library(str(NAIVE_HF_SO))
        naive_ops = torch.ops.dsparse_naive_hf
    assert extend_len % world_size == 0
    local_q = extend_len // world_size
    softmax_scale = D_QK ** -0.5

    q = torch.randn((local_q, 1, Q_HEADS, D_QK), dtype=torch.bfloat16, device=device) * 0.1
    w_vc = torch.randn((Q_HEADS, D_V, V_HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.02
    proj_heads_first = torch.empty(
        (Q_HEADS, local_q, V_HEAD_DIM), dtype=torch.bfloat16, device=device
    )
    local_heads = Q_HEADS // world_size
    send_output = (
        torch.empty((world_size, local_q, local_heads, V_HEAD_DIM), dtype=torch.bfloat16, device=device)
        if world_size > 1
        else None
    )
    recv_output = (
        torch.empty((extend_len, local_heads, V_HEAD_DIM), dtype=torch.bfloat16, device=device)
        if world_size > 1
        else None
    )
    counts = [local_q] * world_size
    a2a_fn = (
        (
            lambda out, inp, *, output_split_sizes, input_split_sizes: _pynccl_all_to_all_single(
                pynccl_comm,
                out,
                inp,
                output_split_sizes=output_split_sizes,
                input_split_sizes=input_split_sizes,
            )
        )
        if world_size > 1
        else None
    )
    l2_flush = torch.empty((128 * 1024 * 1024 // 4,), dtype=torch.int32, device=device)

    if mode == "gpu_resident":
        sched_meta, _ = get_mla_metadata()
    else:
        max_rounds = (local_q + PREFILL_ROUND_ROWS - 1) // PREFILL_ROUND_ROWS
        workspace = PrefillWorkspace.allocate(
            device=device,
            max_context=MAX_CONTEXT,
            max_active_requests=1,
            max_q_rows=local_q,
            max_rounds=max_rounds,
            bank_capacity=16384,
        )
        host_locs = torch.arange(
            MAX_CONTEXT // PAGE_SIZE, dtype=torch.int32, device=device
        ).view(1, -1).contiguous()
        host_view = DSAHostView(
            host_locs=host_locs,
            host_ready_lens=torch.full((1, 1), MAX_CONTEXT, dtype=torch.int32, device=device),
            request_epoch=torch.ones(1, dtype=torch.int32, device=device),
            max_context=MAX_CONTEXT,
        )
        cu_seqlens_q = torch.tensor([0, local_q], dtype=torch.int32, device=device)
        request_indices = torch.zeros(1, dtype=torch.int32, device=device)
        expected_epochs = torch.ones(1, dtype=torch.int32, device=device)
        kv_len_val = PREFIX_LEN + local_q
        kv_lens = torch.tensor([kv_len_val], dtype=torch.int32, device=device)
        fresh_kv = make_quantized_pattern(local_q, device, seed=303 + rank)
        owner_out = torch.empty((local_q, 1, Q_HEADS, D_V), dtype=torch.bfloat16, device=device)
        owner_lse = torch.empty((local_q, 1, Q_HEADS), dtype=torch.float32, device=device)
        bank_flat = workspace.banks[0, 0]
        bank_paged = bank_flat.view(16384 // PAGE_SIZE, PAGE_SIZE, 1, BYTES_PER_TOKEN)
        naive_schedulers: dict[int, object] = {}

    def run_once(local_topk: torch.Tensor) -> None:
        if mode == "gpu_resident":
            out_r, _ = flash_mla_with_kvcache(
                q=q,
                k_cache=device_kv,
                block_table=None,
                cache_seqlens=None,
                head_dim_v=D_V,
                tile_scheduler_metadata=sched_meta,
                num_splits=None,
                softmax_scale=softmax_scale,
                causal=False,
                is_fp8_kvcache=True,
                indices=local_topk,
            )
            attn_out = out_r[:, 0]
        elif mode == "host_fetch":
            naive_ops.run_prefill_planner(
                local_topk,
                cu_seqlens_q,
                request_indices,
                expected_epochs,
                kv_lens,
                host_view.host_ready_lens,
                host_view.request_epoch,
                workspace.bank_token_to_slot[:1],
                workspace.bank_slot_to_token[:1],
                workspace.working_tokens[:1],
                workspace.missing_tokens[:1],
                workspace.lru_scratch[:1],
                workspace.chunk_bits,
                workspace.desired_bits,
                workspace.request_round_offsets_view(1, max_rounds),
                workspace.request_round_counts[:1],
                workspace.actual_rounds,
                workspace.kv_prepare_descriptors[: local_q * K_TOPK],
                workspace.round_kv_prepare_counts[:max_rounds],
                workspace.execution_round_offsets[: max_rounds + 1],
                workspace.execution_row_ids[:local_q],
                workspace.physical_remap[:local_q],
                workspace.compact_remap_scratch[:local_q],
                workspace.phase_state,
                workspace.status[:1],
                kv_len_val,
                max_rounds,
                0,
            )
            meta = (
                torch.cat(
                    (
                        workspace.actual_rounds,
                        workspace.execution_round_offsets[: max_rounds + 1],
                    )
                )
                .cpu()
                .tolist()
            )
            rounds = meta[0]
            offsets = meta[1:]
            for r_idx in range(rounds):
                lo, hi = offsets[r_idx], offsets[r_idx + 1]
                naive_ops.naive_prefill_fill(
                    workspace.kv_prepare_descriptors[: local_q * K_TOPK],
                    workspace.round_kv_prepare_counts[:max_rounds],
                    workspace.execution_round_offsets[: max_rounds + 1],
                    host_locs,
                    shared_host.tensor,
                    fresh_kv,
                    bank_flat,
                    workspace.status[:1],
                    r_idx,
                )
                sched = naive_schedulers.setdefault(hi - lo, get_mla_metadata()[0])
                out_r, _ = flash_mla_with_kvcache(
                    q=q[lo:hi],
                    k_cache=bank_paged,
                    block_table=None,
                    cache_seqlens=None,
                    head_dim_v=D_V,
                    tile_scheduler_metadata=sched,
                    num_splits=None,
                    softmax_scale=softmax_scale,
                    causal=False,
                    is_fp8_kvcache=True,
                    indices=workspace.physical_remap[lo:hi],
                )
                owner_out[lo:hi].copy_(out_r)
            attn_out = owner_out[:, 0]
        else:
            res = dsa_cache_prefill(
                host_view,
                workspace,
                local_topk,
                q,
                shared_host.tensor,
                cu_seqlens_q,
                request_indices,
                expected_epochs,
                kv_lens,
                owner_out,
                owner_lse,
                max_seqlen_q=local_q,
                max_seqlen_k=kv_len_val,
                layer_id=0,
                fresh_kv=fresh_kv,
                softmax_scale=softmax_scale,
                reuse_plan=False,
                ops=ops,
            )
            attn_out = res.out[:, 0]

        torch.bmm(attn_out.transpose(0, 1), w_vc, out=proj_heads_first)
        if world_size > 1:
            exchange_prefill_output(
                proj_heads_first,
                counts,
                group=dist.group.WORLD,
                recv_output=recv_output,
                send_output=send_output,
                heads_first=True,
                all_to_all_fn=a2a_fn,
            )

    per_layer_ms = []
    per_layer_rounds = []
    ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]

    for lidx in range(len(layer_weights)):
        doc_ms = []
        doc_rounds = []
        for doc_trace in traces:
            full_topk = build_doc_layer_topk_for_extend(doc_trace, lidx, extend_len)
            local_np = full_topk[rank * local_q : (rank + 1) * local_q]
            local_topk = torch.from_numpy(np.ascontiguousarray(local_np)).to(
                device, dtype=torch.int32
            ).unsqueeze(1).contiguous()

            # Warmup
            for _ in range(warmup):
                run_once(local_topk)
            torch.cuda.synchronize(device)
            if mode != "gpu_resident":
                st = int(workspace.status[0].item())
                if st != 0:
                    raise RuntimeError(f"Prefill error status={st} on layer {lidx}")
                doc_rounds.append(int(workspace.actual_rounds[0].item()))
            dist.barrier()

            # Timed reps (L2 flush outside timing window)
            for r in range(reps):
                l2_flush.zero_()
                ev_s[r].record()
                run_once(local_topk)
                ev_e[r].record()
            torch.cuda.synchronize(device)

            rep_ms = [ev_s[r].elapsed_time(ev_e[r]) for r in range(reps)]
            doc_ms.append(float(np.median(rep_ms)))
            del local_topk
        per_layer_ms.append(float(np.mean(doc_ms)))
        if doc_rounds:
            per_layer_rounds.append(float(np.mean(doc_rounds)))

    weights_arr = np.asarray(layer_weights, dtype=np.float64)
    local_weighted_ms = float(np.sum(np.asarray(per_layer_ms) * weights_arr) / weights_arr.sum())
    local_weighted_rounds = (
        float(np.sum(np.asarray(per_layer_rounds) * weights_arr) / weights_arr.sum())
        if per_layer_rounds
        else None
    )

    gathered = [None for _ in range(world_size)]
    dist.all_gather_object(
        gathered,
        {
            "rank": rank,
            "weighted_ms": local_weighted_ms,
            "weighted_rounds": local_weighted_rounds,
        },
    )

    del l2_flush, q, w_vc, proj_heads_first, send_output, recv_output
    if mode != "gpu_resident":
        del workspace, owner_out, owner_lse, fresh_kv
    torch.cuda.empty_cache()

    crit_ms = max(g["weighted_ms"] for g in gathered)
    mean_rank_ms = float(np.mean([g["weighted_ms"] for g in gathered]))
    mean_rounds = (
        float(np.mean([g["weighted_rounds"] for g in gathered]))
        if local_weighted_rounds is not None
        else None
    )
    return {
        "extend_len": extend_len,
        "world_size": world_size,
        "mode": mode,
        "latency_ms": round(crit_ms, 5),
        "mean_across_ranks_ms": round(mean_rank_ms, 5),
        "weighted_rounds": round(mean_rounds, 2) if mean_rounds is not None else None,
        "per_rank": gathered,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["gpu_resident", "host_fetch", "dsparse"])
    ap.add_argument("--extend-lens", default="2048,4096,8192")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--trace-dir", type=Path, default=DEFAULT_TRACE_DIR)
    ap.add_argument("--out-dir", type=Path, default=Path(os.environ.get("RESULTS_ROOT", "results")) / "figure13_figure14_figure15" / "scaling_prefill")
    args = ap.parse_args()

    no_reuse_env = os.environ.get("DSPARSE_NO_PREFILL_REUSE", "0") not in ("", "0")
    if args.mode == "host_fetch" and not no_reuse_env:
        raise RuntimeError("mode=host_fetch requires DSPARSE_NO_PREFILL_REUSE=1")
    if args.mode == "dsparse" and no_reuse_env:
        raise RuntimeError("mode=dsparse requires DSPARSE_NO_PREFILL_REUSE=0")

    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    pynccl_comm = PyNcclCommunicator(group=dist.group.WORLD, device=device) if world_size > 1 else None
    ops = torch.ops.sgl_kernel
    traces, layer_weights = load_real_traces(args.trace_dir)

    # Allocate backing 128K KV once across all extend lengths
    pattern_gpu = make_quantized_pattern(4096, device, seed=2026)
    shared_host = None
    device_kv = None
    if args.mode == "gpu_resident":
        device_kv = torch.empty(
            (MAX_CONTEXT // PAGE_SIZE, PAGE_SIZE, 1, BYTES_PER_TOKEN),
            dtype=torch.uint8,
            device=device,
        )
        flat_kv = device_kv.view(-1, BYTES_PER_TOKEN)
        for lo in range(0, MAX_CONTEXT, 4096):
            hi = min(lo + 4096, MAX_CONTEXT)
            flat_kv[lo:hi].copy_(pattern_gpu[: hi - lo])
    else:
        shared_host = SharedRegisteredHostKV(
            MAX_CONTEXT,
            group=dist.group.WORLD,
            ops=ops,
            prefix=f"dsparse-pref-{args.mode}-w{world_size}",
        )
        if rank == 0:
            pat_cpu = pattern_gpu.cpu()
            for lo in range(0, MAX_CONTEXT, 4096):
                hi = min(lo + 4096, MAX_CONTEXT)
                shared_host.tensor[lo:hi].copy_(pat_cpu[: hi - lo])
            del pat_cpu
        dist.barrier()
    del pattern_gpu

    extend_lens = [int(x) for x in args.extend_lens.split(",") if x.strip()]
    results = {}
    for ext in extend_lens:
        res = benchmark_extend_len(
            mode=args.mode,
            extend_len=ext,
            traces=traces,
            layer_weights=layer_weights,
            warmup=args.warmup,
            reps=args.reps,
            world_size=world_size,
            rank=rank,
            device=device,
            pynccl_comm=pynccl_comm,
            shared_host=shared_host,
            device_kv=device_kv,
        )
        results[str(ext)] = res
        if rank == 0:
            rd_str = f" rounds={res['weighted_rounds']:.2f}" if res["weighted_rounds"] is not None else ""
            print(
                f"[Prefill Scaling] mode={args.mode:12s} W={world_size} Ext={ext//1024}K "
                f"lat={res['latency_ms']:.4f} ms{rd_str}",
                flush=True,
            )

    if shared_host is not None:
        shared_host.close()

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_path = args.out_dir / f"{args.mode}_w{world_size}.json"
        out_path.write_text(
            json.dumps(
                {
                    "mode": args.mode,
                    "world_size": world_size,
                    "prefix_len": PREFIX_LEN,
                    "max_context": MAX_CONTEXT,
                    "q_heads": Q_HEADS,
                    "k_topk": K_TOPK,
                    "bank_capacity": 16384,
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
