"""SGLang glue for the native query-owned distributed Prefill path.

Calls ``torch.ops.sgl_kernel`` directly using the op-free planning and workspace
modules in ``distributed.*`` / ``dsa_cache.*`` without importing the standalone
``flash_mla`` extension. The five stages per layer:

1. stage this rank's fresh-KV fragment rows to Host (disjoint, no publish);
2. all_reduce(host_status, MAX) + publish the fragment rows' readiness;
3. DLI: exchange the candidate buffer populated by bounded scorer slabs,
   then select exact owner TopK;
4. owner attention over Host UVA / fresh / bank KV (``dsa_cache_prefill``);
5. full ``W_vc`` projection (SGLang-owned kernel) + query-to-head A2A.

For W2/W4/W8, the per-layer host-status all_reduce and both A2As run on the
NCCL device group on the forward stream (component contract, dist-dsa-cache
overview 6.4). W1 consumes local candidates and returns local projected output,
so stages 2, 3 and 5 perform no collective.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Callable, Optional

import torch
import torch.distributed as dist
from distributed import prefill_plan as _prefill_plan
from distributed.dli.plan import (
    DLI_INVALID_SCORE_BITS,
    DLI_TOPK,
    PrefillDLIWorkspace,
)
from distributed.mla import prefill as _mla_prefill
from distributed.prefill_plan import _MAX_LOCAL_QUERY_ROWS
from dsa_cache import host as _dsa_cache_host
from dsa_cache import prefill as _dsa_cache_prefill
from dsa_cache.workspace import PrefillWorkspace

from sglang.srt.layers.attention.dsa.dsa_constants import (
    BYTES_PER_TOKEN,
    D_QK,
    D_V,
    PAGE_SIZE,
    PREFILL_ROUND_ROWS,
)

if TYPE_CHECKING:
    from sglang.srt.layers.attention.dsa.dsa_cache_coordinator import (
        DSACacheCoordinator,
    )

# Cap each Prefill FP32 logits slab at 1 GiB so TP-sharded scoring stays above
# DeepGEMM's 512-row SM-wave threshold (even at 1M TP2, K_local=512K -> 512 rows)
# while avoiding the 2-8 GiB OOM of fixed 4096-row slabs.
PREFILL_LOGITS_BUDGET_BYTES = 1 << 30


def compute_prefill_score_block_rows(
    global_rows: int,
    total_owner_k: int,
    budget_bytes: int = PREFILL_LOGITS_BUDGET_BYTES,
) -> int:
    """Size Prefill scorer slabs from TP-sharded local K width and HBM budget."""

    if global_rows <= 0 or total_owner_k <= 0:
        return max(1, global_rows)
    bytes_per_row = total_owner_k * 4  # FP32 logits
    max_rows = max(1, budget_bytes // bytes_per_row)
    if max_rows >= global_rows:
        return global_rows
    if max_rows >= 256:
        max_rows = (max_rows // 256) * 256
    return max(1, min(max_rows, global_rows))


def _get_pynccl_comm(collective_group):
    """Return an available PyNcclCommunicator from collective_group, if any."""
    comm = getattr(collective_group, "pynccl_comm", None)
    if comm is not None and getattr(comm, "available", False):
        return comm
    return None


def _pynccl_all_to_all_single(
    pynccl_comm,
    output: torch.Tensor,
    input: torch.Tensor,
    *,
    output_split_sizes: list[int],
    input_split_sizes: list[int],
) -> None:
    """Variable-split all_to_all_single on an existing PyNccl communicator.

    Reuses the Decode graph's PyNccl communicator instead of triggering a
    second set of NCCL P2P channels (~2.7 GiB/GPU on 8xH100) on PyTorch's
    ProcessGroupNCCL.
    """
    rank = pynccl_comm.rank
    in_offset = 0
    out_offset = 0
    self_in = None
    self_out = None
    with pynccl_comm.change_state(enable=True):
        pynccl_comm.group_start()
        for peer, (in_sz, out_sz) in enumerate(
            zip(input_split_sizes, output_split_sizes)
        ):
            in_chunk = input.narrow(0, in_offset, in_sz)
            out_chunk = output.narrow(0, out_offset, out_sz)
            in_offset += in_sz
            out_offset += out_sz
            if peer == rank:
                self_in = in_chunk
                self_out = out_chunk
                continue
            if in_chunk.numel():
                pynccl_comm.send(in_chunk, peer)
            if out_chunk.numel():
                pynccl_comm.recv(out_chunk, peer)
        pynccl_comm.group_end()
    if self_in is not None and self_in.numel():
        self_out.copy_(self_in)


class DSADistributedPrefillState:
    """One distributed prefill step: plan + workspace bound to coordinator state."""

    def __init__(
        self,
        plan,
        workspace,
        host,
        host_pool,
        group,
        owner_score_starts,
        score_positions,
        fresh_kv,
        full_q,
        proj_heads_first,
        send_output,
        score_block_send_offsets,
        accum_host_status: torch.Tensor,
        accum_attn_status: torch.Tensor,
    ):
        self.plan = plan
        self.workspace = workspace
        self.host = host
        self.host_pool = host_pool
        self.group = group
        self.accum_host_status = accum_host_status
        self.accum_attn_status = accum_attn_status
        self.host_status_last: Optional[torch.Tensor] = None
        self.attention_status: Optional[torch.Tensor] = None
        self.plan_ready: bool = False
        # Contiguous gathered-K score addressing: query row i scores columns
        # [owner_score_starts[i], owner_score_ends[i]) of the per-layer
        # gathered owner K buffer, where column c maps to score_positions[c].
        self.owner_score_starts = owner_score_starts
        self.owner_score_ends: Optional[torch.Tensor] = None
        self.score_positions = score_positions
        self.score_block_rows = plan.global_query_count
        self.fresh_kv = fresh_kv
        self.full_q = full_q
        self.proj_heads_first = proj_heads_first
        self.send_output = send_output
        self.score_block_send_offsets = score_block_send_offsets
        if host.host_locs.device.type == "cuda":
            self.query_seq_lens = (
                plan.sequence_lengths_cpu.pin_memory().to(
                    host.host_locs.device, non_blocking=True
                )
            )
        else:
            self.query_seq_lens = plan.sequence_lengths_cpu.to(host.host_locs.device)
        self.req_page_table: Optional[torch.Tensor] = None
        self.req_owner_lens: Optional[torch.Tensor] = None
        self.total_owner_k: int = 0
        self.max_owner_k: int = 0
        self.index_owner_rows: Optional[torch.Tensor] = None
        self.index_owner_positions: Optional[torch.Tensor] = None
        self.index_store_locs: Optional[torch.Tensor] = None


class DSADistributedPrefillExecutor:
    """Builds plans, serves workspace views, and runs the five-stage path."""

    def __init__(self, coordinator: DSACacheCoordinator) -> None:
        self.coordinator = coordinator
        # Big G- or row-driven buffers are STATIC (allocated once on the
        # first step; every step binds zero-copy exact-shape views).
        # PrefillWorkspace uses flat contiguous views for banks and round
        # offsets, so one monotonically-growing high-water-mark workspace
        # serves all variable shapes without LRU cache thrashing or 4x HBM.
        self._static_buffers: Optional[object] = None
        self._cache_workspace_instance: Optional[PrefillWorkspace] = None

    def _allocate_static_buffers(self, world_size: int):
        # The configured chunk is the scheduler's global query-row bound.
        # Keep the native 8192 rows/rank contract as a validation ceiling,
        # rather than allocating every server at that ceiling. Static-capacity
        # buffers stay one-dimensionally sliceable because run_layer's
        # collectives validate exact numels/shapes.
        device = self.coordinator.device
        max_global_rows = self.coordinator.distributed_prefill_chunk_size
        max_local_rows = (max_global_rows + world_size - 1) // world_size
        if max_local_rows > _MAX_LOCAL_QUERY_ROWS:
            raise ValueError(
                "distributed Prefill chunk exceeds the native 8192 rows/rank cap"
            )
        q_heads = self.coordinator.q_heads
        v_head_dim = self.coordinator.v_head_dim
        owner_capacity = self.coordinator.owner_pages_per_slot * PAGE_SIZE
        send_candidates = torch.empty(
            (max_global_rows * DLI_TOPK, 2),
            dtype=torch.int32,
            device=device,
        )
        return SimpleNamespace(
            dli=PrefillDLIWorkspace(
                send_candidates=send_candidates,
                recv_candidates=(
                    send_candidates
                    if world_size == 1
                    else torch.empty(
                        (max_global_rows * DLI_TOPK, 2),
                        dtype=torch.int32,
                        device=device,
                    )
                ),
            ),
            owner_score_starts=torch.zeros(
                max_global_rows, dtype=torch.int32, device=device
            ),
            score_positions=self.coordinator.rank
            + world_size
            * torch.arange(owner_capacity, dtype=torch.int32, device=device),
            fresh_kv=torch.empty(
                (max_local_rows, BYTES_PER_TOKEN), dtype=torch.uint8, device=device
            ),
            full_q=torch.empty(
                (max_local_rows, q_heads, D_QK),
                dtype=torch.bfloat16,
                device=device,
            ),
            proj_heads_first_flat=torch.empty(
                q_heads * max_local_rows * v_head_dim,
                dtype=torch.bfloat16,
                device=device,
            ),
            send_output_flat=(
                None
                if world_size == 1
                else torch.empty(
                    q_heads * max_local_rows * v_head_dim,
                    dtype=torch.bfloat16,
                    device=device,
                )
            ),
            score_block_send_offsets=torch.arange(
                max_global_rows, dtype=torch.int32, device=device
            )
            * DLI_TOPK,
            host_status=torch.empty(1, dtype=torch.int32, device=device),
            accum_host_status=torch.zeros(1, dtype=torch.int32, device=device),
            accum_attn_status=torch.zeros(1, dtype=torch.int32, device=device),
            owner_topk=torch.empty(
                (max_local_rows, 1, DLI_TOPK), dtype=torch.int32, device=device
            ),
            owner_out=torch.empty(
                (max_local_rows, 1, q_heads, D_V),
                dtype=torch.bfloat16,
                device=device,
            ),
            owner_lse=torch.empty(
                (max_local_rows, 1, q_heads), dtype=torch.float32, device=device
            ),
            recv_output=(
                None
                if world_size == 1
                else torch.empty(
                    (max_global_rows, q_heads // world_size, v_head_dim),
                    dtype=torch.bfloat16,
                    device=device,
                )
            ),
        )

    def _cache_workspace(self, plan) -> PrefillWorkspace:
        needed_n = max(1, plan.local_request_count)
        needed_q = max(1, plan.local_query_count)
        needed_rounds = max(
            1,
            (max(1, plan.local_max_seqlen_q) + PREFILL_ROUND_ROWS - 1)
            // PREFILL_ROUND_ROWS,
        )
        launch_words = (max(1, plan.local_max_seqlen_k) + 31) // 32
        needed_bitset_words = needed_n * needed_rounds * launch_words
        workspace = self._cache_workspace_instance
        if (
            workspace is not None
            and workspace.max_active_requests >= needed_n
            and workspace.max_q_rows >= needed_q
            and workspace.max_rounds >= needed_rounds
            and workspace.chunk_bits.numel() >= needed_bitset_words
        ):
            return workspace
        new_n = max(needed_n, workspace.max_active_requests if workspace is not None else 0)
        new_q = max(needed_q, workspace.max_q_rows if workspace is not None else 0)
        new_rounds = max(needed_rounds, workspace.max_rounds if workspace is not None else 0)
        new_bitset_words = max(
            needed_bitset_words,
            workspace.chunk_bits.numel() if workspace is not None else 0,
        )
        # Drop the old reference before allocating so peak HBM never holds two
        # PrefillWorkspaces simultaneously.
        self._cache_workspace_instance = None
        del workspace
        workspace = PrefillWorkspace.allocate(
            device=self.coordinator.device,
            max_context=self.coordinator.max_context,
            max_active_requests=new_n,
            max_q_rows=new_q,
            max_rounds=new_rounds,
            bitset_words_capacity=new_bitset_words,
        )
        self._cache_workspace_instance = workspace
        return workspace

    def prepare_step(
        self,
        prefix_lens_cpu: torch.Tensor,
        extend_lens_cpu: torch.Tensor,
        request_slots: torch.Tensor,
        expected_epochs: torch.Tensor,
        request_slots_cpu: Optional[torch.Tensor] = None,
    ) -> DSADistributedPrefillState:
        plan = _prefill_plan.build_distributed_prefill_plan(
            prefix_lens_cpu,
            extend_lens_cpu,
            request_slots,
            expected_epochs,
            q_heads=self.coordinator.q_heads,
            v_head_dim=self.coordinator.v_head_dim,
            max_context=self.coordinator.max_context,
            device=self.coordinator.device,
            group=self.coordinator.group,
            include_dli=True,
            request_indices_cpu=request_slots_cpu,
            world_size=self.coordinator.world_size,
            rank=self.coordinator.rank,
        )
        if plan.global_query_count > self.coordinator.distributed_prefill_chunk_size:
            raise RuntimeError(
                "distributed Prefill plan exceeds the configured chunk capacity: "
                f"rows={plan.global_query_count}, "
                f"capacity={self.coordinator.distributed_prefill_chunk_size}"
            )
        if self._static_buffers is None:
            self._static_buffers = self._allocate_static_buffers(plan.world_size)
        static = self._static_buffers
        # Exact-shape views for this step.  all_to_all_single validates the
        # recv/send numels against the split sums, and the prefill wrapper
        # and exchange validate owner_topk/out/lse/recv_output row counts,
        # so every rows-driven buffer is sliced to the plan's actual counts;
        # the capacity storage underneath stays static.
        local_rows = plan.local_query_count
        global_rows = plan.global_query_count
        workspace = _prefill_plan.DistributedPrefillWorkspace(
            dli=(
                PrefillDLIWorkspace(
                    send_candidates=static.dli.send_candidates[
                        : plan.dli.candidates.total_send
                    ],
                    recv_candidates=static.dli.recv_candidates[
                        : plan.dli.candidates.total_recv
                    ],
                )
                if plan.dli is not None
                else None
            ),
            cache=self._cache_workspace(plan),
            host_status=static.host_status,
            owner_topk=static.owner_topk[:local_rows],
            owner_out=static.owner_out[:local_rows],
            owner_lse=static.owner_lse[:local_rows],
            recv_output=(
                None if plan.world_size == 1 else static.recv_output[:global_rows]
            ),
        )
        q_heads = self.coordinator.q_heads
        v_head_dim = self.coordinator.v_head_dim
        local_heads = q_heads // plan.world_size
        proj_numel = q_heads * local_rows * v_head_dim
        proj_heads_first = static.proj_heads_first_flat[:proj_numel].view(
            q_heads, local_rows, v_head_dim
        )
        send_output = (
            None
            if plan.world_size == 1 or static.send_output_flat is None
            else static.send_output_flat[:proj_numel].view(
                plan.world_size, local_rows, local_heads, v_head_dim
            )
        )
        static.accum_host_status.zero_()
        static.accum_attn_status.zero_()
        return DSADistributedPrefillState(
            plan,
            workspace,
            self.coordinator.host,
            self.coordinator.host_pool,
            self.coordinator.group,
            static.owner_score_starts[:global_rows],
            static.score_positions,
            static.fresh_kv[:local_rows],
            static.full_q[:local_rows],
            proj_heads_first,
            send_output,
            static.score_block_send_offsets,
            static.accum_host_status,
            static.accum_attn_status,
        )

    def clear_empty_candidates(self, state: DSADistributedPrefillState) -> None:
        """Fill the candidate buffer with invalid sentinels when this rank owns zero K."""

        send_candidates = state.workspace.dli.send_candidates
        if send_candidates.numel():
            send_candidates[:, 0].fill_(DLI_INVALID_SCORE_BITS)
            send_candidates[:, 1].fill_(-1)

    def pack_score_block(
        self,
        state: DSADistributedPrefillState,
        scores: torch.Tensor,
        query_offset: int,
    ) -> None:
        """Pack one scorer slab directly into its final candidate slice."""

        dli = state.plan.dli
        dli_ws = state.workspace.dli
        block_rows = scores.size(0)
        query_end = query_offset + block_rows
        send_begin = query_offset * DLI_TOPK
        send_end = query_end * DLI_TOPK
        torch.ops.sgl_kernel.dsa_dist_pack_local_topk_candidates(
            scores,
            dli.local_token_counts[query_offset:query_end],
            state.owner_score_starts[query_offset:query_end],
            state.score_positions,
            state.score_block_send_offsets[:block_rows],
            dli.candidates.candidate_lengths[query_offset:query_end],
            dli_ws.send_candidates[send_begin:send_end],
        )

    # ------------------------------------------------------------------
    # Five-stage layer execution (all on the current forward stream)
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def run_layer(
        self,
        state: DSADistributedPrefillState,
        layer_id: int,
        local_q: torch.Tensor,
        local_fresh_kv: torch.Tensor,
        project_full_v: Callable[[torch.Tensor], torch.Tensor],
        *,
        reuse_selection: bool = False,
        softmax_scale: float,
    ) -> torch.Tensor:
        """Run one layer's distributed prefill; returns this rank's
        ``[total_queries, q_heads // world_size, v_head_dim]`` local-head output.

        ``local_q`` is the raw full-Q for this rank's owned rows,
        ``[local_query_count, q_heads, D_QK]`` BF16.  ``reuse_selection`` mirrors
        the Decode contract for model-declared skip-Indexer layers: the DLI
        exchange is skipped and the previous layer's ``owner_topk`` stays in
        the (shape-cached) workspace; Host staging and owner attention still
        run for the layer.
        """
        plan = state.plan
        workspace = state.workspace
        ops = torch.ops.sgl_kernel
        group = state.group
        pynccl_comm = _get_pynccl_comm(getattr(self.coordinator, "collective_group", None))

        # (1) Stage this rank's fresh-KV fragment rows (disjoint, no publish).
        # In TP head-parallel ablation mode (world_size == 1, host_writer_world_size > 1),
        # all TP ranks share one host KV pool and hold identical local_fresh_kv; partition
        # host writes by layer across ranks (matching finish_decode_step) to avoid 8-way
        # concurrent PCIe write contention on the exact same host addresses.
        should_stage_host = (
            plan.world_size > 1
            or self.coordinator.host_writer_world_size <= 1
            or (layer_id % self.coordinator.host_writer_world_size)
            == self.coordinator.host_writer_rank
        )
        if should_stage_host:
            _dsa_cache_host.stage_fresh_kv_to_host_batch(
                state.host,
                local_fresh_kv,
                state.host_pool[layer_id],
                workspace.host_status,
                plan.request_indices,
                plan.expected_epochs,
                plan.prefix_lens,
                plan.final_kv_lens,
                plan.local_cu_seqlens_q,
                plan.local_request_indices,
                plan.local_expected_epochs,
                plan.local_fragment_kv_lens,
                layer_id=layer_id,
                ops=ops,
            )
        else:
            workspace.host_status.zero_()
        # (2) Join across ranks, then publish the staged fragment rows. W1 owns
        # every row locally and publishes without a size-one collective.
        if plan.world_size > 1:
            if pynccl_comm is not None:
                with pynccl_comm.change_state(enable=True):
                    pynccl_comm.all_reduce(
                        workspace.host_status, op=dist.ReduceOp.MAX
                    )
            else:
                dist.all_reduce(
                    workspace.host_status, op=dist.ReduceOp.MAX, group=group
                )
        torch.maximum(
            state.accum_host_status,
            workspace.host_status,
            out=state.accum_host_status,
        )
        _dsa_cache_host.publish_host_ready_batch(
            state.host,
            workspace.host_status,
            plan.request_indices,
            plan.final_kv_lens,
            layer_id=layer_id,
            ops=ops,
        )

        # (3) DLI: scorer slabs already populated the final candidate buffer.
        # Exchange it once, then select exact owner TopK.
        dli = plan.dli
        dli_ws = workspace.dli
        if not reuse_selection and not getattr(state, "replicated_indexer_done", False):
            candidates = dli_ws.send_candidates
            if plan.world_size > 1:
                if pynccl_comm is not None:
                    _pynccl_all_to_all_single(
                        pynccl_comm,
                        dli_ws.recv_candidates,
                        dli_ws.send_candidates,
                        output_split_sizes=list(dli.candidates.output_split_sizes),
                        input_split_sizes=list(dli.candidates.input_split_sizes),
                    )
                else:
                    dist.all_to_all_single(
                        dli_ws.recv_candidates,
                        dli_ws.send_candidates,
                        output_split_sizes=list(dli.candidates.output_split_sizes),
                        input_split_sizes=list(dli.candidates.input_split_sizes),
                        group=group,
                    )
                candidates = dli_ws.recv_candidates
            ops.dsa_dist_select_global_topk(
                candidates,
                dli.candidates.recv_offsets,
                dli.candidates.query_source_offsets,
                dli.candidates.query_candidate_lengths,
                workspace.owner_topk[:, 0],
            )

        # (4) Owner attention over Host UVA / fresh / bank KV.
        # On skip-Indexer layers where an earlier layer in this step has
        # already planned the exact same logical TopK, skip the 6-kernel
        # Planner and reuse its read-only schedule/descriptors/remap.
        if plan.local_query_count:
            reuse_plan = bool(reuse_selection and state.plan_ready)
            cache_result = _dsa_cache_prefill.dsa_cache_prefill(
                state.host,
                workspace.cache,
                workspace.owner_topk,
                local_q.unsqueeze(1),
                state.host_pool[layer_id],
                plan.local_cu_seqlens_q,
                plan.local_request_indices,
                plan.local_expected_epochs,
                plan.local_fragment_kv_lens,
                workspace.owner_out,
                workspace.owner_lse,
                max_seqlen_q=plan.local_max_seqlen_q,
                max_seqlen_k=plan.local_max_seqlen_k,
                layer_id=layer_id,
                fresh_kv=local_fresh_kv,
                softmax_scale=softmax_scale,
                reuse_plan=reuse_plan,
                ops=ops,
            )
            if not reuse_plan:
                state.plan_ready = True
            attn_err = (
                cache_result.status
                if cache_result.status.numel() == 1
                else cache_result.status.amax().view(1)
            )
            torch.maximum(
                state.accum_attn_status, attn_err, out=state.accum_attn_status
            )
            state.attention_status = state.accum_attn_status
        else:
            state.attention_status = state.accum_attn_status

        # (5) Full W_vc projection (SGLang production kernel) + A2A.
        # Keep the projection in heads-first [H_Q, local_q, D_OUT] order when
        # supported by the projector so exchange_prefill_output packs directly
        # into the static send buffer in one pass instead of transposing twice.
        heads_first = bool(getattr(project_full_v, "_supports_heads_first_out", False))
        if plan.local_query_count:
            if heads_first:
                projected = project_full_v(
                    workspace.owner_out[:, 0],
                    heads_first_out=True,
                    out_buf=state.proj_heads_first,
                )
            else:
                projected = project_full_v(workspace.owner_out[:, 0])
        else:
            # A ragged chunk can leave a rank with zero owned rows; the
            # production projector is not exercised on empty inputs.
            projected = workspace.owner_out.new_empty(
                (self.coordinator.q_heads, 0, self.coordinator.v_head_dim)
                if heads_first
                else (0, self.coordinator.q_heads, self.coordinator.v_head_dim)
            )
        if plan.world_size == 1:
            state.host_status_last = state.accum_host_status
            return (
                projected.transpose(0, 1).contiguous() if heads_first else projected
            )
        all_to_all_fn = (
            (
                lambda out, inp, *, output_split_sizes, input_split_sizes: _pynccl_all_to_all_single(
                    pynccl_comm,
                    out,
                    inp,
                    output_split_sizes=output_split_sizes,
                    input_split_sizes=input_split_sizes,
                )
            )
            if pynccl_comm is not None
            else None
        )
        projection = _mla_prefill.exchange_prefill_output(
            projected,
            plan.query_owner_counts,
            group,
            recv_output=workspace.recv_output,
            send_output=state.send_output,
            heads_first=heads_first,
            all_to_all_fn=all_to_all_fn,
        )
        state.host_status_last = state.accum_host_status
        return projection.local_heads_output


__all__ = [
    "DSADistributedPrefillExecutor",
    "DSADistributedPrefillState",
    "PREFILL_LOGITS_BUDGET_BYTES",
    "compute_prefill_score_block_rows",
]
