"""DSA Cache backend: fixed-state Decode and query-owned distributed Prefill."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from sglang.jit_kernel.dsv4 import update_paged_mqa_logits_metadata
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.dsa.dsa_constants import (
    INDEXER_PAGE_BYTES,
    PAGE_SIZE,
    Q_NOPE_DIM,
    TOPK,
)
from sglang.srt.layers.attention.dsa.dsa_distributed_prefill import (
    PREFILL_LOGITS_BUDGET_BYTES,
    compute_prefill_score_block_rows,
)

if TYPE_CHECKING:
    from sglang.srt.layers.attention.dsa.dsa_cache_coordinator import (
        DSADecodeGraphBucket,
    )
    from sglang.srt.layers.attention.dsa.dsa_distributed_prefill import (
        DSADistributedPrefillState,
    )
    from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner


class DSACacheAttentionBackend(AttentionBackend):
    """Thin SGLang lifecycle adapter around production FlashMLA components."""

    needs_cpu_seq_lens = False

    def __init__(self, model_runner: ModelRunner) -> None:
        coordinator = model_runner.dsa_cache_coordinator
        if coordinator is None:
            raise RuntimeError("DSA Cache coordinator must be initialized first")
        self.coordinator = coordinator
        self.data_type = model_runner.kv_cache_dtype
        self.forward_metadata = None
        self._padded_extend_output: torch.Tensor | None = None
        self._replicated_prefill_indexer: bool = os.environ.get(
            "DSPARSE_REPLICATED_PREFILL_INDEXER", "0"
        ) not in ("", "0")
        self._replicated_decode_indexer: bool = os.environ.get(
            "DSPARSE_REPLICATED_DECODE_INDEXER", "0"
        ) not in ("", "0")
        self._tp_head_parallel: bool = os.environ.get(
            "DSPARSE_TP_HEAD_PARALLEL", "0"
        ) not in ("", "0")
        self._replicated_indexer_pool: dict[int, torch.Tensor] = {}

    def _get_replicated_indexer_cache(self, layer_id: int) -> torch.Tensor:
        rep_cache = self._replicated_indexer_pool.get(layer_id)
        if rep_cache is None:
            num_host_pages = self.coordinator.host_rows // PAGE_SIZE
            rep_cache = torch.zeros(
                (num_host_pages, INDEXER_PAGE_BYTES),
                dtype=torch.uint8,
                device=self.coordinator.device,
            )
            self._replicated_indexer_pool[layer_id] = rep_cache
        return rep_cache

    def _ensure_rep_decode_buffers(self, bucket: DSADecodeGraphBucket) -> None:
        if getattr(bucket, "rep_page_table", None) is not None:
            return
        bs = bucket.owner_page_table.size(0)
        full_pages = self.coordinator.host.host_locs.size(1)
        device = self.coordinator.device
        bucket.rep_page_table = torch.empty(
            (bs, full_pages), dtype=torch.int32, device=device
        )
        bucket.rep_index_store_locs = torch.empty(
            (bs,), dtype=torch.int64, device=device
        )
        bucket.rep_schedule_metadata = torch.empty_like(
            bucket.score_schedule_metadata
        )
        bucket.graph_state._ensure_rep_partition_buffers()

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int) -> None:
        # Pre-allocate one shared fixed-address backing pool sized to cover both
        # captured CUDA Graph buckets and out-of-graph eager Decode batches so
        # every Decode bucket slices contiguous views from it instead of
        # allocating duplicate scratch tensors.
        pool_max_bs = max(
            max_bs, getattr(self.coordinator, "max_decode_batch_size", max_bs)
        )
        self.coordinator.init_decode_bucket_pool(pool_max_bs)

    def get_cuda_graph_seq_len_fill_value(self) -> int:
        return 1

    def init_forward_metadata_out_graph(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ) -> None:
        if forward_batch.forward_mode.is_extend():
            self.forward_metadata = self._prepare_distributed_prefill(forward_batch)
            return
        num_real_reqs = forward_batch.batch_size
        if forward_batch.forward_mode.is_idle():
            num_real_reqs = 0
        elif not in_capture:
            # Ordinary Decode has one input token per request. DPA can pad
            # batch_size before the eager FB view is built; this CPU field
            # retains the real count through dataclasses.replace and is not
            # changed by attention TP scatter. Graph capture uses the bucket
            # size; replay_prepare still overwrites this scalar with raw_bs.
            unpadded_count = getattr(forward_batch, "num_token_non_padded_cpu", None)
            if unpadded_count is not None:
                num_real_reqs = unpadded_count
        self.coordinator.num_real_reqs.fill_(num_real_reqs)
        bucket = self.coordinator.create_decode_bucket(forward_batch.batch_size)
        if self._replicated_decode_indexer:
            self._ensure_rep_decode_buffers(bucket)
        if self._tp_head_parallel and not getattr(bucket, "_full_q_zeroed", False):
            bucket.full_q.zero_()
            bucket._full_q_zeroed = True
        self.forward_metadata = bucket

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        if forward_batch.forward_mode.is_extend():
            # Native prefill is eager-only; the base eager wrapper still calls
            # this hook, and all of its state was built in _out_graph.
            return
        bucket = self.coordinator.prepare_decode_step(forward_batch)
        self._build_score_schedule(bucket)
        if self._replicated_decode_indexer:
            self._ensure_rep_decode_buffers(bucket)
            inputs = bucket.graph_state.inputs
            req_idx = inputs.request_indices.to(torch.int64)
            torch.index_select(
                self.coordinator.host.host_locs,
                0,
                req_idx,
                out=bucket.rep_page_table,
            )
            pos = (inputs.sequence_lengths.to(torch.int64) - 1).clamp(min=0)
            page_id = (
                bucket.rep_page_table.gather(
                    1, pos.div(PAGE_SIZE, rounding_mode="floor").unsqueeze(1)
                )
                .squeeze(1)
                .to(torch.int64)
            )
            bucket.rep_index_store_locs.copy_(
                page_id * PAGE_SIZE + pos.remainder(PAGE_SIZE)
            )
            update_paged_mqa_logits_metadata(
                inputs.sequence_lengths,
                bucket.rep_schedule_metadata,
            )
        self.forward_metadata = bucket

    def _build_score_schedule(self, bucket: DSADecodeGraphBucket) -> None:
        update_paged_mqa_logits_metadata(
            bucket.graph_state.dli.local_token_counts,
            bucket.score_schedule_metadata,
        )

    def _decode_bucket(self) -> DSADecodeGraphBucket:
        if self.forward_metadata is None:
            raise RuntimeError("DSA Cache Decode metadata was not prepared")
        return self.forward_metadata

    def _distributed_state(self) -> DSADistributedPrefillState:
        if self.forward_metadata is None:
            raise RuntimeError("distributed Prefill metadata was not prepared")
        return self.forward_metadata

    @property
    def distributed_prefill_owned_rows(self) -> slice:
        """The model's owned query-row slice of the flattened EXTEND batch."""

        plan = self._distributed_state().plan
        return slice(
            plan.local_query_offset,
            plan.local_query_offset + plan.local_query_count,
        )

    @property
    def distributed_prefill_full_q(self) -> torch.Tensor | None:
        """Pre-allocated static [local_q, q_heads, D_QK] buffer for distributed Prefill."""
        return getattr(self._distributed_state(), "full_q", None)

    @property
    def decode_full_q(self) -> torch.Tensor | None:
        """Pre-allocated [bs, q_heads, D_QK] buffer for Decode."""
        return getattr(self._decode_bucket(), "full_q", None)

    def _prepare_distributed_prefill(
        self, forward_batch: ForwardBatch
    ) -> DSADistributedPrefillState:
        """Plan the distributed step and derive request-level scorer metadata.

        Each Prefill layer gathers this rank's paged owner K once via
        ``_get_k_and_s_triton`` and scores bounded query slabs with dense
        ``fp8_mqa_logits``, avoiding per-query page-table expansion and
        Decode-oriented paged MQA scoring.
        """

        coordinator = self.coordinator
        state = coordinator.prepare_prefill_step(forward_batch)
        rank = coordinator.rank
        world_size = coordinator.world_size
        device = coordinator.device
        global_rows = state.plan.global_query_count

        owner_lengths = state.plan.dli.local_token_counts
        prefix_lens_cpu = forward_batch.extend_prefix_lens_cpu
        extend_lens_cpu = forward_batch.extend_seq_lens_cpu
        final_kv_lens_cpu = [
            int(p) + int(e) for p, e in zip(prefix_lens_cpu, extend_lens_cpu)
        ]
        req_owner_lens_cpu = [
            max(0, (length + world_size - 1 - rank) // world_size)
            for length in final_kv_lens_cpu
        ]
        total_owner_k = sum(req_owner_lens_cpu)
        max_owner_k = max(req_owner_lens_cpu) if req_owner_lens_cpu else 0
        owner_pages_per_slot = coordinator.owner_pages_per_slot
        needed_pages = max(
            1, min((max_owner_k + PAGE_SIZE - 1) // PAGE_SIZE, owner_pages_per_slot)
        )
        if max_owner_k > needed_pages * PAGE_SIZE:
            raise RuntimeError(
                f"DSA Cache scorer width {needed_pages * PAGE_SIZE} owner "
                f"tokens is below the batch owner extent {max_owner_k}"
            )

        slots = forward_batch.req_pool_indices.to(torch.int64)
        req_page_table = (
            coordinator.indexer_page_table.index_select(0, slots)[:, :needed_pages]
            .contiguous()
        )
        state.req_page_table = req_page_table
        state.total_owner_k = total_owner_k
        state.max_owner_k = max_owner_k

        req_owner_lens_cpu_t = torch.tensor(req_owner_lens_cpu, dtype=torch.int32)
        if device.type == "cuda":
            state.req_owner_lens = req_owner_lens_cpu_t.pin_memory().to(
                device, non_blocking=True
            )
        else:
            state.req_owner_lens = req_owner_lens_cpu_t.to(device)

        positions = state.query_seq_lens.to(torch.int64) - 1
        positions_cpu = state.plan.sequence_lengths_cpu.to(torch.int64) - 1
        owner_rows_cpu = torch.nonzero(
            positions_cpu.remainder(world_size) == rank, as_tuple=False
        ).flatten()
        state.index_owner_rows = (
            owner_rows_cpu.pin_memory().to(device, non_blocking=True)
            if device.type == "cuda"
            else owner_rows_cpu.to(device)
        )
        state.index_owner_positions = positions.index_select(0, state.index_owner_rows)

        num_requests = len(req_owner_lens_cpu)
        extend_lens_t = state.plan.extend_lens.to(torch.int64)
        query_req_ordinals = torch.arange(
            num_requests, dtype=torch.int64, device=device
        ).repeat_interleave(extend_lens_t, output_size=global_rows)
        owner_req_ordinals = query_req_ordinals.index_select(0, state.index_owner_rows)
        owner_row = state.index_owner_positions.div(world_size, rounding_mode="floor")
        owner_page = req_page_table[
            owner_req_ordinals, owner_row.div(PAGE_SIZE, rounding_mode="floor")
        ].to(torch.int64)
        state.index_store_locs = owner_page * PAGE_SIZE + owner_row.remainder(PAGE_SIZE)

        if num_requests == 1:
            # Single-request fast path reuses pre-allocated zero starts and
            # static logical position ramp with zero extra allocations.
            state.owner_score_ends = owner_lengths
        else:
            req_starts_cpu = torch.zeros(num_requests, dtype=torch.int32)
            torch.cumsum(req_owner_lens_cpu_t[:-1], dim=0, out=req_starts_cpu[1:])
            req_starts_dev = (
                req_starts_cpu.pin_memory().to(device, non_blocking=True)
                if device.type == "cuda"
                else req_starts_cpu.to(device)
            )
            ks = req_starts_dev.repeat_interleave(
                extend_lens_t, output_size=global_rows
            )
            state.owner_score_starts = ks
            state.owner_score_ends = ks + owner_lengths
            if total_owner_k > 0:
                k_req_starts = req_starts_dev.repeat_interleave(
                    state.req_owner_lens.to(torch.int64), output_size=total_owner_k
                )
                k_local_idx = (
                    torch.arange(total_owner_k, dtype=torch.int32, device=device)
                    - k_req_starts
                )
                state.score_positions = rank + world_size * k_local_idx

        state.score_block_rows = compute_prefill_score_block_rows(
            global_rows, total_owner_k
        )
        state.replicated_indexer_done = False
        if self._replicated_prefill_indexer:
            total_full_k = sum(final_kv_lens_cpu)
            max_full_k = max(final_kv_lens_cpu) if final_kv_lens_cpu else 0
            needed_full_pages = max(1, (max_full_k + PAGE_SIZE - 1) // PAGE_SIZE)
            full_page_table = (
                coordinator.host.host_locs.index_select(0, slots)[:, :needed_full_pages]
                .contiguous()
            )
            full_lens_cpu_t = torch.tensor(final_kv_lens_cpu, dtype=torch.int32)
            full_lens_dev = (
                full_lens_cpu_t.pin_memory().to(device, non_blocking=True)
                if device.type == "cuda"
                else full_lens_cpu_t.to(device)
            )
            host_page = full_page_table[
                query_req_ordinals, positions.div(PAGE_SIZE, rounding_mode="floor")
            ].to(torch.int64)
            state.full_req_page_table = full_page_table
            state.full_req_lens = full_lens_dev
            state.total_full_k = total_full_k
            state.max_full_k = max_full_k
            state.full_all_rows = torch.arange(global_rows, dtype=torch.int64, device=device)
            state.full_all_positions = positions
            state.full_index_store_locs = host_page * PAGE_SIZE + positions.remainder(PAGE_SIZE)
            if num_requests == 1:
                state.full_ks = torch.zeros(global_rows, dtype=torch.int32, device=device)
                state.full_ke = state.query_seq_lens.to(torch.int32)
            else:
                full_starts_cpu = torch.zeros(num_requests, dtype=torch.int32)
                torch.cumsum(full_lens_cpu_t[:-1], dim=0, out=full_starts_cpu[1:])
                full_starts_dev = (
                    full_starts_cpu.pin_memory().to(device, non_blocking=True)
                    if device.type == "cuda"
                    else full_starts_cpu.to(device)
                )
                state.full_ks = full_starts_dev.repeat_interleave(
                    extend_lens_t, output_size=global_rows
                )
                state.full_ke = state.full_ks + state.query_seq_lens.to(torch.int32)
        return state

    def score_indexer(
        self,
        indexer: Indexer,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
    ) -> torch.Tensor:
        bucket = self._decode_bucket()
        if self._replicated_decode_indexer:
            rep_cache = self._get_replicated_indexer_cache(layer_id)
            return indexer.forward_dsa_cache_decode(
                x,
                q_lora,
                positions,
                forward_batch,
                layer_id,
                owner_cache=rep_cache,
                owner_page_table=bucket.rep_page_table,
                owner_lengths=bucket.graph_state.inputs.sequence_lengths,
                index_store_locs=bucket.rep_index_store_locs,
                schedule_metadata=bucket.rep_schedule_metadata,
            )
        return indexer.forward_dsa_cache_decode(
            x,
            q_lora,
            positions,
            forward_batch,
            layer_id,
            owner_cache=self.coordinator.indexer_pool[layer_id],
            owner_page_table=bucket.owner_page_table,
            owner_lengths=bucket.graph_state.dli.local_token_counts,
            index_store_locs=bucket.index_store_locs,
            schedule_metadata=bucket.score_schedule_metadata,
        )

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        bucket = self._decode_bucket()
        q_rope = kwargs.get("q_rope")
        k_rope = kwargs.get("k_rope")
        if q_rope is None or k_rope is None:
            raise ValueError("DSA Cache Decode requires split absorbed/rotary Q and K")
        if self._tp_head_parallel:
            n_local = q.size(1)
            bucket.full_q[:, :n_local, :Q_NOPE_DIM].copy_(q)
            bucket.full_q[:, :n_local, Q_NOPE_DIM:].copy_(q_rope)
        else:
            full_q_nope = bucket.full_q[:, :, :Q_NOPE_DIM]
            if (
                q.data_ptr() != full_q_nope.data_ptr()
                or q.stride() != full_q_nope.stride()
            ):
                full_q_nope.copy_(q)
            bucket.full_q[:, :, Q_NOPE_DIM:].copy_(q_rope)
        layer_id = layer.layer_id
        result = self.coordinator.decode_layer(
            bucket,
            layer_id,
            bucket.full_q,
            kwargs.get("topk_indices"),
            k,
            k_rope,
            softmax_scale=layer.scaling,
            reuse_selection=bool(kwargs.get("reuse_selection", False)),
            replicated_indexer=self._replicated_decode_indexer,
        )
        # SGLang invokes attention once per model layer in order. Publish the
        # accumulated FreshKV once, after the final layer has filled the bucket.
        if layer_id + 1 == self.coordinator.num_layers:
            self.coordinator.finish_decode_step(bucket)
        if self._tp_head_parallel:
            return result[:, : q.size(1), :].contiguous().flatten(1, 2)
        return result.flatten(1, 2)

    def prepare_distributed_prefill_indexer(
        self,
        indexer: Indexer,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        layer_id: int,
    ) -> None:
        """Prepare owner K, gather once per layer, and pack budgeted score slabs."""

        state = self._distributed_state()
        expected_rows = state.plan.global_query_count
        # DPA appends alignment rows before model forward; request metadata and
        # the distributed-Prefill plan deliberately describe only real rows.
        x = x[:expected_rows]
        q_lora = q_lora[:expected_rows]
        positions = positions[:expected_rows]
        if self._replicated_prefill_indexer:
            from sgl_kernel import fast_topk_v2

            rep_cache = self._get_replicated_indexer_cache(layer_id)

            q_fp8, weights = indexer.prepare_dsa_cache_prefill(
                x,
                q_lora,
                positions,
                state.full_all_rows,
                state.full_all_positions,
                owner_cache=rep_cache,
                index_store_locs=state.full_index_store_locs,
            )
            kv_fp8 = indexer._gather_dsa_cache_prefill_k(
                rep_cache,
                state.full_req_page_table,
                state.full_req_lens,
                state.total_full_k,
                state.max_full_k,
            )
            budget_bytes = PREFILL_LOGITS_BUDGET_BYTES
            if q_fp8.is_cuda and hasattr(indexer, "_get_mqa_logits_budget_bytes"):
                budget_bytes = min(
                    budget_bytes, indexer._get_mqa_logits_budget_bytes(q_fp8.device.index)
                )
            block_rows = compute_prefill_score_block_rows(
                expected_rows, state.total_full_k, budget_bytes
            )
            full_lengths = (state.full_ke - state.full_ks).to(torch.int32)
            local_begin = state.plan.local_query_offset
            local_end = local_begin + state.plan.local_query_count
            for begin in range(0, expected_rows, block_rows):
                end = min(begin + block_rows, expected_rows)
                scores = indexer._get_dsa_cache_prefill_scores(
                    q_fp8[begin:end],
                    kv_fp8,
                    weights[begin:end],
                    state.full_ks[begin:end],
                    state.full_ke[begin:end],
                )
                topk_chunk = fast_topk_v2(
                    scores,
                    full_lengths[begin:end],
                    TOPK,
                    row_starts=state.full_ks[begin:end],
                )
                ov_l = max(begin, local_begin)
                ov_r = min(end, local_end)
                if ov_l < ov_r:
                    state.workspace.owner_topk[
                        ov_l - local_begin : ov_r - local_begin, 0
                    ].copy_(topk_chunk[ov_l - begin : ov_r - begin])
                del scores, topk_chunk
            del kv_fp8
            state.replicated_indexer_done = True
            return

        q_fp8, weights = indexer.prepare_dsa_cache_prefill(
            x,
            q_lora,
            positions,
            state.index_owner_rows,
            state.index_owner_positions,
            owner_cache=self.coordinator.indexer_pool[layer_id],
            index_store_locs=state.index_store_locs,
        )
        executor = self.coordinator._distributed_prefill()
        if state.total_owner_k == 0:
            executor.clear_empty_candidates(state)
            return

        kv_fp8 = indexer._gather_dsa_cache_prefill_k(
            self.coordinator.indexer_pool[layer_id],
            state.req_page_table,
            state.req_owner_lens,
            state.total_owner_k,
            state.max_owner_k,
        )
        budget_bytes = PREFILL_LOGITS_BUDGET_BYTES
        if q_fp8.is_cuda and hasattr(indexer, "_get_mqa_logits_budget_bytes"):
            budget_bytes = min(
                budget_bytes, indexer._get_mqa_logits_budget_bytes(q_fp8.device.index)
            )
        block_rows = min(
            state.score_block_rows,
            compute_prefill_score_block_rows(
                expected_rows, state.total_owner_k, budget_bytes
            ),
        )
        for begin in range(0, expected_rows, block_rows):
            end = min(begin + block_rows, expected_rows)
            scores = indexer._get_dsa_cache_prefill_scores(
                q_fp8[begin:end],
                kv_fp8,
                weights[begin:end],
                state.owner_score_starts[begin:end],
                state.owner_score_ends[begin:end],
            )
            executor.pack_score_block(state, scores, begin)
            del scores
        del kv_fp8

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        state = self._distributed_state()
        # The model binds the stable projector once during layer construction.
        project_full_v = layer.dsa_distributed_projector
        k_rope = kwargs.get("k_rope")
        if k_rope is None:
            raise ValueError("distributed Prefill requires split rope K")
        layer_id = layer.layer_id
        output = self.coordinator.prefill_layer(
            state,
            layer_id,
            q,
            k,
            k_rope,
            project_full_v,
            reuse_selection=bool(kwargs.get("reuse_selection", False)),
            softmax_scale=layer.scaling,
        )
        total_tokens = kwargs.get("total_tokens", k.size(0))
        if output.size(0) < total_tokens:
            padded_shape = (total_tokens, *output.shape[1:])
            buf = getattr(self, "_padded_extend_output", None)
            if (
                buf is None
                or buf.device != output.device
                or buf.dtype != output.dtype
                or buf.shape[1:] != output.shape[1:]
                or buf.size(0) < total_tokens
            ):
                buf = torch.zeros(
                    padded_shape, dtype=output.dtype, device=output.device
                )
                self._padded_extend_output = buf
            padded = buf[:total_tokens]
            padded[: output.size(0)].copy_(output)
            padded[output.size(0) :].zero_()
            output = padded
        # SGLang invokes attention once per model layer in order.  Fail closed
        # on any component status once the final layer has completed.
        if layer_id + 1 == self.coordinator.num_layers:
            self.coordinator.finish_prefill_step(state)
        return output


__all__ = ["DSACacheAttentionBackend"]
