"""Resource owner and execution coordinator for the DSA Cache path.

Composes:
- :class:`SharedRegisteredHostKV` (node-shared `/dev/shm` Host KV backing store)
- :class:`DSAPageManager` (Host/Indexer page pools, request leases, Radix sharing)
- Decode CUDA Graph buckets (fixed-address pooled scratch buffers)
- Lazy :class:`DSADistributedPrefillExecutor` (five-stage query-owned Prefill)
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from dsa_cache.errors import raise_for_status

from sglang.srt.layers.attention.dsa.dsa_constants import (
    BYTES_PER_TOKEN,
    D_V,
    HOST_REGISTER_FALLBACK_CHUNK_BYTES,
    INDEXER_PAGE_BYTES,
    MAX_CONTEXT,
    PAGE_SIZE,
    Q_NOPE_DIM,
    QK_DIM,
    TOPK,
)
from sglang.srt.layers.attention.dsa.host_kv_store import (
    SharedRegisteredHostKV,
    _populate_shared_mapping_pages,
)
from sglang.srt.layers.attention.dsa.page_manager import (
    DecodeCacheView,
    DSAHostView,
    DSAPageManager,
    DSARequestLease,
    distributed_indexer_page_capacity,
    dsa_owner_lengths,
)
from sglang.srt.layers.attention.dsa.quant_k_cache import quantize_k_cache_into

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)


@dataclass
class DSADecodeGraphBucket:
    graph_state: Any
    collectives: Any
    owner_page_table: torch.Tensor
    index_store_locs: torch.Tensor
    fresh_kv: torch.Tensor
    full_q: torch.Tensor
    merged_output: torch.Tensor
    score_schedule_metadata: torch.Tensor


class DSACacheCoordinator:
    """Own Host/Indexer/Decode pools and coordinate Decode & distributed Prefill.

    Decode execution is stateless with respect to the active batch: callers pass
    the prepared bucket explicitly to every layer and to final publication.
    """

    def __init__(
        self,
        *,
        max_req_pool_slots: int,
        dummy_slots: int,
        host_rows: int,
        max_context: int,
        num_layers: int,
        world_size: int,
        q_heads: int,
        v_head_dim: int = 128,
        device: torch.device | str,
        group: dist.ProcessGroup,
        collective_group: Any,
        ops: Any | None = None,
        shared_host: SharedRegisteredHostKV | None = None,
        distributed_prefill_chunk_size: int | None = None,
        logical_token_capacity: int = 0,
        radix_enabled: bool = False,
        host_writer_rank: int | None = None,
        host_writer_world_size: int | None = None,
    ) -> None:
        if world_size not in (1, 2, 4, 8):
            raise ValueError("DSA Cache supports TP1, TP2, TP4, or TP8")
        if not 0 < max_context <= MAX_CONTEXT:
            raise ValueError(f"max_context must be in [1, {MAX_CONTEXT}]")
        if host_rows % PAGE_SIZE or host_rows // PAGE_SIZE <= 1:
            raise ValueError("Host KV must contain real pages and one dummy page")
        if min(max_req_pool_slots - 1, dummy_slots, num_layers) <= 0:
            raise ValueError("DSA Cache dimensions must be positive")
        if v_head_dim <= 0:
            raise ValueError("DSA Cache value head dim must be positive")
        if distributed_prefill_chunk_size is None:
            distributed_prefill_chunk_size = 8192 * world_size
        elif distributed_prefill_chunk_size <= 0:
            raise ValueError("distributed Prefill requires a positive chunk size")

        if ops is None:
            from sgl_kernel import flashmla_ops as _flashmla_ops  # noqa: F401

            ops = torch.ops.sgl_kernel
        target = torch.device(device)
        if target.type == "cuda" and target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())

        self.ops = ops
        self.group = group
        self.collective_group = collective_group
        self.device = target
        self.rank = 0 if world_size == 1 else dist.get_rank(group)
        self.world_size = world_size
        self.host_writer_rank = self.rank if host_writer_rank is None else host_writer_rank
        self.host_writer_world_size = (
            self.world_size if host_writer_world_size is None else host_writer_world_size
        )
        self.q_heads = q_heads
        self.v_head_dim = v_head_dim
        self.num_layers = num_layers
        self.num_sms = torch.cuda.get_device_properties(target).multi_processor_count
        self.max_context = max_context
        self.max_running_requests = max_req_pool_slots - 1
        self.dummy_slot_begin = max_req_pool_slots
        self.total_slots = max_req_pool_slots + dummy_slots
        self.decode_capacity = 2 * TOPK // world_size
        self.host_rows = host_rows
        self.distributed_prefill_chunk_size = distributed_prefill_chunk_size
        self.radix_enabled = radix_enabled
        self.radix_block_tokens = world_size * PAGE_SIZE
        self._check_decode_status = (
            os.environ.get("SGLANG_DSA_CHECK_DECODE_STATUS", "0") == "1"
        )

        expected_shared_rows = num_layers * host_rows
        if shared_host is not None and shared_host.rows != expected_shared_rows:
            raise ValueError("pre-registered Host KV has an unexpected size")
        self.shared_host = shared_host or SharedRegisteredHostKV(
            expected_shared_rows, group=group, ops=ops
        )
        if self.shared_host.tensor is None:
            raise RuntimeError("pre-registered Host KV is already closed")
        if self.shared_host.device_pointer is None:
            raise RuntimeError("Host KV must be registered before coordinator creation")
        self.host_pool = self.shared_host.tensor.view(
            num_layers, host_rows, BYTES_PER_TOKEN
        )

        i32 = {"dtype": torch.int32, "device": target}
        self.num_real_reqs = torch.zeros(1, **i32)

        physical_stride = self.decode_capacity + 1
        real_physical_slots = torch.arange(
            max_req_pool_slots * physical_stride, **i32
        ).view(max_req_pool_slots, physical_stride)
        dummy_physical_slots = torch.arange(
            max_req_pool_slots * physical_stride,
            (max_req_pool_slots + 1) * physical_stride,
            **i32,
        ).expand(dummy_slots, -1)
        physical_slots = torch.cat((real_physical_slots, dummy_physical_slots))
        state_shape = (num_layers, self.total_slots, self.decode_capacity)
        self._lru_order = torch.arange(
            self.decode_capacity, dtype=torch.int16, device=target
        )
        self.decode = DecodeCacheView(
            physical_slots=physical_slots,
            cache_tokens=torch.full(state_shape, -1, **i32),
            lru_slots=self._lru_order.expand(state_shape).clone(),
        )
        device_rows = (
            ((max_req_pool_slots + 1) * physical_stride + PAGE_SIZE - 1)
            // PAGE_SIZE
            * PAGE_SIZE
        )
        self.device_pool = torch.empty(
            (num_layers, device_rows, BYTES_PER_TOKEN),
            dtype=torch.uint8,
            device=target,
        )

        real_host_pages = host_rows // PAGE_SIZE - 1
        real_indexer_pages = distributed_indexer_page_capacity(
            real_host_pages, world_size, self.max_running_requests
        )
        _rep_both = (
            os.environ.get("DSPARSE_REPLICATED_PREFILL_INDEXER", "0") not in ("", "0")
            and os.environ.get("DSPARSE_REPLICATED_DECODE_INDEXER", "0") not in ("", "0")
        )
        self.indexer_pool = torch.zeros(
            (num_layers, 1 if _rep_both else (real_indexer_pages + 1), INDEXER_PAGE_BYTES),
            dtype=torch.uint8,
            device=target,
        )

        self.pages = DSAPageManager(
            max_req_pool_slots=max_req_pool_slots,
            dummy_slots=dummy_slots,
            real_host_pages=real_host_pages,
            real_indexer_pages=real_indexer_pages,
            max_context=max_context,
            num_layers=num_layers,
            world_size=world_size,
            device=target,
            decode_view=self.decode,
            lru_order=self._lru_order,
            logical_token_capacity=logical_token_capacity,
            radix_enabled=radix_enabled,
        )
        self.host = self.pages.host
        self.host_pages_per_slot = self.pages.host_pages_per_slot
        self.owner_pages_per_slot = self.pages.owner_pages_per_slot
        self.indexer_page_table = self.pages.indexer_page_table
        self.radix_block_table = self.pages.radix_block_table

        self._decode_buckets: dict[int, DSADecodeGraphBucket] = {}
        self._decode_bucket_pool: Any | None = None
        self._distributed_prefill_executor = None

        logger.info(
            "DSA Cache pools: host_pages=%d+1 dummy, indexer_pages=%d+1 dummy, "
            "decode_rows=%d, active_requests=%d, graph_padding_rows=%d",
            real_host_pages,
            real_indexer_pages,
            device_rows,
            self.max_running_requests,
            dummy_slots,
        )

    # ------------------------------------------------------------------
    # Delegated page / lease / Radix management
    # ------------------------------------------------------------------

    @property
    def _leases(self) -> dict[int, DSARequestLease]:
        return self.pages._leases

    @property
    def available_host_pages(self) -> int:
        return self.pages.available_host_pages

    @property
    def available_indexer_pages(self) -> int:
        return self.pages.available_indexer_pages

    @property
    def evicted_radix_blocks(self) -> int:
        return self.pages.evicted_radix_blocks

    def admission_page_demand(
        self,
        req_pool_indices: list[int | None],
        reserved_lengths: list[int],
        prefix_locs: list[torch.Tensor] | None = None,
    ) -> tuple[int, int]:
        return self.pages.admission_page_demand(
            req_pool_indices, reserved_lengths, prefix_locs
        )

    def resolve_host_row(self, req_pool_idx: int, logical_position: int) -> int:
        return self.pages.resolve_host_row(req_pool_idx, logical_position)

    def resolve_host_rows(
        self, req_pool_idx: int, start: int, end: int, step: int = 1
    ) -> torch.Tensor:
        return self.pages.resolve_host_rows(req_pool_idx, start, end, step)

    def acquire(
        self,
        req_pool_idx: int,
        sequence_length: int,
        reserved_length: int | None = None,
        prefix_locs: torch.Tensor | None = None,
    ) -> DSARequestLease:
        return self.pages.acquire(
            req_pool_idx, sequence_length, reserved_length, prefix_locs
        )

    def extend(self, req_pool_idx: int, sequence_length: int) -> None:
        self.pages.extend(req_pool_idx, sequence_length)

    def reserve_distributed_admission(
        self,
        req_pool_indices: list[int],
        sequence_lengths: list[int],
        reserved_lengths: list[int],
        prefix_locs: list[torch.Tensor] | None = None,
    ) -> list[DSARequestLease]:
        return self.pages.reserve_distributed_admission(
            req_pool_indices, sequence_lengths, reserved_lengths, prefix_locs
        )

    def extend_admission_reservation(
        self,
        req_pool_indices: list[int],
        sequence_lengths: list[int],
        reserved_lengths: list[int],
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        self.pages.extend_admission_reservation(
            req_pool_indices, sequence_lengths, reserved_lengths, stream
        )

    def mark_producer_ready(
        self,
        req_pool_idx: int,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        self.pages.mark_producer_ready(req_pool_idx, stream)

    def record_decode_step_use(self, stream: torch.cuda.Stream | None = None) -> None:
        self.pages.record_decode_step_use(stream)

    def publish_prefix(
        self,
        req_pool_idx: int,
        canonical_locs: torch.Tensor,
        prefix_length: int,
    ) -> None:
        self.pages.publish_prefix(req_pool_idx, canonical_locs, prefix_length)

    def release_radix_blocks(self, logical_locs: torch.Tensor) -> None:
        self.pages.release_radix_blocks(logical_locs)

    def reclaim_completed_releases(self) -> None:
        self.pages.reclaim_completed_releases()

    def reset_cache_pages(self) -> None:
        self.pages.reset_cache_pages()

    def release(self, req_pool_idx: int) -> None:
        self.pages.release(req_pool_idx)

    def release_if_present(self, req_pool_idx: int | None) -> None:
        self.pages.release_if_present(req_pool_idx)

    # ------------------------------------------------------------------
    # Decode CUDA Graph bucket lifecycle & execution
    # ------------------------------------------------------------------

    @property
    def max_decode_batch_size(self) -> int:
        return self.total_slots - self.dummy_slot_begin

    def init_decode_bucket_pool(self, max_batch_size: int) -> None:
        """Pre-allocate one fixed-address backing pool shared by all Decode buckets."""

        max_bs = min(max_batch_size, self.max_decode_batch_size)
        if max_bs <= 0:
            return
        if (
            self._decode_bucket_pool is not None
            and self._decode_bucket_pool.max_bs >= max_bs
        ):
            return
        from sgl_kernel.dsa_decode import DecodeScratchPool

        i32 = {"dtype": torch.int32, "device": self.device}
        scratch_pool = DecodeScratchPool.allocate(
            max_batch_bucket=max_bs,
            world_size=self.world_size,
            q_heads=self.q_heads,
            device=self.device,
        )
        self._decode_bucket_pool = SimpleNamespace(
            max_bs=max_bs,
            scratch_pool=scratch_pool,
            owner_page_table_buf=torch.empty(
                max_bs * self.owner_pages_per_slot, **i32
            ),
            index_store_locs_buf=torch.empty(
                max_bs, dtype=torch.int64, device=self.device
            ),
            fresh_kv_buf=torch.empty(
                self.num_layers * max_bs * BYTES_PER_TOKEN,
                dtype=torch.uint8,
                device=self.device,
            ),
            full_q_buf=torch.empty(
                max_bs * self.q_heads * QK_DIM,
                dtype=torch.bfloat16,
                device=self.device,
            ),
            merged_output_buf=(
                None
                if self.world_size == 1
                else torch.empty(
                    max_bs * (self.q_heads // self.world_size) * D_V,
                    dtype=torch.bfloat16,
                    device=self.device,
                )
            ),
            score_schedule_metadata=torch.empty((self.num_sms + 1, 2), **i32),
        )

    def create_decode_bucket(self, batch_size: int) -> DSADecodeGraphBucket:
        """Allocate fixed Decode state before CUDA Graph capture."""

        if batch_size in self._decode_buckets:
            return self._decode_buckets[batch_size]
        if self.max_decode_batch_size < batch_size:
            raise ValueError("Decode bucket exceeds the reserved dummy slots")

        from sgl_kernel.dsa_decode import DecodeGraphState, DecodeScratchPool

        if self._decode_bucket_pool is None:
            self.init_decode_bucket_pool(self.max_decode_batch_size)
        pool = self._decode_bucket_pool
        use_pool = pool is not None and batch_size <= pool.max_bs

        graph_state = DecodeGraphState.allocate(
            batch_bucket=batch_size,
            max_context=self.max_context,
            world_size=self.world_size,
            q_heads=self.q_heads,
            rank=self.rank,
            group=self.group,
            device=self.device,
            scratch_pool=pool.scratch_pool if use_pool else None,
        )
        collectives = graph_state.make_collective_plans(self.collective_group)
        i32 = {"dtype": torch.int32, "device": self.device}
        if self.world_size == 1:
            merged_output = graph_state.attention.out_decode
        elif use_pool and pool.merged_output_buf is not None:
            merged_output = DecodeScratchPool.slice_view(
                pool.merged_output_buf,
                (batch_size, self.q_heads // self.world_size, D_V),
            )
        else:
            merged_output = torch.empty(
                (batch_size, self.q_heads // self.world_size, D_V),
                dtype=torch.bfloat16,
                device=self.device,
            )
        if use_pool:
            owner_page_table = DecodeScratchPool.slice_view(
                pool.owner_page_table_buf, (batch_size, self.owner_pages_per_slot)
            )
            index_store_locs = DecodeScratchPool.slice_view(
                pool.index_store_locs_buf, (batch_size,)
            )
            fresh_kv = DecodeScratchPool.slice_view(
                pool.fresh_kv_buf, (self.num_layers, batch_size, BYTES_PER_TOKEN)
            )
            full_q = DecodeScratchPool.slice_view(
                pool.full_q_buf, (batch_size, self.q_heads, QK_DIM)
            )
            score_schedule_metadata = pool.score_schedule_metadata
        else:
            owner_page_table = torch.empty(
                (batch_size, self.owner_pages_per_slot), **i32
            )
            index_store_locs = torch.empty(
                batch_size, dtype=torch.int64, device=self.device
            )
            fresh_kv = torch.empty(
                (self.num_layers, batch_size, BYTES_PER_TOKEN),
                dtype=torch.uint8,
                device=self.device,
            )
            full_q = torch.empty(
                (batch_size, self.q_heads, QK_DIM),
                dtype=torch.bfloat16,
                device=self.device,
            )
            score_schedule_metadata = torch.empty((self.num_sms + 1, 2), **i32)
        bucket = DSADecodeGraphBucket(
            graph_state=graph_state,
            collectives=collectives,
            owner_page_table=owner_page_table,
            index_store_locs=index_store_locs,
            fresh_kv=fresh_kv,
            full_q=full_q,
            merged_output=merged_output,
            score_schedule_metadata=score_schedule_metadata,
        )
        graph_state.inputs.num_real_requests.fill_(batch_size)
        self._decode_buckets[batch_size] = bucket
        return bucket

    def prepare_decode_step(
        self,
        forward_batch: ForwardBatch,
    ) -> DSADecodeGraphBucket:
        """Materialize all dynamic Decode metadata once per step."""

        bucket = self.create_decode_bucket(forward_batch.batch_size)
        state = bucket.graph_state
        state.inputs.num_real_requests.copy_(self.num_real_reqs)

        self.ops._dsa_dist_prepare_sglang_decode_step(
            forward_batch.req_pool_indices,
            forward_batch.seq_lens,
            state.inputs.num_real_requests,
            self.host.request_epoch,
            self.indexer_page_table,
            state.inputs.sequence_lengths,
            state.inputs.request_indices,
            state.dli.local_token_counts,
            state.dli.local_score_starts,
            state.dli.query_source_offsets,
            state.dli.query_candidate_lengths,
            bucket.owner_page_table,
            bucket.index_store_locs,
            state.inputs.metadata_status,
            self.dummy_slot_begin,
            self.rank,
            self.world_size,
            state.reducer_query_offset,
        )
        return bucket

    def decode_layer(
        self,
        bucket: DSADecodeGraphBucket,
        layer_id: int,
        q: torch.Tensor,
        owner_scores: torch.Tensor | None,
        k_nope: torch.Tensor,
        k_rope: torch.Tensor,
        output: torch.Tensor | None = None,
        *,
        softmax_scale: float,
        reuse_selection: bool = False,
        replicated_indexer: bool = False,
    ) -> torch.Tensor:
        """Pack FreshKV and run one fixed-state Decode layer."""

        if not 0 <= layer_id < self.num_layers:
            raise ValueError("layer_id is outside the coordinator layer range")
        fresh = bucket.fresh_kv[layer_id]
        quantize_k_cache_into(k_nope, k_rope, fresh)
        resolved_output = bucket.merged_output if output is None else output
        bucket.graph_state.run_layer_(
            self.host,
            self.decode,
            q.unsqueeze(1),
            owner_scores,
            bucket.collectives,
            resolved_output,
            host_pool=self.host_pool[layer_id],
            device_pool=self.device_pool[layer_id],
            fresh_kv=fresh,
            layer_id=layer_id,
            reuse_selection=reuse_selection,
            softmax_scale=softmax_scale,
            replicated_indexer=replicated_indexer,
        )
        return resolved_output

    def finish_decode_step(self, bucket: DSADecodeGraphBucket) -> None:
        """Publish every layer's FreshKV once after the Decode step."""

        state = bucket.graph_state
        self.ops._dsa_cache_finish_decode_step(
            bucket.fresh_kv,
            self.host_pool,
            self.host.host_locs,
            self.host.host_ready_lens,
            state.inputs.request_indices,
            state.inputs.sequence_lengths,
            state.inputs.num_real_requests,
            state.inputs.metadata_status,
            True,
            self.host_writer_rank,
            self.host_writer_world_size,
        )
        if (
            self._check_decode_status
            and not torch.cuda.is_current_stream_capturing()
        ):
            self.check_decode_status(bucket)

    def check_decode_status(self, bucket: DSADecodeGraphBucket) -> None:
        """Optional debug check for Decode metadata/cache errors."""

        state = bucket.graph_state
        meta_code = int(state.inputs.metadata_status.item())
        if meta_code != 0:
            raise RuntimeError(f"DSA Cache Decode metadata error: code={meta_code}")
        raise_for_status(state.cache_workspace.status)

    # ------------------------------------------------------------------
    # Distributed Prefill execution
    # ------------------------------------------------------------------

    def _distributed_prefill(self):
        """Lazily build the distributed-Prefill executor."""

        if self._distributed_prefill_executor is None:
            from sglang.srt.layers.attention.dsa.dsa_distributed_prefill import (
                DSADistributedPrefillExecutor,
            )

            self._distributed_prefill_executor = DSADistributedPrefillExecutor(self)
        return self._distributed_prefill_executor

    def prepare_prefill_step(self, forward_batch: ForwardBatch):
        """Build the query-owner plan for one distributed-Prefill batch."""

        prefix_lens_cpu = forward_batch.extend_prefix_lens_cpu
        extend_lens_cpu = forward_batch.extend_seq_lens_cpu
        if prefix_lens_cpu is None or extend_lens_cpu is None:
            raise RuntimeError(
                "distributed Prefill requires extend prefix/length metadata"
            )
        req_indices_long = forward_batch.req_pool_indices.to(torch.int64)
        request_indices = req_indices_long.to(torch.int32)
        expected_epochs = self.host.request_epoch[req_indices_long]
        return self._distributed_prefill().prepare_step(
            torch.tensor(prefix_lens_cpu, dtype=torch.int32),
            torch.tensor(extend_lens_cpu, dtype=torch.int32),
            request_indices.contiguous(),
            expected_epochs.contiguous(),
            request_slots_cpu=getattr(forward_batch, "req_pool_indices_cpu", None),
        )

    def prefill_layer(
        self,
        state,
        layer_id: int,
        local_q: torch.Tensor,
        k_nope: torch.Tensor,
        k_rope: torch.Tensor,
        project_full_v,
        *,
        reuse_selection: bool = False,
        softmax_scale: float,
    ) -> torch.Tensor:
        """Pack this rank's fresh fragment rows and run one distributed layer."""

        if not 0 <= layer_id < self.num_layers:
            raise ValueError("layer_id is outside the coordinator layer range")
        plan = state.plan
        begin = plan.local_query_offset
        end = begin + plan.local_query_count
        fresh = state.fresh_kv
        if plan.local_query_count:
            if k_nope.size(0) == plan.local_query_count:
                k_nope_owned = k_nope
                k_rope_owned = k_rope
            else:
                k_nope_owned = k_nope[begin:end]
                k_rope_owned = k_rope[begin:end]
            quantize_k_cache_into(k_nope_owned, k_rope_owned, fresh)
        return self._distributed_prefill().run_layer(
            state,
            layer_id,
            local_q,
            fresh,
            project_full_v,
            reuse_selection=reuse_selection,
            softmax_scale=softmax_scale,
        )

    def finish_prefill_step(self, state) -> None:
        """Fail closed on any Host-staging or owner-attention error across all layers."""

        if state.host_status_last is None:
            raise RuntimeError("distributed Prefill step finished before any layer")
        raise_for_status(state.accum_host_status)
        if state.accum_attn_status.numel():
            raise_for_status(state.accum_attn_status)

    def close(self) -> None:
        self.pages.close()
        self.shared_host.close()


__all__ = [
    "BYTES_PER_TOKEN",
    "DSACacheCoordinator",
    "DSADecodeGraphBucket",
    "DSAHostView",
    "DSAPageManager",
    "DSARequestLease",
    "DecodeCacheView",
    "HOST_REGISTER_FALLBACK_CHUNK_BYTES",
    "INDEXER_PAGE_BYTES",
    "MAX_CONTEXT",
    "PAGE_SIZE",
    "Q_NOPE_DIM",
    "QK_DIM",
    "SharedRegisteredHostKV",
    "TOPK",
    "_populate_shared_mapping_pages",
    "distributed_indexer_page_capacity",
    "dsa_owner_lengths",
]
