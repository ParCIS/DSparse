"""Fixed-address distributed DSA Cache Decode pipeline for CUDA Graph capture.

This module deliberately supports M=1 only.  Prefill and speculative Decode
keep their existing entry points until they have separate graph designs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
import torch.distributed as dist

from .a2a_layout import PackedA2AShape

D_QK = 576
D_V = 512
DLI_TOPK = 2_048
DLI_WORLD_SIZES = (1, 2, 4, 8)


class DecodeOps(Protocol):
    """Extension-neutral operations consumed by the fixed Decode state."""

    def _dsa_cache_decode_workspace_config(
        self, anchor: torch.Tensor, q_heads: int
    ) -> list[int]: ...

    def _dsa_cache_decode_prepare_metadata(self, *args: object) -> None: ...

    def _dsa_dist_materialize_decode_metadata(self, *args: object) -> None: ...

    def _dsa_dist_pack_decode_topk_candidates(self, *args: object) -> None: ...

    def dsa_dist_select_partition_topk(self, *args: object) -> None: ...

    def dsa_dist_select_global_topk(self, *args: object) -> None: ...

    def _dsa_cache_decode_preallocated(self, *args: object) -> None: ...

    def dsa_dist_pack_a2a(self, *args: object) -> None: ...

    def dsa_dist_merge_packed_a2a(self, *args: object) -> None: ...

def _default_decode_ops() -> DecodeOps:
    from flash_mla import cuda

    return cuda


class DSAHostView(Protocol):
    host_locs: torch.Tensor


class DecodeCacheView(Protocol):
    physical_slots: torch.Tensor
    cache_tokens: torch.Tensor
    lru_slots: torch.Tensor


class _AllToAllPlan(Protocol):
    """A pre-bound A2A operation whose ``run`` method allocates nothing."""

    def run(self) -> None: ...


class _CollectivePlanFactory(Protocol):
    def make_graph_all_to_all_plan(
        self,
        input: torch.Tensor,
        output: torch.Tensor,
        input_split_sizes: list[int] | None = None,
        output_split_sizes: list[int] | None = None,
    ) -> _AllToAllPlan: ...


@dataclass(frozen=True)
class DecodeCollectivePlans:
    candidate: _AllToAllPlan
    selected_indices: _AllToAllPlan
    output_lse: _AllToAllPlan


@dataclass
class DecodeStepInputs:
    """Fixed-address per-step inputs, optionally bound to SGLang buffers."""

    sequence_lengths: torch.Tensor
    request_indices: torch.Tensor
    num_real_requests: torch.Tensor
    metadata_status: torch.Tensor

    @classmethod
    def allocate(
        cls, batch_bucket: int, device: torch.device | str
    ) -> DecodeStepInputs:
        options = {"dtype": torch.int32, "device": torch.device(device)}
        return cls(
            sequence_lengths=torch.empty(batch_bucket, **options),
            request_indices=torch.empty(batch_bucket, **options),
            num_real_requests=torch.empty(1, **options),
            metadata_status=torch.zeros(1, **options),
        )


@dataclass
class _DecodeCacheWorkspace:
    physical_topk: torch.Tensor
    cache_metrics: torch.Tensor
    status: torch.Tensor

    @classmethod
    def allocate(
        cls,
        batch_bucket: int,
        partition_width: int,
        device: torch.device,
    ) -> _DecodeCacheWorkspace:
        i32 = {"dtype": torch.int32, "device": device}
        return cls(
            physical_topk=torch.empty((batch_bucket, 1, partition_width), **i32),
            cache_metrics=torch.empty((batch_bucket, 3), **i32),
            status=torch.empty(batch_bucket, **i32),
        )


@dataclass
class _DecodeA2AWorkspace:
    send_bytes: torch.Tensor
    recv_bytes: torch.Tensor

    @classmethod
    def allocate(
        cls,
        num_queries: int,
        world_size: int,
        total_heads: int,
        value_dim: int,
        device: torch.device,
    ) -> _DecodeA2AWorkspace:
        shape = PackedA2AShape(
            world_size, num_queries, total_heads // world_size, value_dim
        )
        return cls(
            send_bytes=torch.empty(shape.total_bytes, dtype=torch.uint8, device=device),
            recv_bytes=torch.empty(shape.total_bytes, dtype=torch.uint8, device=device),
        )


@dataclass
class _DecodeDLIWorkspace:
    """Dynamic DLI metadata and the two fixed A2A payloads."""

    local_token_counts: torch.Tensor
    local_score_starts: torch.Tensor
    recv_offsets: torch.Tensor
    query_source_offsets: torch.Tensor
    query_candidate_lengths: torch.Tensor
    send_candidates: torch.Tensor
    recv_candidates: torch.Tensor
    partitioned_payload: torch.Tensor
    recv_payload: torch.Tensor
    rank_topk: torch.Tensor
    valid_lengths: torch.Tensor


@dataclass
class _DecodeAttentionWorkspace:
    """Caller-owned Cache/Attention outputs and split-K scratch."""

    physical_topk: torch.Tensor
    out: torch.Tensor
    lse: torch.Tensor
    out_decode: torch.Tensor
    lse_decode: torch.Tensor
    tile_scheduler_metadata: torch.Tensor
    num_splits: torch.Tensor
    lse_accum: torch.Tensor
    o_accum: torch.Tensor
    a2a: _DecodeA2AWorkspace | None


@dataclass
class DecodeScratchPool:
    """Shared fixed-address 1D backing pool for DecodeGraphState buckets.

    Only one CUDA Graph bucket replays at a time, so all transient DLI,
    Cache, Attention, and A2A scratch tensors can be contiguous views of one
    pre-allocated backing pool sized to ``max_batch_bucket``.
    """

    max_batch_bucket: int
    world_size: int
    q_heads: int
    o_accum_buf: torch.Tensor
    lse_accum_buf: torch.Tensor
    send_candidates_buf: torch.Tensor
    recv_candidates_buf: torch.Tensor
    recv_payload_buf: torch.Tensor
    partitioned_payload_buf: torch.Tensor | None
    physical_topk_buf: torch.Tensor
    cache_metrics_buf: torch.Tensor
    status_buf: torch.Tensor
    attention_out_buf: torch.Tensor
    attention_lse_buf: torch.Tensor
    a2a_send_bytes_buf: torch.Tensor | None
    a2a_recv_bytes_buf: torch.Tensor | None

    @staticmethod
    def slice_view(buf: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
        numel = 1
        for dim in shape:
            numel *= dim
        if numel <= buf.numel():
            return buf[:numel].view(*shape)
        return torch.empty(shape, dtype=buf.dtype, device=buf.device)

    @classmethod
    def allocate(
        cls,
        max_batch_bucket: int,
        world_size: int,
        q_heads: int,
        device: torch.device | str,
        *,
        ops: DecodeOps | None = None,
    ) -> DecodeScratchPool:
        if max_batch_bucket <= 0:
            raise ValueError("max_batch_bucket must be positive")
        if world_size not in DLI_WORLD_SIZES:
            raise ValueError(f"world_size must be one of {DLI_WORLD_SIZES}")
        if q_heads not in (64, 128) or q_heads % world_size:
            raise ValueError("q_heads must be 64 or 128 and divisible by world_size")
        target = torch.device(device)
        if target.type == "cuda" and target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
        ops = _default_decode_ops() if ops is None else ops
        i32 = {"dtype": torch.int32, "device": target}

        max_splits = 0
        for probe_bs in {1, max_batch_bucket}:
            anchor = torch.empty(probe_bs, **i32)
            _, _, total_num_splits = map(
                int, ops._dsa_cache_decode_workspace_config(anchor, q_heads)
            )
            max_splits = max(max_splits, total_num_splits)

        max_local_queries = (max_batch_bucket + world_size - 1) // world_size
        width = DLI_TOPK // world_size
        payload_width = width if world_size == 1 else width + 1
        send_candidates_buf = torch.empty(max_batch_bucket * DLI_TOPK * 2, **i32)
        recv_candidates_buf = (
            send_candidates_buf
            if world_size == 1
            else torch.empty(
                world_size * max_local_queries * DLI_TOPK * 2, **i32
            )
        )
        recv_payload_buf = torch.empty(max_batch_bucket * payload_width, **i32)
        partitioned_payload_buf = (
            None
            if world_size == 1
            else torch.empty(
                world_size * max_local_queries * payload_width, **i32
            )
        )
        if world_size == 1:
            a2a_send_bytes_buf = None
            a2a_recv_bytes_buf = None
        else:
            a2a_bytes = PackedA2AShape(
                world_size, max_batch_bucket, q_heads // world_size, D_V
            ).total_bytes
            a2a_send_bytes_buf = torch.empty(
                a2a_bytes, dtype=torch.uint8, device=target
            )
            a2a_recv_bytes_buf = torch.empty(
                a2a_bytes, dtype=torch.uint8, device=target
            )

        return cls(
            max_batch_bucket=max_batch_bucket,
            world_size=world_size,
            q_heads=q_heads,
            o_accum_buf=torch.empty(
                max_splits * q_heads * D_V, dtype=torch.float32, device=target
            ),
            lse_accum_buf=torch.empty(
                max_splits * q_heads, dtype=torch.float32, device=target
            ),
            send_candidates_buf=send_candidates_buf,
            recv_candidates_buf=recv_candidates_buf,
            recv_payload_buf=recv_payload_buf,
            partitioned_payload_buf=partitioned_payload_buf,
            physical_topk_buf=torch.empty(max_batch_bucket * width, **i32),
            cache_metrics_buf=torch.empty(max_batch_bucket * 3, **i32),
            status_buf=torch.empty(max_batch_bucket, **i32),
            attention_out_buf=torch.empty(
                max_batch_bucket * q_heads * D_V,
                dtype=torch.bfloat16,
                device=target,
            ),
            attention_lse_buf=torch.empty(
                max_batch_bucket * q_heads, dtype=torch.float32, device=target
            ),
            a2a_send_bytes_buf=a2a_send_bytes_buf,
            a2a_recv_bytes_buf=a2a_recv_bytes_buf,
        )


@dataclass
class DecodeGraphState:
    """One fixed-address DSA Cache Decode bucket exposed to SGLang."""

    inputs: DecodeStepInputs
    ops: DecodeOps
    dli: _DecodeDLIWorkspace
    cache_workspace: _DecodeCacheWorkspace
    attention: _DecodeAttentionWorkspace

    rank: int
    world_size: int
    q_heads: int
    batch_bucket: int
    max_context: int
    reducer_query_counts: tuple[int, ...]
    reducer_query_offset: int
    local_reducer_queries: int
    partition_width: int
    cache_capacity: int

    @classmethod
    def allocate(
        cls,
        batch_bucket: int,
        max_context: int,
        world_size: int,
        q_heads: int,
        device: torch.device | str,
        *,
        rank: int | None = None,
        group: dist.ProcessGroup | None = None,
        inputs: DecodeStepInputs | None = None,
        ops: DecodeOps | None = None,
        scratch_pool: DecodeScratchPool | None = None,
        collect_metrics: bool = False,
    ) -> DecodeGraphState:
        if batch_bucket <= 0 or max_context <= 0:
            raise ValueError("batch_bucket and max_context must be positive")
        if world_size not in DLI_WORLD_SIZES:
            raise ValueError(f"world_size must be one of {DLI_WORLD_SIZES}")
        if q_heads not in (64, 128):
            raise ValueError("q_heads must be 64 or 128")
        if q_heads % world_size:
            raise ValueError("q_heads must be divisible by world_size")
        if rank is None:
            if not dist.is_initialized():
                raise RuntimeError(
                    "rank is required before torch.distributed initialization"
                )
            rank = dist.get_rank(group)
        if not 0 <= rank < world_size:
            raise ValueError("rank is outside world_size")
        target = torch.device(device)
        if target.type == "cuda" and target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
        ops = _default_decode_ops() if ops is None else ops
        i32 = {"dtype": torch.int32, "device": target}
        inputs = (
            DecodeStepInputs.allocate(batch_bucket, target)
            if inputs is None
            else inputs
        )
        for tensor in (
            inputs.sequence_lengths,
            inputs.request_indices,
        ):
            if (
                tensor.dtype != torch.int32
                or tensor.device != target
                or tensor.shape != (batch_bucket,)
            ):
                raise ValueError(
                    "Decode step vectors must be CUDA int32 [batch_bucket]"
                )
        if (
            inputs.num_real_requests.dtype != torch.int32
            or inputs.num_real_requests.device != target
            or inputs.num_real_requests.shape != (1,)
        ):
            raise ValueError("num_real_requests must be CUDA int32 [1]")
        if (
            inputs.metadata_status.dtype != torch.int32
            or inputs.metadata_status.device != target
            or inputs.metadata_status.shape != (1,)
        ):
            raise ValueError("metadata_status must be CUDA int32 [1]")
        base, remainder = divmod(batch_bucket, world_size)
        reducer_counts = tuple(
            base + int(peer < remainder) for peer in range(world_size)
        )
        reducer_offset = sum(reducer_counts[:rank])
        local_queries = reducer_counts[rank]
        width = DLI_TOPK // world_size
        payload_width = width + 1
        capacity = 2 * width

        config = ops._dsa_cache_decode_workspace_config(
            inputs.sequence_lengths, q_heads
        )
        num_sm_parts, sched_words, total_num_splits = map(int, config)
        scheduler = torch.empty((num_sm_parts, sched_words), **i32)
        splits = torch.empty(batch_bucket + 1, **i32)
        ops._dsa_cache_decode_prepare_metadata(
            inputs.sequence_lengths, scheduler, splits, width, q_heads
        )

        use_pool = (
            scratch_pool is not None
            and batch_bucket <= scratch_pool.max_batch_bucket
            and world_size == scratch_pool.world_size
            and q_heads == scratch_pool.q_heads
        )

        def _alloc_or_slice(
            buf: torch.Tensor | None,
            shape: tuple[int, ...],
            dtype: torch.dtype,
        ) -> torch.Tensor:
            if use_pool and buf is not None:
                return DecodeScratchPool.slice_view(buf, shape)
            return torch.empty(shape, dtype=dtype, device=target)

        query_candidate_lengths = torch.empty(local_queries, **i32)
        send_candidates = _alloc_or_slice(
            scratch_pool.send_candidates_buf if use_pool else None,
            (batch_bucket * DLI_TOPK, 2),
            torch.int32,
        )
        recv_candidates = (
            send_candidates
            if world_size == 1
            else _alloc_or_slice(
                scratch_pool.recv_candidates_buf if use_pool else None,
                (world_size * local_queries * DLI_TOPK, 2),
                torch.int32,
            )
        )
        if world_size == 1:
            rank_topk = _alloc_or_slice(
                scratch_pool.recv_payload_buf if use_pool else None,
                (batch_bucket, 1, width),
                torch.int32,
            )
            recv_payload = rank_topk[:, 0]
            partitioned_payload = rank_topk
        else:
            recv_payload = _alloc_or_slice(
                scratch_pool.recv_payload_buf if use_pool else None,
                (batch_bucket, payload_width),
                torch.int32,
            )
            partitioned_payload = _alloc_or_slice(
                scratch_pool.partitioned_payload_buf if use_pool else None,
                (world_size, local_queries, payload_width),
                torch.int32,
            )
            rank_topk = recv_payload[:, :width].unsqueeze(1)
        cache_workspace = _DecodeCacheWorkspace(
            physical_topk=_alloc_or_slice(
                scratch_pool.physical_topk_buf if use_pool else None,
                (batch_bucket, 1, width),
                torch.int32,
            ),
            cache_metrics=(
                _alloc_or_slice(
                    scratch_pool.cache_metrics_buf if use_pool else None,
                    (batch_bucket, 3),
                    torch.int32,
                )
                if collect_metrics
                else torch.empty((0, 3), **i32)
            ),
            status=_alloc_or_slice(
                scratch_pool.status_buf if use_pool else None,
                (batch_bucket,),
                torch.int32,
            ),
        )
        attention_out = _alloc_or_slice(
            scratch_pool.attention_out_buf if use_pool else None,
            (batch_bucket, 1, q_heads, D_V),
            torch.bfloat16,
        )
        attention_lse = _alloc_or_slice(
            scratch_pool.attention_lse_buf if use_pool else None,
            (batch_bucket, 1, q_heads),
            torch.float32,
        )
        lse_accum = _alloc_or_slice(
            scratch_pool.lse_accum_buf if use_pool else None,
            (total_num_splits, 1, q_heads),
            torch.float32,
        )
        o_accum = _alloc_or_slice(
            scratch_pool.o_accum_buf if use_pool else None,
            (total_num_splits, 1, q_heads, D_V),
            torch.float32,
        )
        if world_size == 1:
            a2a = None
        else:
            a2a_bytes = PackedA2AShape(
                world_size, batch_bucket, q_heads // world_size, D_V
            ).total_bytes
            a2a = _DecodeA2AWorkspace(
                send_bytes=_alloc_or_slice(
                    scratch_pool.a2a_send_bytes_buf if use_pool else None,
                    (a2a_bytes,),
                    torch.uint8,
                ),
                recv_bytes=_alloc_or_slice(
                    scratch_pool.a2a_recv_bytes_buf if use_pool else None,
                    (a2a_bytes,),
                    torch.uint8,
                ),
            )
        return cls(
            inputs=inputs,
            ops=ops,
            dli=_DecodeDLIWorkspace(
                local_token_counts=torch.empty(batch_bucket, **i32),
                local_score_starts=torch.empty(batch_bucket, **i32),
                recv_offsets=(
                    torch.arange(world_size * local_queries, **i32).view(
                        world_size, local_queries
                    )
                    * DLI_TOPK
                ),
                query_source_offsets=torch.empty((world_size, local_queries), **i32),
                query_candidate_lengths=query_candidate_lengths,
                send_candidates=send_candidates,
                recv_candidates=recv_candidates,
                partitioned_payload=partitioned_payload,
                recv_payload=recv_payload,
                rank_topk=rank_topk,
                valid_lengths=(
                    query_candidate_lengths
                    if world_size == 1
                    else recv_payload[:, width]
                ),
            ),
            cache_workspace=cache_workspace,
            attention=_DecodeAttentionWorkspace(
                physical_topk=cache_workspace.physical_topk,
                out=attention_out,
                lse=attention_lse,
                out_decode=attention_out[:, 0],
                lse_decode=attention_lse[:, 0],
                tile_scheduler_metadata=scheduler,
                num_splits=splits,
                lse_accum=lse_accum,
                o_accum=o_accum,
                a2a=a2a,
            ),
            rank=rank,
            world_size=world_size,
            q_heads=q_heads,
            batch_bucket=batch_bucket,
            max_context=max_context,
            reducer_query_counts=reducer_counts,
            reducer_query_offset=reducer_offset,
            local_reducer_queries=local_queries,
            partition_width=width,
            cache_capacity=capacity,
        )

    @property
    def candidate_input_split_sizes(self) -> tuple[int, ...]:
        return tuple(count * DLI_TOPK for count in self.reducer_query_counts)

    @property
    def candidate_output_split_sizes(self) -> tuple[int, ...]:
        return (self.local_reducer_queries * DLI_TOPK,) * self.world_size

    @property
    def selected_input_split_sizes(self) -> tuple[int, ...]:
        return (self.local_reducer_queries,) * self.world_size

    @property
    def selected_output_split_sizes(self) -> tuple[int, ...]:
        return self.reducer_query_counts

    @property
    def packed_shape(self) -> PackedA2AShape:
        return PackedA2AShape(
            self.world_size,
            self.batch_bucket,
            self.q_heads // self.world_size,
            D_V,
        )

    def make_collective_plans(
        self, factory: _CollectivePlanFactory
    ) -> DecodeCollectivePlans | None:
        """Bind the three fixed A2As before capture without exposing workspaces."""

        if self.world_size == 1:
            return None

        dli = self.dli
        payload_width = self.partition_width + 1
        return DecodeCollectivePlans(
            candidate=factory.make_graph_all_to_all_plan(
                dli.send_candidates,
                dli.recv_candidates,
                list(self.candidate_input_split_sizes),
                list(self.candidate_output_split_sizes),
            ),
            selected_indices=factory.make_graph_all_to_all_plan(
                dli.partitioned_payload.view(
                    self.world_size * self.local_reducer_queries, payload_width
                ),
                dli.recv_payload,
                list(self.selected_input_split_sizes),
                list(self.selected_output_split_sizes),
            ),
            output_lse=factory.make_graph_all_to_all_plan(
                self.attention.a2a.send_bytes,
                self.attention.a2a.recv_bytes,
            ),
        )

    @torch.inference_mode()
    def prepare_step_(self) -> None:
        """Build the only dynamic DLI metadata once before all model layers."""

        inputs = self.inputs
        dli = self.dli
        self.ops._dsa_dist_materialize_decode_metadata(
            inputs.sequence_lengths,
            inputs.num_real_requests,
            dli.local_token_counts,
            dli.local_score_starts,
            dli.query_source_offsets,
            dli.query_candidate_lengths,
            self.rank,
            self.world_size,
            self.reducer_query_offset,
        )

    def _ensure_rep_partition_buffers(self) -> None:
        if (
            getattr(self, "_rep_partition_bufs", None) is not None
            or self.world_size == 1
        ):
            return
        device = self.dli.send_candidates.device
        i32 = {"dtype": torch.int32, "device": device}
        w, b = self.world_size, self.batch_bucket
        recv_offsets = torch.zeros((w, b), **i32)
        recv_offsets[0].copy_(torch.arange(b, **i32) * DLI_TOPK)
        source_offsets = torch.zeros((w, b), **i32)
        cand_lens = torch.empty((b,), **i32)
        payload = torch.empty((w, b, self.partition_width + 1), **i32)
        self._rep_partition_bufs = (recv_offsets, source_offsets, cand_lens, payload)

    @torch.inference_mode()
    def run_layer_(
        self,
        host_view: DSAHostView,
        cache_view: DecodeCacheView,
        q: torch.Tensor,
        local_indexer_scores: torch.Tensor | None,
        collectives: DecodeCollectivePlans | None,
        output: torch.Tensor,
        *,
        host_pool: torch.Tensor,
        device_pool: torch.Tensor,
        fresh_kv: torch.Tensor,
        layer_id: int,
        reuse_selection: bool = False,
        softmax_scale: float = D_QK**-0.5,
        replicated_indexer: bool = False,
    ) -> None:
        """Execute one layer with its statically selected communication plan.

        ``reuse_selection`` is true only for a model-declared skip-Indexer
        layer.  The prior non-skip layer's rank-local positions stay in
        ``dli.rank_topk``/``dli.valid_lengths`` and only the packed output A2A
        runs.  This is a capture-time Python choice, never a replay-time GPU
        branch.
        """

        inputs = self.inputs
        dli = self.dli
        attention = self.attention
        if not reuse_selection:
            if local_indexer_scores is None:
                raise ValueError("non-skip Decode layer requires Indexer scores")
            if replicated_indexer:
                from sgl_kernel import fast_topk_v2

                topk = fast_topk_v2(
                    local_indexer_scores, inputs.sequence_lengths, DLI_TOPK
                )
                if self.world_size == 1:
                    dli.rank_topk[:, 0, :].copy_(topk)
                    torch.clamp(
                        inputs.sequence_lengths,
                        min=0,
                        max=DLI_TOPK,
                        out=dli.valid_lengths,
                    )
                else:
                    self._ensure_rep_partition_buffers()
                    recv_off, src_off, cand_lens, payload = self._rep_partition_bufs
                    dli.send_candidates[:, 1].copy_(topk.reshape(-1))
                    torch.clamp(
                        inputs.sequence_lengths,
                        min=0,
                        max=DLI_TOPK,
                        out=cand_lens,
                    )
                    src_off[1:].copy_(cand_lens.unsqueeze(0))
                    self.ops.dsa_dist_select_partition_topk(
                        dli.send_candidates,
                        recv_off,
                        src_off,
                        cand_lens,
                        payload,
                        self.world_size,
                    )
                    dli.rank_topk[:, 0, :].copy_(
                        payload[self.rank, :, : self.partition_width]
                    )
                    dli.valid_lengths.copy_(
                        payload[self.rank, :, self.partition_width]
                    )
            else:
                self.ops._dsa_dist_pack_decode_topk_candidates(
                    local_indexer_scores,
                    dli.local_token_counts,
                    dli.local_score_starts,
                    dli.send_candidates,
                    self.rank,
                    self.world_size,
                )
                if self.world_size == 1:
                    self.ops.dsa_dist_select_global_topk(
                        dli.send_candidates,
                        dli.recv_offsets,
                        dli.query_source_offsets,
                        dli.query_candidate_lengths,
                        dli.rank_topk[:, 0],
                    )
                else:
                    collectives.candidate.run()
                    self.ops.dsa_dist_select_partition_topk(
                        dli.recv_candidates,
                        dli.recv_offsets,
                        dli.query_source_offsets,
                        dli.query_candidate_lengths,
                        dli.partitioned_payload,
                        self.world_size,
                    )
                    collectives.selected_indices.run()

        workspace = self.cache_workspace
        self.ops._dsa_cache_decode_preallocated(
            q,
            dli.rank_topk,
            dli.valid_lengths,
            host_pool,
            device_pool,
            fresh_kv,
            host_view.host_locs,
            inputs.num_real_requests,
            inputs.metadata_status,
            inputs.request_indices,
            inputs.sequence_lengths,
            cache_view.cache_tokens,
            cache_view.lru_slots,
            cache_view.physical_slots,
            workspace.physical_topk,
            workspace.cache_metrics,
            workspace.status,
            attention.out,
            attention.lse,
            attention.tile_scheduler_metadata,
            attention.num_splits,
            attention.lse_accum,
            attention.o_accum,
            layer_id,
            softmax_scale,
        )
        if self.world_size == 1:
            if output.data_ptr() != attention.out_decode.data_ptr():
                output.copy_(attention.out_decode)
            return
        self.ops.dsa_dist_pack_a2a(
            attention.out_decode,
            attention.lse_decode,
            attention.a2a.send_bytes,
            self.world_size,
        )
        collectives.output_lse.run()
        self.ops.dsa_dist_merge_packed_a2a(
            attention.a2a.recv_bytes, output, self.world_size
        )


__all__ = [
    "DecodeCollectivePlans",
    "DecodeGraphState",
    "DecodeOps",
    "DecodeScratchPool",
    "DecodeStepInputs",
]
