from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.compilation.piecewise_context_manager import is_in_piecewise_cuda_graph
from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.attention.dsa.utils import dsa_use_prefill_cp
from sglang.srt.layers.communicator import get_attn_tp_context
from sglang.srt.layers.quantization.fp8_kernel import (
    fp8_dtype,
    per_tensor_quant_mla_fp8,
    per_token_group_quant_mla_deep_gemm_masked_fp8,
)
from sglang.srt.layers.utils.cp_utils import mla_use_prefill_cp
from sglang.srt.lora.deepseek_mla_correction import (
    apply_q_correction as apply_kv_b_lora_q_correction,
)
from sglang.srt.lora.deepseek_mla_correction import (
    apply_v_correction as apply_kv_b_lora_v_correction,
)
from sglang.srt.lora.deepseek_mla_correction import (
    is_kv_b_lora_active,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_token_to_kv_pool,
)
from sglang.srt.models.deepseek_common.utils import (
    FORWARD_ABSORB_CORE_ATTENTION_BACKENDS,
    _is_cpu,
    _is_cublas_ge_129,
    _is_cuda,
    _is_gfx95_supported,
    _is_hip,
    _is_musa,
    _use_aiter,
    _use_aiter_bpreshuffle_gfx95,
    _use_aiter_gfx95,
)
from sglang.srt.server_args import get_global_server_args
from sglang.srt.state_capturer.indexer_topk import (
    maybe_capture_indexer_topk,
)
from sglang.srt.utils import BumpAllocator

_SGLANG_EXPERIMENTAL_LORA_OPTI = envs.SGLANG_EXPERIMENTAL_LORA_OPTI.get()

if TYPE_CHECKING:
    from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA

if _is_cuda:
    from sgl_kernel import bmm_fp8 as _raw_bmm_fp8

    from sglang.srt.utils.custom_op import register_custom_op

    # TODO(yuwei): remove this wrapper after sgl-kernel registers its own fake/meta impl
    # Wrap bmm_fp8 as a custom op so torch.compile does not trace into
    # torch.cuda.current_blas_handle() (which returns a non-Tensor).
    @register_custom_op(mutates_args=["out"])
    def _bmm_fp8_op(
        A: torch.Tensor,
        B: torch.Tensor,
        out: torch.Tensor,
        A_scale: torch.Tensor,
        B_scale: torch.Tensor,
    ) -> None:
        _raw_bmm_fp8(A, B, A_scale, B_scale, out.dtype, out)

    def bmm_fp8(A, B, A_scale, B_scale, dtype, out=None):
        if out is None:
            out = torch.empty(
                (A.shape[0], A.shape[1], B.shape[2]),
                device=A.device,
                dtype=dtype,
            )
        _bmm_fp8_op(A, B, out, A_scale, B_scale)
        return out


if _use_aiter:
    # aiter ROCm/aiter#2958 renamed the public `fused_qk_rmsnorm` in
    # `aiter.ops.fused_qk_norm_rope_cache_quant` to a private `_fused_qk_rmsnorm`
    # and introduced a unified entry point in `aiter.ops.fused_qk_rmsnorm_group_quant`
    # with a different (in-place, kwarg-only, no-return) signature. Probe for the
    # new symbol first so SGLang works with both pre- and post-#2958 aiter without
    # requiring the docker pin to be bumped atomically.
    try:
        from aiter.ops.enum import QuantType as _AiterQuantType
        from aiter.ops.fused_qk_rmsnorm_group_quant import (
            fused_qk_rmsnorm as _aiter_fused_qk_rmsnorm_unified,
        )

        def fused_qk_rmsnorm_bf16(q, q_weight, q_eps, k, k_weight, k_eps):
            q_out = torch.empty_like(q)
            k_out = torch.empty_like(k)
            _aiter_fused_qk_rmsnorm_unified(
                q_out_quantized=q_out,
                k_out=k_out,
                q=q,
                q_weight=q_weight,
                q_epsilon=q_eps,
                k=k,
                k_weight=k_weight,
                k_epsilon=k_eps,
                quant_type=_AiterQuantType.No,
            )
            return q_out, k_out

    except ImportError:
        from aiter.ops.fused_qk_norm_rope_cache_quant import (
            fused_qk_rmsnorm as fused_qk_rmsnorm_bf16,
        )

    from aiter.ops.triton.batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant import (
        batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant,
    )
if _use_aiter_gfx95:
    from aiter.ops.triton.fused_fp8_quant import (
        fused_flatten_fp8_group_quant,
        fused_rms_fp8_group_quant,
    )

    from sglang.srt.layers.quantization.rocm_mxfp4_utils import (
        batched_gemm_afp4wfp4_pre_quant,
        fused_flatten_mxfp4_quant,
        fused_rms_mxfp4_quant,
    )
    from sglang.srt.layers.rocm_linear_utils import fused_qk_rope_cat_and_cache_mla


class DeepseekMLAForwardMixin:
    def init_mla_forward(self: DeepseekV2AttentionMLA):
        self.flashinfer_mla_disable_ragged = (
            get_global_server_args().flashinfer_mla_disable_ragged
        )

    def _dsa_cache_distributed_prefill(
        self: DeepseekV2AttentionMLA, forward_batch: ForwardBatch
    ) -> bool:
        """True for EXTEND batches routed through the distributed path.

        The backend carries the query-owner plan; the model's job per layer is
        the absorbed full-head Q (576-wide) for its owned rows — distributed prefill
        attends the packed full KV exactly like Decode, plus the row-local owner scores.
        """

        return self.enable_dsa_cache and forward_batch.forward_mode.is_extend()

    def _masked_grouped_q_absorb(
        self: DeepseekV2AttentionMLA,
        q_nope: torch.Tensor,
        w_kc: torch.Tensor,
        w_scale_k: torch.Tensor,
        num_heads: int,
    ) -> torch.Tensor:
        """Absorb masked-grouped fp8 Q heads against a kc weight (deep_gemm)."""

        (
            q_value,
            q_scale,
            masked_m,
            expected_m,
            aligned_m,
        ) = per_token_group_quant_mla_deep_gemm_masked_fp8(q_nope.transpose(0, 1))
        output = q_nope.new_empty((num_heads, aligned_m, self.kv_lora_rank))
        deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_masked(
            (q_value, q_scale),
            (w_kc, w_scale_k),
            output,
            masked_m,
            expected_m,
        )
        return output[:, :expected_m]

    def _project_dsa_cache_full_q_nope(
        self: DeepseekV2AttentionMLA,
        q_nope: torch.Tensor,
        zero_allocator: BumpAllocator,
        *,
        out_nope: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Absorb all checkpoint-ordered Q heads with replicated production W.

        Returns a ``[num_heads, rows, kv_lora_rank]`` tensor (or view) so the
        caller's ``.transpose(0, 1)`` yields ``[rows, num_heads, kv_lora_rank]``.
        When ``out_nope`` (shape ``[rows, num_heads, kv_lora_rank]``) is
        supplied, the BF16 path writes directly into ``out_nope`` via strided
        ``torch.bmm``, eliminating both intermediate allocation and the later
        ``torch.cat`` / ``.copy_`` into ``full_q``.
        """

        if self.w_kc_full is None:
            raise RuntimeError("DSA Cache full w_kc was not initialized")
        if q_nope.size(0) == 0:
            if out_nope is not None:
                return out_nope.transpose(0, 1)
            return q_nope.new_empty((self.num_heads, 0, self.kv_lora_rank))
        q_heads_first = q_nope.transpose(0, 1)
        if self.use_deep_gemm_bmm:
            res = self._masked_grouped_q_absorb(
                q_nope, self.w_kc_full, self.w_scale_k_full, self.num_heads
            )
            if out_nope is not None:
                out_nope.copy_(res.transpose(0, 1))
                return out_nope.transpose(0, 1)
            return res
        if self.w_kc_full.dtype == torch.float8_e4m3fn:
            world_size = self.num_heads // self.num_local_heads
            outputs = []
            for shard in range(world_size):
                begin = shard * self.num_local_heads
                end = begin + self.num_local_heads
                q_value, q_scale = per_tensor_quant_mla_fp8(
                    q_heads_first[begin:end],
                    (
                        torch.zeros((1,), dtype=torch.float32, device=q_nope.device)
                        if _is_cublas_ge_129
                        else zero_allocator.allocate(1)
                    ),
                )
                outputs.append(
                    bmm_fp8(
                        q_value,
                        self.w_kc_full[begin:end],
                        q_scale,
                        self.w_scale_full[shard, :1],
                        torch.bfloat16,
                    )
                )
            res = torch.cat(outputs, dim=0)
            if out_nope is not None:
                out_nope.copy_(res.transpose(0, 1))
                return out_nope.transpose(0, 1)
            return res
        if out_nope is not None:
            out_heads_first = out_nope.transpose(0, 1)
            torch.bmm(q_heads_first, self.w_kc_full, out=out_heads_first)
            return out_heads_first
        return torch.bmm(q_heads_first, self.w_kc_full)

    def _project_dsa_cache_full_v(
        self: DeepseekV2AttentionMLA,
        attn_output: torch.Tensor,
        zero_allocator: BumpAllocator | None = None,
        *,
        heads_first_out: bool = False,
        out_buf: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """One full ``W_vc`` over all checkpoint-ordered heads.

        Query-owned distributed-prefill rows arrive as BF16 ``[rows, H_Q, 512]``
        full-head attention output. When ``heads_first_out=True``, returns BF16
        ``[H_Q, rows, D_OUT]`` (writing into ``out_buf`` when provided) so
        ``exchange_prefill_output`` packs directly into the static A2A send
        buffer in a single pass instead of transposing twice.
        """

        if getattr(self, "_dsa_tp_head_parallel", False):
            local_out = attn_output[:, : self.num_local_heads, :]
            heads_first = local_out.transpose(0, 1)
            if heads_first_out:
                if out_buf is not None:
                    local_buf = out_buf[: self.num_local_heads]
                    torch.bmm(heads_first, self.w_vc, out=local_buf)
                    return local_buf
                return torch.bmm(heads_first, self.w_vc)
            projected = torch.empty(
                (local_out.shape[0], self.num_local_heads, self.v_head_dim),
                dtype=local_out.dtype,
                device=local_out.device,
            )
            torch.bmm(heads_first, self.w_vc, out=projected.transpose(0, 1))
            return projected

        if self.w_vc_full is None:
            raise RuntimeError("DSA Cache full w_vc was not initialized")
        heads_first = attn_output.transpose(0, 1)
        if self.use_deep_gemm_bmm:
            (
                attn_output_val,
                attn_output_scale,
                masked_m,
                expected_m,
                aligned_m,
            ) = per_token_group_quant_mla_deep_gemm_masked_fp8(heads_first)
            projected = attn_output.new_empty(
                (self.num_heads, aligned_m, self.v_head_dim)
            )
            deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_masked(
                (attn_output_val, attn_output_scale),
                (self.w_vc_full, self.w_scale_v_full),
                projected,
                masked_m,
                expected_m,
            )
            sliced = projected[:, :expected_m, :]
            return sliced if heads_first_out else sliced.transpose(0, 1).contiguous()
        if self.w_vc_full.dtype == torch.float8_e4m3fn:
            world_size = self.num_heads // self.num_local_heads
            outputs = []
            for shard in range(world_size):
                begin = shard * self.num_local_heads
                end = begin + self.num_local_heads
                value, scale = per_tensor_quant_mla_fp8(
                    heads_first[begin:end],
                    (
                        torch.zeros(
                            (1,), dtype=torch.float32, device=attn_output.device
                        )
                        if _is_cublas_ge_129 or zero_allocator is None
                        else zero_allocator.allocate(1)
                    ),
                )
                outputs.append(
                    bmm_fp8(
                        value,
                        self.w_vc_full[begin:end],
                        scale,
                        self.w_scale_vc_scalar_full[shard, :1],
                        torch.bfloat16,
                    )
                )
            merged = torch.cat(outputs, dim=0)
            return merged if heads_first_out else merged.transpose(0, 1).contiguous()
        if heads_first_out:
            if out_buf is not None:
                torch.bmm(heads_first, self.w_vc_full, out=out_buf)
                return out_buf
            return torch.bmm(heads_first, self.w_vc_full)
        projected = torch.empty(
            (attn_output.shape[0], self.num_heads, self.v_head_dim),
            dtype=attn_output.dtype,
            device=attn_output.device,
        )
        torch.bmm(
            heads_first,
            self.w_vc_full,
            out=projected.transpose(0, 1),
        )
        return projected

    _project_dsa_cache_full_v._supports_heads_first_out = True

    def forward_absorb_prepare(
        self: DeepseekV2AttentionMLA,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        zero_allocator: BumpAllocator,
        llama_4_scaling: Optional[torch.Tensor] = None,
        prev_topk_indices: Optional[torch.Tensor] = None,
    ):
        from sglang.srt.model_executor.cuda_graph_runner import get_is_capture_mode

        q_lora = None
        topk_indices = None
        dsa_cache_decode = (
            self.enable_dsa_cache and forward_batch.forward_mode.is_decode_or_idle()
        )
        dsa_cache_distributed_prefill = self._dsa_cache_distributed_prefill(
            forward_batch
        )
        if dsa_cache_distributed_prefill and is_kv_b_lora_active(self):
            raise ValueError("kv_b LoRA is incompatible with distributed DSA prefill")
        owned_rows = (
            get_attn_backend().distributed_prefill_owned_rows
            if dsa_cache_distributed_prefill
            else None
        )
        if self.q_lora_rank is not None:
            q, latent_cache = (
                get_attn_tp_context()
                .fetch_qkv_latent()
                .split(
                    [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                    dim=-1,
                )
            )
            k_nope = latent_cache[..., : self.kv_lora_rank]
            if dsa_cache_distributed_prefill:
                # Distributed prefill only stages & quantizes this rank's owned
                # rows; avoid computing kv_a_layernorm over non-owned rows.
                q = self.q_a_layernorm(q)
                k_nope = k_nope[owned_rows]
                if k_nope.size(0) > 0:
                    k_nope = self.kv_a_layernorm(k_nope)
            elif self.alt_stream is not None and get_is_capture_mode():
                # overlap qk norm
                current_stream = torch.cuda.current_stream()
                self.alt_stream.wait_stream(current_stream)
                q = self.q_a_layernorm(q)
                with torch.cuda.stream(self.alt_stream):
                    k_nope = self.kv_a_layernorm(k_nope)
                current_stream.wait_stream(self.alt_stream)
            else:
                if _use_aiter_gfx95 and self.q_b_proj.weight.dtype == torch.uint8:
                    q, _, k_nope, *_ = fused_rms_mxfp4_quant(
                        q,
                        self.q_a_layernorm.weight,
                        self.q_a_layernorm.variance_epsilon,
                        k_nope,
                        self.kv_a_layernorm.weight,
                        self.kv_a_layernorm.variance_epsilon,
                    )
                else:
                    q_lora = None
                    if (
                        _use_aiter_gfx95
                        and self.q_b_proj.weight.dtype == torch.float8_e4m3fn
                    ):
                        if self.use_dsa:
                            q_quanted, q_lora, k_nope, _ = fused_rms_fp8_group_quant(
                                q,
                                self.q_a_layernorm.weight,
                                self.q_a_layernorm.variance_epsilon,
                                k_nope,
                                self.kv_a_layernorm.weight,
                                self.kv_a_layernorm.variance_epsilon,
                                group_size=128,
                                dtype_quant=torch.float8_e4m3fn,
                                res1=None,
                                output_unquantized_inp1=True,
                                transpose_scale=_use_aiter_bpreshuffle_gfx95,
                            )
                            q = q_quanted
                        else:
                            q, _, k_nope, _ = fused_rms_fp8_group_quant(
                                q,
                                self.q_a_layernorm.weight,
                                self.q_a_layernorm.variance_epsilon,
                                k_nope,
                                self.kv_a_layernorm.weight,
                                self.kv_a_layernorm.variance_epsilon,
                                group_size=128,
                                dtype_quant=torch.float8_e4m3fn,
                                res1=None,
                                output_unquantized_inp1=False,
                                transpose_scale=_use_aiter_bpreshuffle_gfx95,
                            )

                    elif _use_aiter:
                        q, k_nope = fused_qk_rmsnorm_bf16(
                            q,
                            self.q_a_layernorm.weight,
                            self.q_a_layernorm.variance_epsilon,
                            k_nope,
                            self.kv_a_layernorm.weight,
                            self.kv_a_layernorm.variance_epsilon,
                        )
                    else:
                        q = self.q_a_layernorm(q)
                        k_nope = self.kv_a_layernorm(k_nope)

            # q_lora needed by indexer
            if self.use_dsa:
                if q_lora is None:
                    q_lora = q

            def score_or_reuse_indexer():
                # Shared skip_topk layers have no Indexer weights in the
                # checkpoint, so they must reuse the carried selection; only
                # the nextn layer may score when no prior selection exists.
                # Do NOT widen this to `or prev_topk_indices is None`: that
                # recomputes with an uninitialized indexer whenever
                # cross-layer propagation is unavailable (e.g. the TBO op
                # path drops topk_indices), reintroducing >index_topk
                # garbling.  The is_nextn clause is the sole intentional
                # fallback (layer 78 has its own weights).
                if self.skip_topk and not (self.is_nextn and prev_topk_indices is None):
                    if dsa_cache_distributed_prefill:
                        # Native skip layers reuse the workspace owner TopK
                        # (reuse_selection); no carried selection crosses layers.
                        return None
                    return (
                        prev_topk_indices
                        if dsa_cache_decode
                        else maybe_capture_indexer_topk(
                            self.layer_id, prev_topk_indices
                        )
                    )
                if dsa_cache_decode:
                    return get_attn_backend().score_indexer(
                        self.indexer,
                        hidden_states,
                        q_lora,
                        positions,
                        forward_batch,
                        self.layer_id,
                    )
                if dsa_cache_distributed_prefill:
                    backend = get_attn_backend()
                    backend.prepare_distributed_prefill_indexer(
                        self.indexer,
                        hidden_states,
                        q_lora,
                        positions,
                        self.layer_id,
                    )
                    return None
                return self.indexer(
                    x=hidden_states,
                    q_lora=q_lora,
                    positions=positions,
                    forward_batch=forward_batch,
                    layer_id=self.layer_id,
                )

            # overlap q_b_proj and indexer during decode (skip alt_stream sync
            # when skip_topk reuses the previous layer's selection with no GPU work)
            if (
                self.alt_stream is not None
                and get_is_capture_mode()
                and forward_batch.forward_mode.is_decode_or_idle()
                and q_lora is not None
                and not (self.skip_topk and not (self.is_nextn and prev_topk_indices is None))
            ):
                current_stream = torch.cuda.current_stream()
                self.alt_stream.wait_stream(current_stream)
                with torch.cuda.stream(self.alt_stream):
                    k_nope = k_nope.unsqueeze(1)
                    if dsa_cache_decode and not getattr(
                        self, "_dsa_tp_head_parallel", False
                    ):
                        q_proj = (
                            self.q_b_proj
                            if self.q_b_proj_full is None
                            else self.q_b_proj_full
                        )
                        q = q_proj(q)[0].view(-1, self.num_heads, self.qk_head_dim)
                    else:
                        q = self.q_b_proj(q)[0].view(
                            -1, self.num_local_heads, self.qk_head_dim
                        )
                topk_indices = score_or_reuse_indexer()
                current_stream.wait_stream(self.alt_stream)
            else:
                k_nope = k_nope.unsqueeze(1)
                tp_hp = getattr(self, "_dsa_tp_head_parallel", False)
                if dsa_cache_decode and not tp_hp:
                    q_proj = (
                        self.q_b_proj
                        if self.q_b_proj_full is None
                        else self.q_b_proj_full
                    )
                    q = q_proj(q)[0].view(-1, self.num_heads, self.qk_head_dim)
                elif dsa_cache_distributed_prefill and not tp_hp:
                    # Raw full-Q for this rank's owned query rows only; the
                    # backend's plan owns the row interval.  Ragged chunks can
                    # leave a rank with zero rows — keep explicit shapes so
                    # empty views stay unambiguous.
                    q_rows = q[owned_rows]
                    q_proj = (
                        self.q_b_proj
                        if self.q_b_proj_full is None
                        else self.q_b_proj_full
                    )
                    q = q_proj(q_rows)[0].view(
                        q_rows.size(0), self.num_heads, self.qk_head_dim
                    )
                else:
                    q = self.q_b_proj(q)[0].view(
                        -1, self.num_local_heads, self.qk_head_dim
                    )
                if q_lora is not None:
                    topk_indices = score_or_reuse_indexer()
        else:
            q = self.q_proj(hidden_states)[0].view(
                -1, self.num_local_heads, self.qk_head_dim
            )
            latent_cache = self.kv_a_proj_with_mqa(hidden_states)[0]
            k_nope = latent_cache[..., : self.kv_lora_rank]
            k_nope = self.kv_a_layernorm(k_nope).unsqueeze(1)

        q_nope, q_pe = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        if dsa_cache_distributed_prefill:
            k_pe = latent_cache[owned_rows, self.kv_lora_rank :].unsqueeze(1)
            if self.rotary_emb is not None and owned_rows.stop > owned_rows.start:
                # Single RoPE call over this rank's owned Q and K rows only
                # (eliminates 50% Q-RoPE and 93.75% K-RoPE redundancy).
                q_pe, k_pe = self.rotary_emb(positions[owned_rows], q_pe, k_pe)
        else:
            k_pe = latent_cache[..., self.kv_lora_rank :].unsqueeze(1)

        _kvb_q = None
        if _SGLANG_EXPERIMENTAL_LORA_OPTI:
            # Fork the kv_b q-correction A-step onto the LoRA side stream to overlap the bmm.
            from sglang.srt.lora.trtllm_lora_temp.deepseek_mla_correction import (
                kv_b_lora_q_prepare,
            )

            _kvb_q = kv_b_lora_q_prepare(self, q_nope)

        if (dsa_cache_decode or dsa_cache_distributed_prefill) and not getattr(
            self, "_dsa_tp_head_parallel", False
        ):
            # Both DSA Cache paths attend with the absorbed full-head Q
            # (q[H, 576] = cat(q_nope @ W_kc_full, q_rope) against the packed
            # 656B KV); write absorbed Q_nope directly into the pre-allocated
            # full_q buffer when LoRA correction is inactive.
            out_nope = None
            if not _SGLANG_EXPERIMENTAL_LORA_OPTI and not is_kv_b_lora_active(self):
                backend = get_attn_backend()
                target_full_q = (
                    backend.distributed_prefill_full_q
                    if dsa_cache_distributed_prefill
                    else backend.decode_full_q
                )
                if target_full_q is not None and target_full_q.size(0) == q_nope.size(0):
                    out_nope = target_full_q[:, :, : self.kv_lora_rank]
            q_nope_out = self._project_dsa_cache_full_q_nope(
                q_nope, zero_allocator, out_nope=out_nope
            )
        elif self.use_deep_gemm_bmm:
            q_nope_out = self._masked_grouped_q_absorb(
                q_nope, self.w_kc, self.w_scale_k, self.num_local_heads
            )
        elif _is_hip:
            # TODO(haishaw): add bmm_fp8 to ROCm
            if _use_aiter_gfx95 and self.w_kc.dtype == torch.uint8:
                x = q_nope.transpose(0, 1)
                q_nope_out = torch.empty(
                    x.shape[0],
                    x.shape[1],
                    self.w_kc.shape[2],
                    device=x.device,
                    dtype=torch.bfloat16,
                )
                batched_gemm_afp4wfp4_pre_quant(
                    x,
                    self.w_kc.transpose(-2, -1),
                    self.w_scale_k.transpose(-2, -1),
                    torch.bfloat16,
                    q_nope_out,
                )
            else:
                if (_use_aiter_gfx95 and self.w_kc.dtype == torch.float8_e4m3fn) or (
                    get_is_capture_mode() and self.w_kc.dtype == torch.float8_e4m3fnuz
                ):
                    # fp8 Triton kernel: always on gfx950,
                    # cudagraph-only on gfx942 (hides launch overhead)
                    q_nope_out = batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant(
                        X=q_nope,
                        WQ=self.w_kc.transpose(-1, -2),
                        w_scale=self.w_scale,
                        group_size=128,
                        YQ=None,  # allocate (B, M, N)
                        transpose_bm=False,  # (B, M, N)
                        transpose_bm_in=True,  # (M, B, K)
                        dtype=torch.bfloat16,
                    )

                else:
                    q_nope_out = torch.bmm(
                        q_nope.to(torch.bfloat16).transpose(0, 1),
                        self.w_kc.to(torch.bfloat16) * self.w_scale,
                    )

        elif self.w_kc.dtype == torch.float8_e4m3fn:
            if _is_cpu:
                q_nope_out = torch.bmm(
                    q_nope.to(torch.bfloat16).transpose(0, 1),
                    self.w_kc.to(torch.bfloat16) * self.w_scale,
                )
            else:
                # fix bmm_fp8 error under cublas12.9 caused by bumpallocator, detail in pr#11612
                q_nope_val, q_nope_scale = per_tensor_quant_mla_fp8(
                    q_nope.transpose(0, 1),
                    (
                        torch.zeros((1,), dtype=torch.float32, device=q_nope.device)
                        if _is_cublas_ge_129
                        else zero_allocator.allocate(1)
                    ),
                )
                q_nope_out = bmm_fp8(
                    q_nope_val, self.w_kc, q_nope_scale, self.w_scale, torch.bfloat16
                )
        else:
            q_nope_out = torch.bmm(q_nope.transpose(0, 1), self.w_kc)

        q_nope_out = q_nope_out.transpose(0, 1)
        if _SGLANG_EXPERIMENTAL_LORA_OPTI:
            from sglang.srt.lora.trtllm_lora_temp.deepseek_mla_correction import (
                kv_b_lora_q_apply,
            )

            q_nope_out = kv_b_lora_q_apply(self, q_nope, q_nope_out, _kvb_q)
        elif is_kv_b_lora_active(self):
            q_nope_out = apply_kv_b_lora_q_correction(self, q_nope, q_nope_out)

        skip_rope_for_dsa_tilelang_fused = self._skip_rope_for_dsa_tilelang_fused()
        skip_rope_for_aiter_fused_mla = self._skip_rope_for_aiter_fused_mla()
        if (
            self.rotary_emb is not None
            and not dsa_cache_distributed_prefill
            and (not self._fuse_rope_for_trtllm_mla(forward_batch))
            and (not skip_rope_for_dsa_tilelang_fused)
            and (not skip_rope_for_aiter_fused_mla)
            and (not _use_aiter or not _is_gfx95_supported or self.use_dsa)
        ):
            q_pe, k_pe = self.rotary_emb(positions, q_pe, k_pe)

        if dsa_use_prefill_cp(forward_batch) or mla_use_prefill_cp(forward_batch):
            # support allgather+rerrange
            k_nope, k_pe = self.rebuild_cp_kv_cache(
                latent_cache, forward_batch, k_nope, k_pe
            )

        return (
            q_pe,
            k_pe,
            q_nope_out,
            k_nope,
            forward_batch,
            zero_allocator,
            positions,
            topk_indices,
            llama_4_scaling,
        )

    def forward_absorb_core(
        self: DeepseekV2AttentionMLA,
        q_pe,
        k_pe,
        q_nope_out,
        k_nope,
        forward_batch,
        zero_allocator,
        positions,
        topk_indices,
        llama_4_scaling,
    ):
        save_kv_cache = True
        dsa_cache_distributed_prefill = self._dsa_cache_distributed_prefill(
            forward_batch
        )

        if dsa_cache_distributed_prefill:
            # Distributed prefill: forward the absorbed roped full-head Q for
            # this rank's owned rows using the pre-allocated full_q buffer
            # (eliminating per-layer torch.cat allocations).
            if llama_4_scaling is not None:
                raise ValueError(
                    "llama_4_scaling is unsupported with distributed DSA prefill"
                )
            full_q = get_attn_backend().distributed_prefill_full_q
            if getattr(self, "_dsa_tp_head_parallel", False):
                full_q.zero_()
                if q_nope_out.size(0) > 0:
                    full_q[:, : self.num_local_heads, : self.kv_lora_rank].copy_(
                        q_nope_out
                    )
                    full_q[:, : self.num_local_heads, self.kv_lora_rank :].copy_(q_pe)
                q_input = full_q
            elif (
                full_q is not None
                and full_q.size(0) == q_nope_out.size(0)
                and q_nope_out.data_ptr() == full_q.data_ptr()
            ):
                if q_pe.size(0) > 0:
                    full_q[:, :, self.kv_lora_rank :].copy_(q_pe)
                q_input = full_q
            else:
                q_input = torch.cat([q_nope_out, q_pe], dim=-1)
            attn_output = self.attn_mqa(
                q_input,
                k_nope,
                k_nope,
                forward_batch,
                q_rope=q_pe,
                k_rope=k_pe,
                reuse_selection=bool(self.skip_topk),
                total_tokens=positions.size(0),
            )
        elif self.current_attention_backend in FORWARD_ABSORB_CORE_ATTENTION_BACKENDS:
            if self._skip_rope_for_dsa_tilelang_fused() and self.rotary_emb is not None:
                cos = self.rotary_emb.cos_cache
                sin = self.rotary_emb.sin_cache
                kv_cache_dtype = (
                    fp8_dtype if self.kv_cache_dtype == "fp8_e4m3" else q_nope_out.dtype
                )
                q_cat, _, k_pe_fused, _ = fused_qk_rope_cat_and_cache_mla(
                    q_nope_out,
                    q_pe,
                    k_nope,
                    k_pe,
                    get_token_to_kv_pool().get_key_buffer(self.attn_mqa.layer_id),
                    forward_batch.out_cache_loc,
                    positions,
                    cos,
                    sin,
                    self.attn_mqa.k_scale,
                    self.rotary_emb.is_neox_style,
                    q_out_dtype=kv_cache_dtype,
                )
                save_kv_cache = False
                # On decode, pass q_cat directly to attn_mqa with q_rope=None so
                # dsa_backend.forward_decode reuses q_cat as a zero-copy view
                # (`q.contiguous().view(...)` fast-path) instead of running the
                # redundant `concat_mla_absorb_q_general(q_nope_fused, q_pe_fused)`
                # that would otherwise rebuild a tensor byte-identical to q_cat.
                # On ROCm tilelang decode, this eliminates the
                # `CatArrayBatchedCopy<OpaqueType<1u>, ...>` kernel that used to
                # fire once per layer per decode step (~2.6 us / layer saved).
                # Prefill keeps the split form because dsa_backend.forward_extend
                # asserts `q_rope is not None`.
                if forward_batch.forward_mode.is_decode_or_idle():
                    if llama_4_scaling is not None:
                        # llama_4_scaling applies only to the q_nope portion;
                        # mutate in place via the slice view of q_cat.
                        q_cat[..., : self.kv_lora_rank] *= llama_4_scaling
                    attn_output = self.attn_mqa(
                        q_cat,
                        None,
                        None,
                        forward_batch,
                        q_rope=None,
                        k_rope=k_pe_fused,
                        save_kv_cache=save_kv_cache,
                        **(
                            dict(topk_indices=topk_indices)
                            if topk_indices is not None
                            else {}
                        ),
                    )
                else:
                    q_nope_fused = q_cat[..., : self.kv_lora_rank]
                    q_pe_fused = q_cat[..., self.kv_lora_rank :]
                    if llama_4_scaling is not None:
                        q_nope_fused *= llama_4_scaling
                    attn_output = self.attn_mqa(
                        q_nope_fused,
                        None,
                        None,
                        forward_batch,
                        q_rope=q_pe_fused,
                        k_rope=k_pe_fused,
                        save_kv_cache=save_kv_cache,
                        **(
                            dict(topk_indices=topk_indices)
                            if topk_indices is not None
                            else {}
                        ),
                    )
            else:
                extra_args = {}
                if self.current_attention_backend == "dsa_cache":
                    extra_args["reuse_selection"] = bool(self.skip_topk)
                if self._fuse_rope_for_trtllm_mla(forward_batch):
                    extra_args = {
                        "cos_sin_cache": self.rotary_emb.cos_sin_cache,
                        "is_neox": self.rotary_emb.is_neox_style,
                        "llama_4_scaling": llama_4_scaling,
                    }
                attn_output = self.attn_mqa(
                    q_nope_out,
                    k_nope,
                    k_nope,
                    forward_batch,
                    q_rope=q_pe,
                    k_rope=k_pe,
                    **extra_args,
                    **(
                        dict(topk_indices=topk_indices)
                        if topk_indices is not None
                        else {}
                    ),
                )
        else:
            if _use_aiter_gfx95:
                cos = self.rotary_emb.cos_cache
                sin = self.rotary_emb.sin_cache

                kv_cache_dtype = (
                    fp8_dtype if self.kv_cache_dtype == "fp8_e4m3" else q_nope_out.dtype
                )

                q, _, _, k = fused_qk_rope_cat_and_cache_mla(
                    q_nope_out,
                    q_pe,
                    k_nope,
                    k_pe,
                    get_token_to_kv_pool().get_key_buffer(self.attn_mqa.layer_id),
                    forward_batch.out_cache_loc,
                    positions,
                    cos,
                    sin,
                    self.attn_mqa.k_scale,
                    self.rotary_emb.is_neox_style,
                    q_out_dtype=kv_cache_dtype,
                )

                save_kv_cache = False
            else:
                q = torch.cat([q_nope_out, q_pe], dim=-1)
                k = torch.cat([k_nope, k_pe], dim=-1)

            # Apply llama 4 scaling if provided
            if llama_4_scaling is not None:
                q *= llama_4_scaling

            attn_output = self.attn_mqa(
                q,
                k,
                k_nope,
                forward_batch,
                save_kv_cache=save_kv_cache,
                **(dict(topk_indices=topk_indices) if topk_indices is not None else {}),
            )
        if dsa_cache_distributed_prefill:
            # Stage 5 already applied the replicated full W_vc; the A2A
            # returned this rank's head shard for every query row.
            attn_output = attn_output.view(-1, self.num_local_heads, self.v_head_dim)
        else:
            attn_output = attn_output.view(-1, self.num_local_heads, self.kv_lora_rank)

        _kvb_v = None
        if _SGLANG_EXPERIMENTAL_LORA_OPTI:
            # Fork the kv_b v-correction A-step onto the LoRA side stream to overlap the bmm.
            from sglang.srt.lora.trtllm_lora_temp.deepseek_mla_correction import (
                kv_b_lora_v_prepare,
            )

            _kvb_v = kv_b_lora_v_prepare(self, attn_output)

        if dsa_cache_distributed_prefill:
            attn_bmm_output = attn_output.flatten(1, 2)
        elif self.use_deep_gemm_bmm:
            (
                attn_output_val,
                attn_output_scale,
                masked_m,
                expected_m,
                aligned_m,
            ) = per_token_group_quant_mla_deep_gemm_masked_fp8(
                attn_output.transpose(0, 1)
            )
            attn_bmm_output = attn_output.new_empty(
                (self.num_local_heads, aligned_m, self.v_head_dim)
            )
            deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_masked(
                (attn_output_val, attn_output_scale),
                (self.w_vc, self.w_scale_v),
                attn_bmm_output,
                masked_m,
                expected_m,
            )
            attn_bmm_output = (
                attn_bmm_output[:, :expected_m, :].transpose(0, 1).flatten(1, 2)
            )
        elif _is_hip:
            # TODO(haishaw): add bmm_fp8 to ROCm
            if _use_aiter_gfx95 and self.w_vc.dtype == torch.uint8:
                x = attn_output.transpose(0, 1)
                B_heads, M_batch = x.shape[0], x.shape[1]
                N_vdim = self.w_vc.shape[2]
                # Allocate in (batch, heads, dim) so the post-GEMM
                # transpose+flatten is a free view instead of a copy.
                _bmm_buf = torch.empty(
                    M_batch,
                    B_heads,
                    N_vdim,
                    device=x.device,
                    dtype=torch.bfloat16,
                )
                attn_bmm_output = _bmm_buf.transpose(0, 1)
                batched_gemm_afp4wfp4_pre_quant(
                    x,
                    self.w_vc.transpose(-2, -1),
                    self.w_scale_v.transpose(-2, -1),
                    torch.bfloat16,
                    attn_bmm_output,
                )
            else:
                _bmm_buf = None
                if _use_aiter_gfx95 and self.w_kc.dtype == torch.float8_e4m3fn:
                    attn_bmm_output = batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant(
                        X=attn_output,
                        WQ=self.w_vc.transpose(-1, -2),
                        w_scale=self.w_scale,
                        group_size=128,
                        YQ=None,
                        transpose_bm=False,
                        transpose_bm_in=True,
                        dtype=torch.bfloat16,
                    )
                else:
                    attn_bmm_output = torch.bmm(
                        attn_output.to(torch.bfloat16).transpose(0, 1),
                        self.w_vc.to(torch.bfloat16) * self.w_scale,
                    )

            if _bmm_buf is not None:
                # _bmm_buf is already (batch, heads, dim) contiguous
                if self.o_proj.weight.dtype == torch.uint8:
                    attn_bmm_output = fused_flatten_mxfp4_quant(_bmm_buf)
                elif self.o_proj.weight.dtype == torch.float8_e4m3fn:
                    attn_bmm_output = fused_flatten_fp8_group_quant(
                        _bmm_buf, group_size=128, dtype_quant=torch.float8_e4m3fn
                    )
                else:
                    attn_bmm_output = _bmm_buf.flatten(1, 2)
            elif self.o_proj.weight.dtype == torch.uint8:
                attn_bmm_output = attn_bmm_output.transpose(0, 1)
                attn_bmm_output = fused_flatten_mxfp4_quant(attn_bmm_output)
            elif self.o_proj.weight.dtype == torch.float8_e4m3fn:
                attn_bmm_output = attn_bmm_output.transpose(0, 1)
                attn_bmm_output = fused_flatten_fp8_group_quant(
                    attn_bmm_output, group_size=128, dtype_quant=torch.float8_e4m3fn
                )
            else:
                attn_bmm_output = attn_bmm_output.transpose(0, 1).flatten(1, 2)

        elif self.w_vc.dtype == torch.float8_e4m3fn:
            if _is_cpu:
                attn_bmm_output = torch.bmm(
                    attn_output.to(torch.bfloat16).transpose(0, 1),
                    self.w_vc.to(torch.bfloat16) * self.w_scale,
                )
                attn_bmm_output = attn_bmm_output.transpose(0, 1).flatten(1, 2)
            else:
                attn_output_val, attn_output_scale = per_tensor_quant_mla_fp8(
                    attn_output.transpose(0, 1),
                    (
                        torch.zeros(
                            (1,), dtype=torch.float32, device=attn_output.device
                        )
                        if _is_cublas_ge_129
                        else zero_allocator.allocate(1)
                    ),
                )
                attn_bmm_output = bmm_fp8(
                    attn_output_val,
                    self.w_vc,
                    attn_output_scale,
                    self.w_scale,
                    torch.bfloat16,
                )
                attn_bmm_output = attn_bmm_output.transpose(0, 1).flatten(1, 2)
        elif _is_musa:
            attn_bmm_output = torch.bmm(
                attn_output.to(torch.bfloat16).transpose(0, 1), self.w_vc
            )
            attn_bmm_output = attn_bmm_output.transpose(0, 1).flatten(1, 2)
        else:
            if is_in_piecewise_cuda_graph():
                # torch dynamo requires out= op was called where output tensor was non-contiguous
                attn_bmm_output = (
                    torch.bmm(attn_output.transpose(0, 1), self.w_vc)
                    .transpose(0, 1)
                    .flatten(1, 2)
                )
            else:
                attn_bmm_output = torch.empty(
                    (attn_output.shape[0], self.num_local_heads * self.v_head_dim),
                    dtype=attn_output.dtype,
                    device=attn_output.device,
                )
                torch.bmm(
                    attn_output.transpose(0, 1),
                    self.w_vc,
                    out=attn_bmm_output.view(
                        -1, self.num_local_heads, self.v_head_dim
                    ).transpose(0, 1),
                )
        if _SGLANG_EXPERIMENTAL_LORA_OPTI:
            from sglang.srt.lora.trtllm_lora_temp.deepseek_mla_correction import (
                kv_b_lora_v_apply,
            )

            attn_bmm_output = kv_b_lora_v_apply(
                self, attn_output, attn_bmm_output, _kvb_v
            )
        elif is_kv_b_lora_active(self):
            attn_bmm_output = apply_kv_b_lora_v_correction(
                self, attn_output, attn_bmm_output
            )
        output, _ = self.o_proj(attn_bmm_output)

        if self.next_skip_topk is None:
            return output

        # Return topk_indices for the next layer when enabling index cache
        if not self.next_skip_topk:
            return output, None
        else:
            return output, topk_indices

    def _fuse_rope_for_trtllm_mla(
        self: DeepseekV2AttentionMLA, forward_batch: ForwardBatch
    ) -> bool:
        """
        Check if we should skip rope and do fused rope+quantize for TRTLLM MLA decode in fp8_e4m3 path.
        """
        if self.current_attention_backend in ("dsa", "nsa"):
            return (
                get_global_server_args().dsa_decode_backend == "trtllm"
                or get_global_server_args().dsa_prefill_backend == "trtllm"
            ) and get_attn_backend().kv_cache_dtype == torch.float8_e4m3fn

        return (
            self.current_attention_backend
            in ("trtllm_mla", "tokenspeed_mla", "cutedsl_mla")
            and (
                forward_batch.forward_mode.is_decode_or_idle()
                or forward_batch.forward_mode.is_target_verify()
            )
            and get_attn_backend().data_type == torch.float8_e4m3fn
        )

    def _skip_rope_for_dsa_tilelang_fused(self: DeepseekV2AttentionMLA) -> bool:
        """
        Check if we should skip rope and use fused rope+cache path for TileLang DSA on gfx95.
        """
        server_args = get_global_server_args()
        return (
            _use_aiter_gfx95
            and self.current_attention_backend in ("dsa", "nsa")
            and (
                server_args.dsa_decode_backend == "tilelang"
                or server_args.dsa_prefill_backend == "tilelang"
            )
        )

    def _skip_rope_for_aiter_fused_mla(self: DeepseekV2AttentionMLA) -> bool:
        """
        Skip rope in prepare and let the fused kernel in forward_absorb_core handle it,
        when running aiter-backend MLA on gfx95 (i.e., the `else` branch in forward_absorb_core
        that calls fused_qk_rope_cat_and_cache_mla).
        """
        return (
            _use_aiter_gfx95
            and self.current_attention_backend
            not in FORWARD_ABSORB_CORE_ATTENTION_BACKENDS
        )
