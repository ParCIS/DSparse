"""Native FP8 sparse MLA for offloaded KV, shared by prefill and decode.

Each query is an independent batch item with an explicit causal top-k row.
Cache positions remain flat physical token slots; viewing 64-slot pages does
not change the address of any token or the offload allocator's ownership.
"""
import torch
from flash_mla import flash_mla_with_kvcache, get_mla_metadata

class FP8SparseAttention:
    def __init__(self):
        self._schedules = {}

    def __call__(self, q, kv, indices, scale, v_dim):
        if q.shape[-1] != 576 or v_dim != 512 or kv.shape[-1] != 656:
            raise ValueError("Native ECHO FP8 MLA requires Q=576, latent V=512, packed KV=656")
        physical_rows = (kv.shape[0] + 63) // 64 * 64
        if not kv.is_contiguous() or kv.element_size() != 1:
            raise ValueError("FP8 KV must be contiguous one-byte packed records")
        if kv.untyped_storage().nbytes() < kv.storage_offset() + physical_rows * 656:
            raise ValueError("FP8 device KV backing storage must be padded to 64 slots")
        n, heads, _ = q.shape
        if n == 0:
            return q.new_empty((0, heads, v_dim))
        topk = indices.shape[-1]
        key = (q.device, n, heads, topk)
        if key not in self._schedules:
            # All rows have the same upper bound. Unused selections are -1.
            # Metadata is independent of token identities and logical seq lengths.
            lens = torch.full((n,), topk, dtype=torch.int32, device=q.device)
            metadata, splits = get_mla_metadata(
                lens, heads, 1, num_heads_q=heads,
                is_fp8_kvcache=True, topk=topk,
            )
            blocks = torch.empty((n, 0), dtype=torch.int32, device=q.device)
            self._schedules[key] = (lens, metadata, splits, blocks)
        lens, metadata, splits, blocks = self._schedules[key]
        indices = indices.reshape(n, 1, topk).to(torch.int32).contiguous()
        # Keep the logical view at capacity+1 for existing prefetch encodings.
        # Only the attention view exposes the physical padding, with no copy.
        indices = torch.where((indices >= 0) & (indices < kv.shape[0]), indices, -1)
        packed = kv.view(torch.float8_e4m3fn).as_strided(
            (physical_rows // 64, 64, 1, 656), (64 * 656, 656, 656, 1)
        )
        out, _ = flash_mla_with_kvcache(
            q=q.reshape(n, 1, heads, 576), k_cache=packed,
            block_table=blocks, cache_seqlens=lens, head_dim_v=v_dim,
            tile_scheduler_metadata=metadata, num_splits=splits,
            softmax_scale=scale, causal=False, is_fp8_kvcache=True,
            indices=indices,
        )
        return out[:, 0]
