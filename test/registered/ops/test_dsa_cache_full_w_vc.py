"""Closure parity: the production full-head W_vc projection vs FP32.

The production kernel is the SGLang-owned ``_project_dsa_cache_full_v``
(same bmm/deep-gemm family as the decode ``w_vc`` path, applied to the
replicated full-head replica). The reference is the FlashMLA test-only
FP32 einsum spelled inline here so the test does not import the FlashMLA
extension.
"""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla import (
    DeepseekMLAForwardMixin,
)
from sglang.srt.models.deepseek_common.deepseek_weight_loader import (
    DeepseekV2WeightLoaderMixin,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-large")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="full W_vc parity requires CUDA"
)

NUM_HEADS = 128
WORLD_SIZE = 2
LOCAL_HEADS = NUM_HEADS // WORLD_SIZE
K_DIM = 512
V_DIM = 128


class _FakeAttentionTpGroup:
    world_size = WORLD_SIZE
    rank_in_group = 0

    def __init__(self):
        # Single-process W=2 simulation: the "other rank" shard for the next
        # gather is stashed here by the test.
        self.peer_shard = None

    def all_gather_into_tensor(self, output, local):
        peer = self.peer_shard if self.peer_shard is not None else local
        output.copy_(torch.cat([local, peer], dim=0))


def _make_self_attn(seed=20260817, dtype=torch.bfloat16):
    g = torch.Generator(device="cpu").manual_seed(seed)
    shard_local = torch.randn(
        (LOCAL_HEADS, K_DIM, V_DIM), generator=g, dtype=torch.float32
    ).to(dtype)
    shard_peer = torch.randn(
        (LOCAL_HEADS, K_DIM, V_DIM), generator=g, dtype=torch.float32
    ).to(dtype)
    self_attn = SimpleNamespace(
        num_heads=NUM_HEADS,
        num_local_heads=LOCAL_HEADS,
        v_head_dim=V_DIM,
        qk_nope_head_dim=K_DIM,
        use_deep_gemm_bmm=False,
        w_vc=shard_local.to("cuda"),
        w_scale=1.0,
        w_scale_v=None,
        w_vc_full=None,
        w_scale_v_full=None,
        w_scale_vc_scalar_full=None,
    )
    return self_attn, shard_local.to("cuda"), shard_peer.to("cuda")


def test_full_w_vc_replica_layout_and_production_projection_parity():
    self_attn, shard_local, shard_peer = _make_self_attn()
    group = _FakeAttentionTpGroup()

    import sglang.srt.models.deepseek_common.deepseek_weight_loader as loader_mod

    original = loader_mod.get_attention_tp_group
    loader_mod.get_attention_tp_group = lambda: group
    # The non-deep-gemm path gathers the transposed-contiguous backing of the
    # peer shard, mirroring what the other rank would hold.
    group.peer_shard = shard_peer.transpose(1, 2).contiguous()
    try:
        DeepseekV2WeightLoaderMixin._replicate_dsa_cache_weight(
            self_attn,
            weight_attr="w_vc",
            full_weight_attr="w_vc_full",
            scale_attr="w_scale_v",
            full_scale_attr="w_scale_v_full",
            full_scalar_scale_attr="w_scale_vc_scalar_full",
            require_tensor_scale=True,
        )
    finally:
        loader_mod.get_attention_tp_group = original

    # The replica restores the checkpoint head order and rebinds local w_vc as a zero-copy slice.
    assert self_attn.w_vc_full.shape == (NUM_HEADS, K_DIM, V_DIM)
    assert torch.equal(self_attn.w_vc_full[:LOCAL_HEADS], shard_local)
    assert torch.equal(self_attn.w_vc_full[LOCAL_HEADS:], shard_peer)
    assert self_attn.w_vc.data_ptr() == self_attn.w_vc_full[:LOCAL_HEADS].data_ptr()

    # Production projection vs FP32 reference. Thresholds follow BF16
    # numerics rather than an absolute bound: outputs reach |x|~50 where one
    # BF16 ULP is 0.25, and bmm-vs-einsum accumulation order may differ by a
    # few ULP. Pre-registered: per-row cosine >= 0.9999 and max relative
    # diff (vs |reference| + 1e-3) <= 0.02 (~5x BF16 relative precision).
    rows = 1024
    g = torch.Generator(device="cpu").manual_seed(7)
    attn_output = (
        torch.randn((rows, NUM_HEADS, K_DIM), generator=g, dtype=torch.float32)
        .mul(0.5)
        .to(torch.bfloat16)
        .to("cuda")
    )
    projected = DeepseekMLAForwardMixin._project_dsa_cache_full_v(
        self_attn, attn_output
    )
    assert projected.shape == (rows, NUM_HEADS, V_DIM)
    assert projected.dtype == torch.bfloat16

    reference = torch.einsum(
        "qhd,hdv->qhv",
        attn_output.float(),
        self_attn.w_vc_full.float(),
    ).to(torch.bfloat16)

    diff = (projected.float() - reference.float()).abs()
    flat_out = projected.float().flatten(1)
    flat_ref = reference.float().flatten(1)
    cosine = torch.nn.functional.cosine_similarity(flat_out, flat_ref, dim=1)
    rel = diff / reference.float().abs().clamp_min(1e-3)
    assert cosine.min().item() >= 0.9999, cosine.min().item()
    assert rel.max().item() <= 0.02, rel.max().item()
    print(
        f"full W_vc parity: min_cosine={cosine.min().item():.6f} "
        f"max_rel_diff={rel.max().item():.4f} max_abs_diff={diff.max().item():.4f}"
    )


def test_w1_reuses_local_full_head_weights(monkeypatch):
    class LocalGroup:
        world_size = 1

        def all_gather_into_tensor(self, *_args):
            raise AssertionError("W1 must not all-gather full-head weights")

    import sglang.srt.models.deepseek_common.deepseek_weight_loader as loader_mod

    monkeypatch.setattr(loader_mod, "get_attention_tp_group", LocalGroup)
    w_kc = torch.randn(2, 3, 4, device="cuda").transpose(1, 2)
    w_vc = torch.randn(2, 3, 4, device="cuda").transpose(1, 2)
    self_attn = SimpleNamespace(
        use_deep_gemm_bmm=False,
        w_kc=w_kc,
        w_vc=w_vc,
        w_scale=1.0,
        w_scale_k=None,
        w_scale_v=None,
        w_kc_full=None,
        w_vc_full=None,
        w_scale_full=None,
        w_scale_k_full=None,
        w_scale_v_full=None,
        w_scale_vc_scalar_full=None,
    )

    DeepseekV2WeightLoaderMixin._replicate_dsa_cache_weight(
        self_attn,
        weight_attr="w_kc",
        full_weight_attr="w_kc_full",
        scale_attr="w_scale_k",
        full_scale_attr="w_scale_k_full",
        full_scalar_scale_attr="w_scale_full",
        require_tensor_scale=False,
    )
    DeepseekV2WeightLoaderMixin._replicate_dsa_cache_weight(
        self_attn,
        weight_attr="w_vc",
        full_weight_attr="w_vc_full",
        scale_attr="w_scale_v",
        full_scale_attr="w_scale_v_full",
        full_scalar_scale_attr="w_scale_vc_scalar_full",
        require_tensor_scale=True,
    )

    assert self_attn.w_kc_full is w_kc
    assert self_attn.w_vc_full is w_vc


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
