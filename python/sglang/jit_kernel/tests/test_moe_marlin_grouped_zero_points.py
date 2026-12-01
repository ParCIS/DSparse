"""Numerical coverage for K tiles containing multiple zero-point groups."""

import pytest
import torch
from sgl_kernel.scalar_type import scalar_types

from sglang.jit_kernel.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.test.test_marlin_utils import awq_marlin_quantize


@pytest.mark.parametrize("batch", [1, 6])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_grouped_integer_zero_points(batch, group_size):
    torch.manual_seed(20260909)
    k, n, experts, topk = 512, 256, 3, 2
    refs, packed, scales, zeros = [], [], [], []
    for expert in range(experts):
        # Group-dependent offsets force distinct asymmetric zero points.
        weight = torch.randn((k, n), dtype=torch.bfloat16, device="cuda") / 20
        offsets = torch.linspace(-0.1, 0.1, k // group_size, device="cuda")
        weight += offsets.repeat_interleave(group_size)[:, None]
        ref, q, s, z = awq_marlin_quantize(weight, scalar_types.uint4, group_size)
        refs.append(ref)
        packed.append(q)
        scales.append(s)
        zeros.append(z)
    a = torch.randn((batch, k), dtype=torch.bfloat16, device="cuda") / 10
    ids = (
        torch.arange(batch * topk, device="cuda").reshape(batch, topk) % experts
    ).int()
    routing_weights = torch.ones((batch, topk), dtype=torch.float32, device="cuda")
    sorted_ids, expert_ids, padded = moe_align_block_size(ids, 8, experts)
    actual = moe_wna16_marlin_gemm(
        a,
        None,
        torch.stack(packed),
        None,
        torch.stack(scales),
        None,
        torch.stack(zeros),
        None,
        None,
        marlin_make_workspace(a.device, 4),
        sorted_ids,
        expert_ids,
        padded,
        routing_weights,
        moe_block_size=8,
        top_k=topk,
        mul_topk_weights=False,
        is_ep=False,
        b_q_type=scalar_types.uint4,
        size_m=batch,
        size_n=n,
        size_k=k,
        use_fp32_reduce=True,
    ).reshape(batch, topk, n)
    expected = torch.stack(
        [
            torch.stack(
                [
                    a[row].float() @ refs[int(ids[row, choice])].float()
                    for choice in range(topk)
                ]
            )
            for row in range(batch)
        ]
    )
    torch.testing.assert_close(actual.float(), expected, atol=0.003, rtol=0.02)
