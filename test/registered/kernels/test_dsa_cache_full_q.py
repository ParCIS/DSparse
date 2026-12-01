import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla import (
    DeepseekMLAForwardMixin,
)


from sglang.test.ci.ci_register import register_cuda_ci

# DSA Cache kernels require SM90 (H100-class) runners.
register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-large")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="DSA Cache requires SM90",
)


def _head_order_fixture(
    dtype: torch.dtype, q_heads: int
) -> tuple[torch.Tensor, torch.Tensor]:
    q = torch.zeros((1, q_heads, 512), dtype=torch.bfloat16, device="cuda")
    backing = torch.zeros((q_heads, 512, 512), dtype=dtype, device="cuda")
    weight = backing.transpose(1, 2)
    for head in range(q_heads):
        q[0, head, head] = 1
        weight[head, head, 0] = head + 1
    return q, weight


def _project(q: torch.Tensor, weight: torch.Tensor, q_heads: int) -> torch.Tensor:
    attention = SimpleNamespace(
        w_kc_full=weight,
        w_scale_full=torch.ones((2, 4), dtype=torch.float32, device="cuda"),
        w_scale_k_full=None,
        use_deep_gemm_bmm=False,
        num_heads=q_heads,
        num_local_heads=64,
        kv_lora_rank=512,
    )
    return DeepseekMLAForwardMixin._project_dsa_cache_full_q_nope(attention, q, None)


@pytest.mark.parametrize("q_heads", [64, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_full_q_absorb_preserves_checkpoint_head_order(
    dtype: torch.dtype, q_heads: int
) -> None:
    q, weight = _head_order_fixture(dtype, q_heads)
    output = _project(q, weight, q_heads)
    expected = torch.stack([weight[head, head, 0] for head in range(q_heads)]).to(
        torch.bfloat16
    )
    assert output.shape == (q_heads, 1, 512)
    torch.testing.assert_close(output[:, 0, 0], expected, rtol=0, atol=0)
    assert torch.count_nonzero(output[:, :, 1:]) == 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
