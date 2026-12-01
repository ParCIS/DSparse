"""Bit-exact equivalence tests for GPU-vectorized Marlin repack helpers (B8)."""

import numpy as np
import pytest
import torch

from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16_moe import (
    _moe_ct_to_marlin_zero_points,
)
from sglang.srt.layers.quantization.marlin_utils import (
    get_scale_perms,
    marlin_moe_permute_scales,
    marlin_permute_scales,
    marlin_zero_points,
)
from sglang.srt.layers.quantization.utils import (
    get_pack_factor,
    pack_cols,
    unpack_cols,
)


def _ref_pack_cols(q_w: torch.Tensor, num_bits: int, size_k: int, size_n: int):
    pack_factor = get_pack_factor(num_bits)
    orig_device = q_w.device
    q_w_np = q_w.cpu().numpy().astype(np.uint32)
    q_res = np.zeros((size_k, size_n // pack_factor), dtype=np.uint32)
    for i in range(pack_factor):
        q_res |= q_w_np[:, i::pack_factor] << (num_bits * i)
    return torch.from_numpy(q_res.astype(np.int32)).to(orig_device).contiguous()


def _ref_unpack_cols(packed_q_w: torch.Tensor, num_bits: int, size_k: int, size_n: int):
    pack_factor = get_pack_factor(num_bits)
    orig_device = packed_q_w.device
    packed_np = packed_q_w.cpu().numpy().astype(np.uint32)
    q_res = np.zeros((size_k, size_n), dtype=np.uint32)
    mask = (1 << num_bits) - 1
    for i in range(pack_factor):
        vals = packed_np & mask
        packed_np >>= num_bits
        q_res[:, i::pack_factor] = vals
    return torch.from_numpy(q_res.astype(np.int32)).to(orig_device).contiguous()


def _ref_marlin_zero_points(zp: torch.Tensor, size_k: int, size_n: int, num_bits: int):
    scale_perm, _ = get_scale_perms()
    zp = zp.reshape((-1, len(scale_perm)))[:, scale_perm]
    interleave = (
        np.array([0, 2, 4, 6, 1, 3, 5, 7])
        if num_bits == 4
        else np.array([0, 2, 1, 3])
    )
    zp = zp.reshape((-1, len(interleave)))[:, interleave].ravel()
    zp = zp.reshape((-1, size_n)).contiguous()
    return _ref_pack_cols(zp, num_bits, size_k, size_n)


def _ref_moe_ct_to_marlin_zero_points(q_zp_packed, size_k, size_n, num_bits):
    output = torch.empty_like(q_zp_packed)
    for e in range(q_zp_packed.shape[0]):
        unpacked = _ref_unpack_cols(q_zp_packed[e], num_bits, size_k, size_n)
        output[e] = _ref_marlin_zero_points(unpacked, size_k, size_n, num_bits)
    return output


def _ref_marlin_moe_permute_scales(s, size_k, size_n, group_size):
    output = torch.empty_like(s)
    for e in range(s.shape[0]):
        output[e] = marlin_permute_scales(s[e], size_k, size_n, group_size)
    return output


def _devices():
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    return devs


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("num_bits", [2, 4, 8, 16])
def test_pack_unpack_cols_bit_exact(device, num_bits):
    torch.manual_seed(42 + num_bits)
    pf = get_pack_factor(num_bits)
    size_k, size_n = 16, 64
    # Full int32 range including negative values (bit 31 set)
    packed = torch.randint(
        -(1 << 31), (1 << 31) - 1, (size_k, size_n // pf), dtype=torch.int32, device=device
    )
    packed[0, 0] = -1
    packed[0, 1] = -(1 << 31)

    unpacked_actual = unpack_cols(packed, num_bits, size_k, size_n)
    unpacked_ref = _ref_unpack_cols(packed, num_bits, size_k, size_n)
    assert torch.equal(unpacked_actual, unpacked_ref)

    repacked_actual = pack_cols(unpacked_actual, num_bits, size_k, size_n)
    repacked_ref = _ref_pack_cols(unpacked_ref, num_bits, size_k, size_n)
    assert torch.equal(repacked_actual, repacked_ref)
    assert torch.equal(repacked_actual, packed)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("num_bits", [4, 8])
@pytest.mark.parametrize("shape", [(8, 48, 512), (4, 16, 1024), (1, 8, 128)])
def test_moe_ct_to_marlin_zero_points_bit_exact(device, num_bits, shape):
    torch.manual_seed(1234 + num_bits)
    num_experts, size_k, size_n = shape
    pf = get_pack_factor(num_bits)
    q_zp = torch.randint(
        -(1 << 31),
        (1 << 31) - 1,
        (num_experts, size_k, size_n // pf),
        dtype=torch.int32,
        device=device,
    )
    q_zp[0, 0, 0] = -1
    q_zp[0, 0, 1] = -(1 << 31)

    actual = _moe_ct_to_marlin_zero_points(q_zp, size_k, size_n, num_bits)
    expected = _ref_moe_ct_to_marlin_zero_points(q_zp, size_k, size_n, num_bits)
    assert actual.device == q_zp.device
    assert actual.dtype == torch.int32
    assert actual.is_contiguous()
    assert torch.equal(actual, expected)

    # Also verify single-expert marlin_zero_points
    unpacked_0 = unpack_cols(q_zp[0], num_bits, size_k, size_n)
    assert torch.equal(
        marlin_zero_points(unpacked_0, size_k, size_n, num_bits),
        expected[0],
    )


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("group_size", [128, -1])
def test_marlin_moe_permute_scales_bit_exact(device, group_size):
    torch.manual_seed(5678)
    num_experts = 16
    size_k = 2048
    size_n = 512
    num_groups = 1 if group_size == -1 else size_k // group_size
    s = torch.randn((num_experts, num_groups, size_n), dtype=torch.bfloat16, device=device)

    actual = marlin_moe_permute_scales(s, size_k, size_n, group_size)
    expected = _ref_marlin_moe_permute_scales(s, size_k, size_n, group_size)
    assert actual.device == s.device
    assert actual.dtype == s.dtype
    assert actual.is_contiguous()
    assert torch.equal(actual, expected)
