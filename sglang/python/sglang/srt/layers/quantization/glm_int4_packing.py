"""Lossless compressed-tensors INT4 -> AWQ packing used by the GLM adapter.

Both formats represent (unsigned_nibble - unsigned_zero) * original_scale.
Only packing order/axes change; there is no floating-point requantization.
"""

import torch


def unpack_nibbles(packed, dim):
    if packed.dtype != torch.int32 or packed.ndim != 2:
        raise ValueError("Expected a two-dimensional packed int32 tensor")
    shifts = torch.arange(8, device=packed.device, dtype=torch.int32) * 4
    if dim == 1:
        return ((packed.unsqueeze(-1) >> shifts) & 15).reshape(packed.shape[0], -1)
    if dim == 0:
        return ((packed.unsqueeze(1) >> shifts.view(1, 8, 1)) & 15).reshape(-1, packed.shape[1])
    raise ValueError("Packed dimension must be 0 or 1")


def pack_awq_columns(unsigned):
    if unsigned.ndim != 2 or unsigned.shape[1] % 8:
        raise ValueError("AWQ requires an output dimension divisible by eight")
    # AWQ stores logical columns 0,2,4,6,1,3,5,7 in increasing nibble order.
    order = [0, 2, 4, 6, 1, 3, 5, 7]
    groups = unsigned.to(torch.int32).reshape(unsigned.shape[0], -1, 8)[..., order]
    shifts = torch.arange(8, device=unsigned.device, dtype=torch.int32) * 4
    return (groups << shifts).sum(-1).to(torch.int32).contiguous()


def convert_glm_weight(name, value):
    name = name.replace(".fused_qkv_a_proj.", ".fused_qkv_a_proj_with_mqa.")
    if name.endswith(".weight_shape"):
        return None
    if name.endswith(".weight_packed"):
        return name.removesuffix("weight_packed") + "qweight", pack_awq_columns(unpack_nibbles(value, 1).T)
    if name.endswith(".weight_zero_point"):
        if value.dtype == torch.int32:
            unsigned = unpack_nibbles(value, 0)
        elif value.dtype == torch.int8:
            unsigned = value.to(torch.int32) + 8
        else:
            raise ValueError(f"Unsupported compressed zero-point dtype: {value.dtype}")
        return name.removesuffix("weight_zero_point") + "qzeros", pack_awq_columns(unsigned.T)
    if name.endswith(".weight_scale"):
        return name.removesuffix("weight_scale") + "scales", value.T.contiguous()
    return name, value


def convert_glm_expert_weight(name, value):
    """Direct CT -> existing MoE byte layout, without an AWQ intermediate."""
    if name.endswith('.weight_packed'):
        if value.dtype != torch.int32 or value.ndim != 2:
            raise ValueError('Expected packed int32 expert matrix')
        result = value.contiguous().view(torch.uint8)
        name = name.removesuffix('weight_packed') + 'qweight'
    elif name.endswith('.weight_zero_point'):
        if value.dtype == torch.int32:
            # CT packs eight output rows in an int32; MoE packs two in a byte.
            n, groups = value.shape
            result = value.contiguous().view(torch.uint8).reshape(n, groups, 4).permute(0, 2, 1).reshape(n * 4, groups).contiguous()
        elif value.dtype == torch.int8:
            unsigned = value.to(torch.int16) + 8
            result = (unsigned[::2] | (unsigned[1::2] << 4)).to(torch.uint8)
        else:
            raise ValueError('Unsupported expert zero point dtype')
        name = name.removesuffix('weight_zero_point') + 'qzeros'
    elif name.endswith('.weight_scale'):
        result = value
        name = name.removesuffix('weight_scale') + 'scales'
    else:
        return convert_glm_weight(name, value)
    result._echo_native_moe = True
    return name, result


def native_expert_shard(value, target_shape, shard_id, tp_rank, tp_size):
    """Slice packed CPU bytes before H2D, using the actual target parameter shape."""
    if shard_id in ('w1', 'w3'):
        rows, cols = target_shape
        assert rows % 2 == 0
        rows //= 2
        assert tuple(value.shape) == (rows * tp_size, cols), (value.shape, target_shape)
        return value.narrow(0, tp_rank * rows, rows)
    if shard_id == 'w2':
        rows, cols = target_shape
        assert tuple(value.shape) == (rows, cols * tp_size), (value.shape, target_shape)
        return value.narrow(1, tp_rank * cols, cols)
    raise ValueError(f'Unsupported MoE shard: {shard_id}')


def tag_glm_expert_weight_marlin(name, value):
    """Rename compressed-tensors expert tensors for AWQMarlin and defer TP-sharded GPU packing."""
    if name.endswith(".weight_shape"):
        return None
    if name.endswith(".weight_packed"):
        kind = "qweight"
        out_name = name.removesuffix("weight_packed") + "qweight"
    elif name.endswith(".weight_zero_point"):
        kind = "qzeros"
        out_name = name.removesuffix("weight_zero_point") + "qzeros"
    elif name.endswith(".weight_scale"):
        kind = "scales"
        out_name = name.removesuffix("weight_scale") + "scales"
    else:
        return convert_glm_weight(name, value)
    value._echo_ct_marlin = kind
    return out_name, value


def load_ct_marlin_expert_shard(param_slice, loaded_weight, shard_id, tp_rank, tp_size):
    """Slice 1/tp_size on CPU, convert compressed-tensors -> AWQ layout on GPU, copy into param_slice."""
    kind = loaded_weight._echo_ct_marlin
    device = param_slice.device
    if shard_id in ("w1", "w3"):
        # param_slice has shape (K_or_groups, 2 * N_part_or_packed)
        half_n = param_slice.shape[1] // 2
        dst = param_slice[:, :half_n] if shard_id == "w1" else param_slice[:, half_n:]
        # Checkpoint dim 0 is full output N (unpacked for packed/scales/int8-zp, or packed//8 for int32-zp)
        assert loaded_weight.shape[0] % tp_size == 0, (loaded_weight.shape, tp_size, kind)
        shard_rows = loaded_weight.shape[0] // tp_size
        cpu_shard = loaded_weight.narrow(0, tp_rank * shard_rows, shard_rows)
    elif shard_id == "w2":
        # param_slice has shape (inter_part_or_groups, hidden_or_packed)
        dst = param_slice
        # Checkpoint dim 1 is full input inter_size (packed//8 for qweight, or //gs for qzeros/scales)
        assert loaded_weight.shape[1] % tp_size == 0, (loaded_weight.shape, tp_size, kind)
        shard_cols = loaded_weight.shape[1] // tp_size
        cpu_shard = loaded_weight.narrow(1, tp_rank * shard_cols, shard_cols)
    else:
        raise ValueError(f"Unsupported MoE shard: {shard_id}")

    with torch.cuda.device(device):
        shard = cpu_shard.to(device, non_blocking=True)
        if kind == "qweight":
            converted = pack_awq_columns(unpack_nibbles(shard, 1).T)
        elif kind == "qzeros":
            if shard.dtype == torch.int32:
                unsigned = unpack_nibbles(shard, 0)
            elif shard.dtype == torch.int8:
                unsigned = shard.to(torch.int32) + 8
            else:
                raise ValueError(f"Unsupported compressed zero-point dtype: {shard.dtype}")
            converted = pack_awq_columns(unsigned.T)
        elif kind == "scales":
            converted = shard.T.contiguous()
        else:
            raise ValueError(f"Unknown marlin expert kind: {kind}")

        assert tuple(converted.shape) == tuple(dst.shape), (converted.shape, dst.shape, shard_id, kind)
        dst.copy_(converted)
