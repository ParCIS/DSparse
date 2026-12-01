"""Lossless transport of the native 656-byte NSA FP8 KV record."""
import torch
import triton
import triton.language as tl


def transport_view(tensor):
    """The legacy DeepGEMM transport uses BF16 pointers but copies raw uint4s.

    A 656-byte row is viewed as 328 opaque 16-bit words; no floating-point
    conversion is allowed here. Shape drives the existing JIT transfer size.
    """
    if tensor.shape[-1] == 656 and tensor.element_size() == 1:
        return tensor.view(torch.bfloat16)
    return tensor


@triton.jit
def _write(src, host_ids, device_ids, count, device, host, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    active = row < tl.load(count)
    h = tl.load(host_ids + row, mask=active, other=0).to(tl.int64)
    d = tl.load(device_ids + row, mask=active, other=0).to(tl.int64)
    col_mask = active & (col < WIDTH)
    data = tl.load(src + row.to(tl.int64) * WIDTH + col, mask=col_mask, other=0)
    tl.store(device + d * WIDTH + col, data, mask=col_mask & (d > 0))
    tl.store(host + h * WIDTH + col, data, mask=col_mask & (h > 0))


def write_packed_kv(packed, host_ids, device_ids, count, device, host):
    assert packed.shape[-1] == device.shape[-1] == host.shape[-1] == 656
    _write[(packed.shape[0],)](packed.view(torch.uint8), host_ids, device_ids, count,
        device.view(torch.uint8), host.view(torch.uint8), 656, 1024)
