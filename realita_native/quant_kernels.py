"""Fused GGML block dequantization on CUDA. Imported only when Triton is available."""
import os

import torch
import triton
import triton.language as tl


if os.name == "nt" and hasattr(triton, "knobs"):
    # Some Windows Triton builds read the narrow CRT environment as UTF-8.
    # Keep the user's cache location using Python's wide-character environment.
    for setting, variable in (("home_dir", "TRITON_HOME"), ("dir", "TRITON_CACHE_DIR")):
        location = os.environ.get(variable)
        if location and not location.isascii():
            try:
                getattr(triton.knobs.cache, setting)
            except UnicodeDecodeError:
                setattr(triton.knobs.cache, setting, location)


@triton.jit
def _quantize_rows(x, quantized, scales, rows, width: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    pos = row.to(tl.int64) * width + col
    value = tl.load(x + pos, mask=(row < rows) & (col < width), other=0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(value), 0), 1e-8) / 448.0
    tl.store(scales + row, scale)
    tl.store(quantized + pos, tl.clamp(value / scale, -448.0, 448.0), mask=col < width)


def quantize_rows(x):
    rows = x.reshape(-1, x.shape[-1]).contiguous()
    count, width = rows.shape
    padded = triton.cdiv(count, 16) * 16
    output = torch.empty((padded, width), device=x.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((padded, 1), device=x.device, dtype=torch.float32)
    with torch.cuda.device(x.device):
        _quantize_rows[(padded,)](rows, output, scales, count, width, triton.next_power_of_2(width))
    return output, scales[:count]


@triton.jit
def _decode(packed, output, count, KIND: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < count
    if KIND == 6:
        group = (i // 256).to(tl.int64) * 210
        j = i % 256
        half = j // 128
        lo = tl.load(packed + group + half * 64 + j % 64, mask=valid, other=0)
        hi = tl.load(packed + group + 128 + half * 32 + j % 32, mask=valid, other=0)
        low = (lo >> ((j % 128 // 64) * 4)) & 15
        high = (hi >> ((j % 128 // 32) * 2)) & 3
        code = (low | (high << 4)).to(tl.int32) - 32
        subgroup = tl.load((packed + group + 192 + j // 16).to(tl.pointer_type(tl.int8)), mask=valid, other=0)
        scale = tl.load((packed + group + 208).to(tl.pointer_type(tl.float16)), mask=valid, other=0)
        value = code * (subgroup.to(tl.float32) * scale.to(tl.float32))
    else:
        if KIND == 4:
            group = (i // 32).to(tl.int64) * 18
            byte = tl.load(packed + group + 2 + i % 16, mask=valid, other=0)
            code = ((byte >> ((i % 32 // 16) * 4)) & 15).to(tl.int32) - 8
        else:
            group = (i // 32).to(tl.int64) * 34
            code = tl.load((packed + group + 2 + i % 32).to(tl.pointer_type(tl.int8)), mask=valid, other=0)
        scale = tl.load((packed + group).to(tl.pointer_type(tl.float16)), mask=valid, other=0)
        value = code.to(tl.float32) * scale.to(tl.float32)
    tl.store(output + i, value, mask=valid)


def decode(raw, shape, device, dtype, kind):
    bits = {"Q4_0": 4, "Q6_K": 6, "Q8_0": 8}[kind]
    packed = raw.view(torch.uint8).reshape(-1).to(device)
    result = torch.empty(shape, dtype=dtype, device=device)
    with torch.cuda.device(result.device):
        _decode[(triton.cdiv(result.numel(), 512),)](packed, result, result.numel(), KIND=bits, BLOCK=512)
    return result
