"""Accumulate four signed activation moments in a single pass over the token matrix."""

import torch
import triton
import triton.language as tl


@triton.jit
def _reduce(values, out, rows, width: tl.constexpr, T: tl.constexpr, N: tl.constexpr):
    group = tl.program_id(0)
    tokens = group * T + tl.arange(0, T)
    features = tl.program_id(1) * N + tl.arange(0, N)
    x = tl.load(
        values + tokens[:, None] * width + features[None, :],
        (tokens[:, None] < rows) & (features[None, :] < width),
        other=0,
    ).to(tl.float32)
    dest = out + group * 4 * width + features
    valid = features < width
    tl.store(dest, tl.sum(tl.maximum(x, 0), 0), valid)
    tl.store(dest + width, tl.sum(tl.maximum(-x, 0), 0), valid)
    tl.store(dest + 2 * width, tl.sum(x, 0), valid)
    tl.store(dest + 3 * width, tl.sum(x * x, 0), valid)


def moments(x):
    if not x.is_contiguous():
        x = x.contiguous()
    rows, width = x.shape
    tiles = triton.cdiv(rows, 128)
    partial = torch.empty((tiles, 4, width), device=x.device, dtype=torch.float32)
    _reduce[(tiles, triton.cdiv(width, 32))](x, partial, rows, width, T=128, N=32)
    return partial.sum(0, dtype=torch.float64)
