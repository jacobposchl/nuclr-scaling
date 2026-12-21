"""Fold the expansion bias reduction into the VB GEGLU backward memory pass."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from scripts.vb_geglu import _gate


@triton.jit
def _gate_and_sum(PACKED, SEED, DY, DX, PARTIAL, ROWS,
                  M: tl.constexpr, N: tl.constexpr):
    tile = tl.program_id(0)
    block = tile // (1024 // N)
    row = block * M + tl.arange(0, M)
    col = (tile % (1024 // N)) * N + tl.arange(0, N)
    src = row[:, None] * 2048 + col[None, :]
    dst = row[:, None] * 1024 + col[None, :]
    valid = row[:, None] < ROWS
    a = tl.load(PACKED + src, valid, other=0).to(tl.float32)
    g = tl.load(PACKED + src + 1024, valid, other=0).to(tl.float32)
    dy = tl.load(DY + dst, valid, other=0).to(tl.float32)
    keep = tl.rand(tl.load(SEED), dst.to(tl.uint32)) > 0.3
    cdf = 0.5 * (1.0 + libdevice.erf(g * 0.7071067811865476))
    d = tl.where(keep, dy * (1.0 / 0.7), 0.0)
    grad = cdf + g * (0.3989422804014327 * libdevice.exp(-0.5 * g * g))
    da = (d * (g * cdf)).to(tl.bfloat16)
    dg = ((d * a) * grad).to(tl.bfloat16)
    tl.store(DX + src, da, valid)
    tl.store(DX + src + 1024, dg, valid)
    # Accumulate the exact BF16 values sent to the two other linear gradients.
    # Out-of-range rows have dy=0, so neither sum includes padding.
    start = block * 2048 + col
    tl.store(PARTIAL + start, tl.sum(da.to(tl.float32), 0))
    tl.store(PARTIAL + start + 1024, tl.sum(dg.to(tl.float32), 0))


def gate_grad(packed, seed, grad, m, n, warps):
    rows = grad.numel() // 1024
    tiles = (rows + m - 1) // m
    dx = torch.empty_like(packed)
    partial = packed.new_empty((tiles, 2048), dtype=torch.float32)
    _gate_and_sum[(tiles * (1024 // n),)](
        packed, seed, grad.contiguous(), dx, partial, rows, m, n, num_warps=warps
    )
    return dx, partial.sum(0).bfloat16()


class GateWithBias(torch.autograd.Function):
    @staticmethod
    def forward(ctx, packed, bias, seed, m, n, warps):
        if (packed.dtype != torch.bfloat16 or packed.shape[-1] != 2048 or
                not packed.is_contiguous() or packed.numel() >= 2**31 - 131072 or
                bias.shape != (2048,) or bias.dtype != packed.dtype):
            raise ValueError("Expected contiguous VB expansion and matching BF16 bias")
        out = packed.new_empty((*packed.shape[:-1], 1024))
        _gate[(out.numel() // 1024,)](packed, seed, seed, out, out, packed, False, False)
        ctx.save_for_backward(packed, seed)
        ctx.config = (m, n, warps)
        return out

    @staticmethod
    def backward(ctx, grad):
        dx, db = gate_grad(*ctx.saved_tensors, grad, *ctx.config)
        return dx, db, None, None, None, None


def reduced_body(layer, x, seed, config):
    # Keep launch parameters compile-time constants while row counts vary.
    if config == "64_32_4":
        m, n, warps = 64, 32, 4
    elif config == "64_64_8":
        m, n, warps = 64, 64, 8
    elif config == "128_32_8":
        m, n, warps = 128, 32, 8
    elif config == "128_64_8":
        m, n, warps = 128, 64, 8
    else:
        raise ValueError("Unsupported compiled tile")
    # Keep the bias in the GEMM epilogue. Only its gradient takes a different path.
    bias = layer.in_proj.bias.bfloat16()
    up = F.linear(layer.norm(x), layer.in_proj.weight, bias.detach())
    return layer.out_proj(GateWithBias.apply(up, bias, seed, m, n, warps))


compiled_reduced = torch.compile(reduced_body, dynamic=True, fullgraph=True)


def reduced_forward(layer, config, x):
    if not layer.training or layer.dp.p != 0.3 or layer.act.approximate != "none":
        raise ValueError("Only VB training with exact GELU and dropout 0.3")
    seed = torch.randint(-(2**63), 2**63 - 1, (1,), device=x.device)
    return compiled_reduced(layer, x, seed, config)
