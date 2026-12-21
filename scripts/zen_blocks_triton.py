"""Experimental kernels only for ZEN's packed 256-wide BF16 context path.

Match the FP32 arithmetic order in PyTorch v2.10.0 ATen CUDA
layer_norm_kernel.cu and ActivationGeluKernel.cu, including the casts on
each side of the norm. The consumer is always an autocast BF16 projection.
"""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from torch.autograd.function import once_differentiable


@triton.jit
def _four(v, B: tl.constexpr):
    even, odd = tl.split(tl.reshape(v, (B, 2, 32, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    return a, b, c, d


@triton.jit
def _halves(x, B: tl.constexpr, H: tl.constexpr):
    # Pair lanes at distances 16, 8, 4, 2 and 1 within each warp.
    return tl.split(tl.permute(tl.reshape(x, (B, 2, 2, H)), (0, 1, 3, 2)))


@triton.jit
def _stats(x, B: tl.constexpr):
    a, b, c, d = _four(x, B)
    m = tl.fma(b - a, 0.5, a)
    s = (b - a) * (b - m)
    m3 = tl.fma(c - m, 1.0 / 3.0, m)
    s = tl.fma(c - m, c - m3, s)
    m4 = tl.fma(d - m3, 0.25, m3)
    s = tl.fma(d - m3, d - m4, s)
    mu = m4
    for i in tl.static_range(5):
        left, right = _halves(mu, B, 16 >> i)
        u, v = _halves(s, B, 16 >> i)
        delta = left - right
        mu = (left + right) * 0.5
        s = (u + v) + (delta * delta) * (2 << i)
    lo, hi = tl.split(tl.reshape(mu, (B, 2)))
    sl, sh = tl.split(tl.reshape(s, (B, 2)))
    diff = lo - hi
    return (lo + hi) * 0.5, ((sl + sh) + (diff * diff) * 64.) / 256.


@triton.jit(do_not_specialize=["n"])
def _norm_forward(X, W, Bias, Y, Mean, Inv, n, eps, B: tl.constexpr):
    rows = tl.program_id(0) * B + tl.arange(0, B)
    cols = tl.arange(0, 256)
    p = rows[:, None] * 256 + cols[None, :]
    x = tl.load(X + p, rows[:, None] < n, 0.).to(tl.float32)
    w = tl.load(W + cols)
    bias = tl.load(Bias + cols)
    m, var = _stats(x, B)
    inv = tl.rsqrt(var + eps)
    tl.store(Mean + rows, m, rows < n)
    tl.store(Inv + rows, inv, rows < n)
    y = tl.fma((x - m[:, None]) * inv[:, None], w[None, :] + tl.full((B, 256), 0., tl.float32),
               bias[None, :] + tl.full((B, 256), 0., tl.float32))
    tl.store(Y + p, y, rows[:, None] < n)


@triton.jit
def _warp_sum(v, B: tl.constexpr):
    for i in tl.static_range(5):
        a, b = _halves(v, B, 16 >> i)
        v = a + b
    return tl.sum(tl.reshape(v, (B, 2)), 1)


@triton.jit(do_not_specialize=["n"])
def _norm_dx(X, W, G, Mean, Inv, DX, n, B: tl.constexpr, VAR: tl.constexpr):
    rows = tl.program_id(0) * B + tl.arange(0, B)
    cols = tl.arange(0, 256)
    p = rows[:, None] * 256 + cols[None, :]
    mask = rows[:, None] < n
    m = tl.load(Mean + rows, rows < n, 0.)
    inv = tl.load(Inv + rows, rows < n, 0.)
    xc = tl.load(X + p, mask, 0.).to(tl.float32) - m[:, None]
    w = tl.load(W + cols)[None, :]
    dy = tl.load(G + p, mask, 0.).to(tl.float32)
    g = dy * w
    a, b, c, d = _four(dy, B)
    wa, wb, wc, wd = _four(tl.broadcast_to(w, (B, 256)), B)
    if VAR & 4:
        aa, bb, cc, dd = _four(g, B)
        s1 = _warp_sum(aa + bb + cc + dd, B)
    else:
        s1 = _warp_sum(tl.fma(d, wd, tl.fma(c, wc, tl.fma(b, wb, a * wa))), B)
    h, i, j, k = _four(g * xc, B)
    r = tl.broadcast_to(inv[:, None, None], (B, 2, 32))
    if VAR & 8:
        s2 = _warp_sum(h * r + i * r + j * r + k * r, B)
    else:
        s2 = _warp_sum(tl.fma(k, r, tl.fma(j, r, tl.fma(i, r, h * r))), B)
    xn = xc * inv[:, None]
    if (VAR & 3) == 0:
        tmp = tl.fma(-xn, tl.broadcast_to(s2[:, None], (B, 256)), g * 256.)
    elif (VAR & 3) == 1:
        tmp = tl.fma(tl.broadcast_to(w, (B, 256)) * 256., dy, -xn * s2[:, None])
    else:
        tmp = 256. * g - xn * s2[:, None]
    dx = (tmp - s1[:, None]) * (inv[:, None] / 256.)
    tl.store(DX + p, dx, mask)


@triton.jit(do_not_specialize=["n"])
def _norm_dwdb(X, G, Mean, Inv, DW, DB, n, C: tl.constexpr):
    # Keep 32-row blocks and the second pass in the same order as
    # PyTorch's large-M, small-N partial gamma/beta reduction.
    start = tl.program_id(0) * 32
    cols = tl.program_id(1) * C + tl.arange(0, C)
    dw = tl.full((C,), 0., tl.float32)
    db = tl.full((C,), 0., tl.float32)
    for base in range(start, n, 4096 * 32):
        for j in tl.static_range(32):
            row = base + j
            p = row * 256 + cols
            x = tl.load(X + p, row < n, 0.).to(tl.float32)
            g = tl.load(G + p, row < n, 0.).to(tl.float32)
            m = tl.load(Mean + row, row < n, 0.)
            r = tl.load(Inv + row, row < n, 0.)
            dw = tl.fma(g * (x - m), tl.full((C,), 1., tl.float32) * r, dw)
            db += g
    out = tl.program_id(0) * 256 + cols
    tl.store(DW + out, dw)
    tl.store(DB + out, db)


def norm_forward(x, w, bias, eps):
    n = len(x)
    y = torch.empty_like(x)
    m, r = torch.empty((2, n), device=x.device, dtype=torch.float32)
    _norm_forward[(triton.cdiv(n, 4),)](x, w, bias, y, m, r, n, eps, 4,
                                        num_warps=4, enable_fp_fusion=False)
    return y, m, r


def norm_backward(x, w, g, m, r):
    n = len(x)
    g = g.contiguous()
    dx = torch.empty_like(x)
    _norm_dx[(triton.cdiv(n, 4),)](x, w, g, m, r, dx, n, 4, 5,
                                   num_warps=4, enable_fp_fusion=False)
    parts = min(triton.cdiv(n, 32), 4096)
    dw, db = torch.empty((2, parts, 256), device=x.device, dtype=torch.float32)
    _norm_dwdb[(parts, 2)](x, g, m, r, dw, db, n, 128, num_warps=2, enable_fp_fusion=False)
    return dx, dw.sum(0), db.sum(0)


@triton.jit(do_not_specialize=["n"])
def _gelu_dropout_dx(X, Mask, G, DX, Deriv, n, scale, B: tl.constexpr):
    p = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + p, p < n, 0.)
    g = tl.load(G + p, p < n, 0.).to(tl.float32)
    keep = tl.load(Mask + p, p < n, 0)
    idx = x.to(tl.uint16, bitcast=True).to(tl.int32)
    deriv = tl.load(Deriv + idx)
    grad = (g * deriv).to(tl.bfloat16).to(tl.float32)
    tl.store(DX + p, tl.where(keep, grad * scale, 0.), p < n)


def derivative_table():
    # Only 65536 BF16 bit patterns. Evaluate PyTorch's FP32 derivative once
    # to avoid differences between CUDA and Triton math library rounding.
    x = torch.arange(65536, dtype=torch.int32, device="cuda").short().view(torch.bfloat16).float()
    return torch.ops.aten.gelu_backward(torch.ones_like(x), x)


def activation_backward(x, mask, grad, prob, table):
    dx = torch.empty_like(x)
    _gelu_dropout_dx[(triton.cdiv(x.numel(), 1024),)](
        x, mask, grad.contiguous(), dx, table, x.numel(), 1. / (1. - prob), 1024, num_warps=4)
    return dx
