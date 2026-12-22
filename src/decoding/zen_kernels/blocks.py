"""Kernels for ZEN's packed 256-wide BF16 context path.

Match the FP32 arithmetic order in PyTorch v2.10.0 ATen CUDA
layer_norm_kernel.cu and ActivationGeluKernel.cu, including the casts on
each side of the norm. The consumer is always an autocast BF16 projection.
"""
from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from torch_brain.nn import RotaryTimeEmbedding

from src.decoding.zen_kernels.rotary import _Inverse, apply_rotation
from src.nn import rotary_attention


@triton.jit
def _four(v, B: tl.constexpr):
    even, odd = tl.split(tl.reshape(v, (B, 2, 32, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    return a, b, c, d


@triton.jit
def _merge(left, u, half, right, v, other_half):
    # Welford combination with equal-sized groups, starting at four samples.
    diff = left - right
    return (left + right) * .5, (u + v) + (diff * diff) * half, half + other_half


@triton.jit
def _stats(x, B: tl.constexpr):
    a, b, c, d = _four(x, B)
    m = tl.fma(b - a, 0.5, a)
    s = (b - a) * (b - m)
    m3 = tl.fma(c - m, 1.0 / 3.0, m)
    s = tl.fma(c - m, c - m3, s)
    m4 = tl.fma(d - m3, 0.25, m3)
    s = tl.fma(d - m3, d - m4, s)
    half = tl.full((B, 2, 32), 2., tl.float32)
    mu, var, _ = tl.reduce((m4, s, half), 2, _merge)
    lo, hi = tl.split(mu)
    sl, sh = tl.split(var)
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
    y = tl.fma((x - m[:, None]) * inv[:, None], tl.broadcast_to(w[None, :], (B, 256)),
               tl.broadcast_to(bias[None, :], (B, 256)))
    tl.store(Y + p, y, rows[:, None] < n)


@triton.jit
def _warp_sum(v, B: tl.constexpr):
    return tl.sum(tl.sum(v, 2), 1)


@triton.jit(do_not_specialize=["n"])
def _norm_dx(X, W, G, Mean, Inv, DX, n, B: tl.constexpr):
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
    # The first statistic accumulates rounded products. The second uses FMA.
    a, b, c, d = _four(g, B)
    s1 = _warp_sum(a + b + c + d, B)
    h, i, j, k = _four(g * xc, B)
    r = tl.broadcast_to(inv[:, None, None], (B, 2, 32))
    s2 = _warp_sum(tl.fma(k, r, tl.fma(j, r, tl.fma(i, r, h * r))), B)
    xn = xc * inv[:, None]
    tmp = tl.fma(tl.broadcast_to(w, (B, 256)) * 256., dy, -xn * s2[:, None])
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
    # Two warps per row preserve both 32-lane reductions, even for tail rows.
    _norm_forward[(triton.cdiv(n, 2),)](x, w, bias, y, m, r, n, eps, 2,
                                        num_warps=4, enable_fp_fusion=False)
    return y, m, r


def norm_backward(x, w, g, m, r):
    n = len(x)
    g = g.contiguous()
    dx = torch.empty_like(x)
    _norm_dx[(triton.cdiv(n, 2),)](x, w, g, m, r, dx, n, 2,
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


class _Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, bias, eps, audit):
        if (x.ndim != 2 or x.shape[1] != 256 or x.dtype != torch.bfloat16
                or not x.is_contiguous() or w.dtype != torch.float32 or bias.dtype != w.dtype
                or not w.is_contiguous() or not bias.is_contiguous() or not x.is_cuda):
            raise ValueError("Expected contiguous BF16 context and FP32 affine weights")
        y, m, r = norm_forward(x, w, bias, eps)
        ctx.save_for_backward(x, w, bias, m, r)
        ctx.audit = audit
        if audit is not None:
            ref, mean, inv = torch.native_layer_norm(x.float(), (256,), w, bias, eps)
            audit("norm", y, ref.bfloat16())
            audit("mean", m, mean.flatten())
            audit("rstd", r, inv.flatten())
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        x, w, bias, m, r = ctx.saved_tensors
        if g.dtype != x.dtype or len(x) <= 65536:
            raise ValueError("Expected BF16 gradients and a full ZEN training batch")
        dx, dw, db = norm_backward(x, w, g, m, r)
        if ctx.audit is not None:
            ex, ew, eb = torch.ops.aten.native_layer_norm_backward(
                g.float(), x.float(), (256,), m[:, None], r[:, None], w, bias, (True, True, True))
            ctx.audit("norm_dx", dx, ex.bfloat16())
            ctx.audit("norm_dw", dw, ew)
            ctx.audit("norm_db", db, eb)
        return dx, dw, db, None, None


class _DropGelu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, p, table, audit):
        if not x.is_contiguous() or x.dtype != torch.bfloat16 or not x.is_cuda:
            raise ValueError("Expected BF16 FFN preactivation")
        ctx.fused = isinstance(table, tuple)
        if ctx.fused:
            from src.decoding.zen_kernels.attention import drop_gelu
            if audit is not None:
                state = torch.cuda.get_rng_state()
            y, mask = drop_gelu(x, table[0], 512)
            ctx.save_for_backward(x, mask, table[1])
            if audit is not None:
                after = torch.cuda.get_rng_state()
                torch.cuda.set_rng_state(state)
                ref, keep = torch.ops.aten.native_dropout(x, p, True)
                audit("dropout_mask", mask, keep)
                audit("dropout_rng", after, torch.cuda.get_rng_state())
                audit("dropout_gelu", y, torch.nn.functional.gelu(ref))
        else:
            dropped, mask = torch.ops.aten.native_dropout(x, p, True)
            ctx.save_for_backward(dropped, mask, table)
            y = torch.nn.functional.gelu(dropped)
        ctx.p = p
        ctx.audit = audit
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, mask, table = ctx.saved_tensors
        dx = activation_backward(x, mask, grad, ctx.p, table)
        if ctx.audit is not None:
            if ctx.fused:
                x = (x.float() * mask * (1. / (1. - ctx.p))).bfloat16()
            ref = torch.ops.aten.native_dropout_backward(
                torch.ops.aten.gelu_backward(grad, x), mask, 1. / (1. - ctx.p))
            ctx.audit("gelu_dropout_dx", dx, ref)
        return dx, None, None, None


class _Packed(torch.autograd.Function):
    """Write each rotated gradient straight into the next GEMM input."""
    @staticmethod
    def forward(ctx, packed, table, audit):
        n, width = packed.shape
        if width not in (512, 768) or not packed.is_contiguous():
            raise ValueError("Expected packed KV or QKV")
        ctx.save_for_backward(table)
        ctx.audit = audit
        outputs = []
        for x in packed.view(n, -1, 4, 64).unbind(1):
            y = apply_rotation(x, table, False, False)
            if audit is not None:
                audit("forward", y, RotaryTimeEmbedding.rotate(x, table, 1))
            outputs.append(y)
        return tuple(outputs)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        table, = ctx.saved_tensors
        n = len(table)
        dx = grads[0].new_empty((n, len(grads), 4, 64))
        for g, dest in zip(grads, dx.unbind(1)):
            apply_rotation(g, table, False, True, dest)
            if ctx.audit is not None:
                with torch.enable_grad():
                    x = torch.zeros_like(g, requires_grad=True)
                    ref = RotaryTimeEmbedding.rotate(x, table, 1)
                    expected, = torch.autograd.grad(ref, x, g)
                ctx.audit("grad", dest, expected)
        return dx.view(n, -1), None, None


def _self_forward(layer, audit, x, rotary, seqlen):
    q, k, v = _Packed.apply(layer.to_qkv(layer.norm(x)), rotary, audit)
    y = rotary_attention._attn_varlen(q, k, v, seqlen)
    y = layer.rotate(y, _Inverse(rotary), 1)
    return layer.to_out(y.view(len(x), 256))


def _cross_forward(layer, fast, audit, x_q, x_ctx, rotary_q, rotary_ctx, seqlen_q, seqlen_ctx):
    q = layer.to_q(layer.norm(x_q)).view(len(x_q), 4, 64)
    q = layer.rotate(q, rotary_q, 1)
    kv = layer.to_kv(layer.norm_context(x_ctx))
    if fast and torch.is_grad_enabled():
        from src.decoding.zen_kernels.attention import RewardCross
        cq, mq = rotary_attention._seqlen_to_cuseq(seqlen_q)
        ck, mk = rotary_attention._seqlen_to_cuseq(seqlen_ctx)
        y = RewardCross.apply(q, kv, rotary_ctx, cq, ck, mq, mk, audit)
    else:
        k, v = _Packed.apply(kv, rotary_ctx, audit)
        y = rotary_attention._attn_varlen(q, k, v, seqlen_q, seqlen_ctx)
    y = layer.rotate(y, _Inverse(rotary_q), 1)
    return layer.to_out(y.view(len(x_q), 256))


def _norm(layer, audit, x):
    if not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") != torch.bfloat16:
        raise RuntimeError("ZEN projection requires BF16 autocast")
    return _Norm.apply(x, layer.weight, layer.bias, layer.eps, audit)


def _mlp(net, table, audit, x):
    norm, fc1, dp, act, fc2 = net
    x = fc1(norm(x))
    if dp.training and dp.p == .1 and act.approximate == "none":
        return fc2(_DropGelu.apply(x, dp.p, table, audit))
    return fc2(act(dp(x)))


@contextmanager
def block_kernels(trainer, audit=None, fast=False, fast_cross=None):
    """Opt in only inside fused_rotations. Leave small query operations alone."""
    if fast:
        from src.decoding.zen_kernels.attention import activation_tables
        table = activation_tables()
    else:
        table = derivative_table()
    with ExitStack() as stack:
        def use(layer, forward, *args):
            stack.enter_context(patch.object(layer, "forward", partial(forward, layer, *args, audit)))
        for model in (trainer.decoder, trainer.ema_decoder):
            for attn, mlp in model.self_attns:
                use(attn.norm, _norm)
                use(mlp.net[0], _norm)
                use(mlp.net, _mlp, table)
                use(attn, _self_forward)
            for cross, _, _ in model.query_cattns:
                use(cross.norm_context, _norm)
                use(cross, _cross_forward, fast if fast_cross is None else fast_cross)
        yield
