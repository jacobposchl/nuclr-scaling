"""Experimental rotary operation for the packed BF16 VB decoder only.

The supplied cos/sin table is fixed. Keep the eager BF16 casts on both
products, including the transpose used for the input gradient. A token can
come from a strided slice of a packed QKV projection.
"""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from torch_brain.nn import RotaryTimeEmbedding

from src.nn import rotary_attention


@triton.jit(do_not_specialize=["n"])
def _rotate(X, Table, Out, n, stride, out_stride, INVERSE: tl.constexpr, TRANSPOSE: tl.constexpr,
            BLOCK: tl.constexpr):
    token = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, 256)
    mask = token[:, None] < n
    pos = token[:, None] * 128 + (col[None, :] % 64)
    x = tl.load(X + token[:, None] * stride + col[None, :], mask, other=0.)
    cos = tl.load(Table + pos, mask, other=0.).to(tl.bfloat16)
    sin = tl.load(Table + pos + 64, mask, other=0.).to(tl.bfloat16)
    if INVERSE:
        sin = -sin
    # In the transpose, swap the sine coefficients as well as the two lanes.
    if TRANSPOSE:
        se, so = tl.split(tl.reshape(sin, (BLOCK, 128, 2)))
        sin = tl.reshape(tl.join(-so, -se), (BLOCK, 256))
    even, odd = tl.split(tl.reshape(x, (BLOCK, 128, 2)))
    half = tl.reshape(tl.join(-odd, even), (BLOCK, 256))
    a = (x.to(tl.float32) * cos.to(tl.float32)).to(tl.bfloat16)
    b = (half.to(tl.float32) * sin.to(tl.float32)).to(tl.bfloat16)
    y = (a.to(tl.float32) + b.to(tl.float32)).to(tl.bfloat16)
    tl.store(Out + token[:, None] * out_stride + col[None, :], y, mask)


def apply_rotation(x, table, inverse, transpose, out=None):
    n = x.shape[0]
    if (not x.is_cuda or table.device != x.device or x.dtype != torch.bfloat16
            or x.shape != (n, 4, 64) or table.dtype not in (torch.float32, torch.float64)
            or table.shape != (n, 128) or not table.is_contiguous() or table.requires_grad):
        raise ValueError(f"Unexpected rotary inputs: {x.shape} {x.dtype} / "
                         f"{table.shape} {table.dtype} {table.stride()} {table.requires_grad}")
    # Reward timestamps collate as doubles. Cast the short query table with
    # the same PyTorch conversion as the reference before doing BF16 math.
    if table.dtype == torch.float64:
        table = table.to(torch.bfloat16)
    if x.stride()[1:] != (64, 1):
        x = x.contiguous()
    if out is None:
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
    elif (out.shape != x.shape or out.dtype != x.dtype or out.device != x.device
          or out.stride()[1:] != (64, 1) or out.stride(0) < 256):
        raise ValueError("Invalid packed gradient buffer")
    if n:
        block = 4
        _rotate[(triton.cdiv(n, block),)](
            x, table, out, n, x.stride(0), out.stride(0), inverse, transpose, block,
            num_warps=4, enable_fp_fusion=False)
    return out


@dataclass(frozen=True)
class _Inverse:
    table: torch.Tensor


class _Rotary:
    # Defer the sign change to the kernel, avoiding the full inverse table.
    invert = staticmethod(_Inverse)


class _Fused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, table, inverse, audit):
        ctx.save_for_backward(table)
        ctx.inverse = inverse
        ctx.audit = audit
        y = apply_rotation(x, table, inverse, False)
        if audit is not None:
            ref = RotaryTimeEmbedding.invert(table) if inverse else table
            audit("inverse" if inverse else "forward", y, RotaryTimeEmbedding.rotate(x, ref, 1))
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        table, = ctx.saved_tensors
        dx = apply_rotation(grad, table, ctx.inverse, True)
        if ctx.audit is not None:
            # Compare against autograd using this exact incoming gradient.
            # Rotation is linear in x so its Jacobian is independent of x.
            ref = RotaryTimeEmbedding.invert(table) if ctx.inverse else table
            with torch.enable_grad():
                probe = torch.zeros_like(grad, requires_grad=True)
                expected, = torch.autograd.grad(RotaryTimeEmbedding.rotate(probe, ref, 1), probe, grad)
            ctx.audit("inverse_grad" if ctx.inverse else "grad", dx, expected)
        return dx, None, None, None


def rotate(x, rotary, unsqueeze_dim, audit=None):
    if unsqueeze_dim != 1:
        raise ValueError("Only the packed attention path is supported")
    inverse = isinstance(rotary, _Inverse)
    return _Fused.apply(x, rotary.table if inverse else rotary, inverse, audit)


@contextmanager
def fused_rotations(trainer, audit=None):
    """Scope the replacement to this process, including the EMA decoder."""
    def fused(x, rotary, unsqueeze_dim):
        return rotate(x, rotary, unsqueeze_dim, audit)

    with ExitStack() as stack:
        for model in (trainer.decoder, trainer.ema_decoder):
            layers = [m for m in model.modules() if isinstance(
                m, (rotary_attention.RotarySelfAttention, rotary_attention.RotaryCrossAttention))]
            if len(layers) != 16 or not all(m.rotate_value and m.rotate is RotaryTimeEmbedding.rotate
                                             for m in layers):
                raise ValueError("Unexpected ZEN rotary attention configuration")
            for m in layers:
                stack.enter_context(patch.object(m, "rotate", fused))
        stack.enter_context(patch.object(rotary_attention, "RotaryTimeEmbedding", _Rotary))
        yield
