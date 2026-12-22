"""NuCLR BF16 temporal attention. Recompute the dense 20-step attention
probabilities in backward. Padded register rows are never valid keys.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _rot(x, cos, sin):
    a, b = tl.split(tl.reshape(x, (32, 32, 2)))
    a = a.to(tl.float32)
    b = b.to(tl.float32)
    return tl.reshape(tl.join(a * cos - b * sin, b * cos + a * sin), (32, 64)).to(
        tl.bfloat16
    )


@triton.jit
def _prob(q, k):
    i = tl.arange(0, 32)
    score = tl.dot(q, tl.trans(k)) * 0.125
    score = tl.where(i[None, :] < 20, score, -float("inf"))
    e = tl.exp(score - tl.max(score, axis=1)[:, None])
    return tl.where(i[:, None] < 20, e / tl.sum(e, axis=1)[:, None], 0.0)


@triton.jit
def _short(
    QKV,
    ANGLE,
    OUT,
    DY,
    DX,
    BACK: tl.constexpr,
):
    g = tl.program_id(0)
    neuron = g // 4
    h = g % 4
    i = tl.arange(0, 32)
    row = neuron * 20 + i
    valid = i[:, None] < 20
    d = tl.arange(0, 64)
    pos = row[:, None] * 128 + 2 * i[None, :]
    c = tl.load(ANGLE + pos, valid, other=0.0).to(tl.bfloat16).to(tl.float32)
    s = tl.load(ANGLE + pos + 64, valid, other=0.0).to(tl.bfloat16).to(tl.float32)
    offsets = row[:, None] * 768 + h * 64 + d[None, :]
    dest = row[:, None] * 256 + h * 64 + d[None, :]
    q = tl.load(QKV + offsets, valid, other=0.0)
    k = tl.load(QKV + offsets + 256, valid, other=0.0)
    v = tl.load(QKV + offsets + 512, valid, other=0.0)
    q = _rot(q, c, s)
    k = _rot(k, c, s)
    v = _rot(v, c, s)
    p = _prob(q, k)
    if BACK:
        dy = tl.load(DY + dest, valid, other=0.0)
        dz = _rot(dy, c, s)
        dv = tl.dot(tl.trans(p.to(tl.bfloat16)), dz)
        dp = tl.dot(dz, tl.trans(v))
        ds = (p * (dp - tl.sum(p * dp, axis=1)[:, None]) * 0.125).to(tl.bfloat16)
        dq = tl.dot(ds, k)
        dk = tl.dot(tl.trans(ds), q)
        tl.store(DX + offsets, _rot(dq.to(tl.bfloat16), c, -s), valid)
        tl.store(DX + offsets + 256, _rot(dk.to(tl.bfloat16), c, -s), valid)
        tl.store(DX + offsets + 512, _rot(dv.to(tl.bfloat16), c, -s), valid)
    else:
        z = tl.dot(p.to(tl.bfloat16), v)
        tl.store(OUT + dest, _rot(z.to(tl.bfloat16), c, -s), valid)


class ShortAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, packed, rotary):
        n = packed.shape[0]
        if (
            packed.shape != (n, 20, 768)
            or not 0 < n <= (2**31 - 1) // (20 * 768) - 1
            or packed.dtype != torch.bfloat16
            or rotary.shape != (n, 20, 128)
            or rotary.requires_grad
            or not packed.is_cuda
            or rotary.device != packed.device
        ):
            raise ValueError("Expected fixed full BF16 NuCLR QKV and frozen rotary angles")
        packed, rotary = packed.contiguous(), rotary.contiguous()
        out = packed.new_empty((n, 20, 256))
        _short[(n * 4,)](packed, rotary, out, out, packed, False, num_warps=2)
        ctx.save_for_backward(packed, rotary)
        return out

    @staticmethod
    def backward(ctx, grad):
        saved, rotary = ctx.saved_tensors
        dx = torch.empty_like(saved)
        grad = grad.contiguous()
        _short[(saved.shape[0] * 4,)](saved, rotary, grad, grad, dx, True, num_warps=2)
        return dx, None


def temporal_forward(layer, x, rotary):
    packed = layer.to_qkv(layer.norm(x))
    return layer.to_out(ShortAttention.apply(packed, rotary))
