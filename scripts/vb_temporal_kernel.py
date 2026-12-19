"""VB attention. One program per 20-step, 64-channel temporal head.

The attention mask is dense within a neuron. Zero-padded rows are private
register tiles, never valid keys. All three policies keep the same BF16 math.
"""

from types import MethodType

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
    PROB,
    ROTATED,
    OUT,
    DY,
    DX,
    BACK: tl.constexpr,
    CACHE: tl.constexpr,
    STORE_ROT: tl.constexpr,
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
    if not (BACK and STORE_ROT):
        q = _rot(q, c, s)
        k = _rot(k, c, s)
        v = _rot(v, c, s)
    tile = g * 400 + i[:, None] * 20 + i[None, :]
    mask = (i[:, None] < 20) & (i[None, :] < 20)
    if BACK and CACHE:
        p = tl.load(PROB + tile, mask, other=0.0)
    else:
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
        if CACHE:
            tl.store(PROB + tile, p, mask)
        if STORE_ROT:
            tl.store(ROTATED + offsets, q, valid)
            tl.store(ROTATED + offsets + 256, k, valid)
            tl.store(ROTATED + offsets + 512, v, valid)
        z = tl.dot(p.to(tl.bfloat16), v)
        tl.store(OUT + dest, _rot(z.to(tl.bfloat16), c, -s), valid)


class ShortAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, packed, rotary, mode):
        n = packed.shape[0]
        if (
            packed.shape != (n, 20, 768)
            or packed.dtype != torch.bfloat16
            or rotary.shape != (n, 20, 128)
            or rotary.requires_grad
            or not packed.is_cuda
            or rotary.device != packed.device
        ):
            raise ValueError("Expected fixed full BF16 VB QKV and frozen rotary angles")
        packed, rotary = packed.contiguous(), rotary.contiguous()
        cache = mode in ("save_p", "save_both")
        rotate = mode == "save_both"
        p = torch.empty(
            (n, 4, 20, 20) if cache else (0,), device=packed.device, dtype=torch.float32
        )
        rotated = torch.empty_like(packed) if rotate else packed
        out = packed.new_empty((n, 20, 256))
        _short[(n * 4,)](
            packed,
            rotary,
            p,
            rotated,
            out,
            out,
            packed,
            False,
            cache,
            rotate,
            num_warps=2,
        )
        ctx.save_for_backward(rotated, rotary, p)
        ctx.cache, ctx.rotate = cache, rotate
        return out

    @staticmethod
    def backward(ctx, grad):
        saved, rotary, p = ctx.saved_tensors
        dx = torch.empty_like(saved)
        grad = grad.contiguous()
        _short[(saved.shape[0] * 4,)](
            saved,
            rotary,
            p,
            saved,
            grad,
            grad,
            dx,
            True,
            ctx.cache,
            ctx.rotate,
            num_warps=2,
        )
        return dx, None, None


def _temporal_forward(self, x, rotary):
    packed = self.to_qkv(self.norm(x))
    context = ShortAttention.apply(packed, rotary, "recompute")
    self.vb_fused_calls += 1
    return self.to_out(context)


def install_recompute(model):
    """Change only the six temporal forwards, keeping parameters and state keys intact."""
    layers = [b[0] for b in model.t_blocks] + [b[2] for b in model.st_blocks]
    if (
        len({id(layer) for layer in layers}) != 6
        or len(layers) != 6
        or any(
            (layer.heads, layer.dim_head, layer.rotate_value) != (4, 64, True)
            for layer in layers
        )
    ):
        raise ValueError("Expected the six 4-head VB temporal attention layers")
    for layer in layers:
        layer.vb_fused_calls = 0
        layer.forward = MethodType(_temporal_forward, layer)
    return layers
