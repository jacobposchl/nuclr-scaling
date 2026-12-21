"""BF16 10M VB feed-forward gate, using one lane for both branches in backward."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _gate(PACKED, SEED, MASK, OUT, DY, DX, BACK: tl.constexpr, SAVE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 1024)
    src = row * 2048 + col
    dst = row * 1024 + col
    a = tl.load(PACKED + src).to(tl.float32)
    g = tl.load(PACKED + src + 1024).to(tl.float32)
    if BACK and SAVE:
        keep = tl.load(MASK + dst)
    else:
        keep = tl.rand(tl.load(SEED), dst.to(tl.uint32)) > 0.3
        if SAVE:
            tl.store(MASK + dst, keep)
    # Exact Gaussian CDF, not the tanh approximation.
    cdf = 0.5 * (1.0 + libdevice.erf(g * 0.7071067811865476))
    scale = 1.0 / 0.7
    if BACK:
        dy = tl.load(DY + dst).to(tl.float32)
        d = tl.where(keep, dy * scale, 0.0)
        grad = cdf + g * (0.3989422804014327 * libdevice.exp(-0.5 * g * g))
        tl.store(DX + src, d * (g * cdf))
        tl.store(DX + src + 1024, (d * a) * grad)
    else:
        tl.store(OUT + dst, tl.where(keep, (g * cdf * a) * scale, 0.0))


class Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, packed, save, seed):
        if packed.dtype != torch.bfloat16 or packed.shape[-1] != 2048 or not packed.is_contiguous():
            raise ValueError("Expected a contiguous 2x1024 BF16 gate")
        out = packed.new_empty((*packed.shape[:-1], 1024))
        if packed.numel() >= 2**31:
            raise ValueError("Gate offset exceeds int32")
        mask = torch.empty(out.shape if save else (0,), dtype=torch.bool, device=out.device)
        _gate[(out.numel() // 1024,)](packed, seed, mask, out, out, packed, False, save)
        ctx.save_for_backward(packed, seed, mask)
        ctx.keep = save
        return out

    @staticmethod
    def backward(ctx, grad):
        packed, seed, mask = ctx.saved_tensors
        dx = torch.empty_like(packed)
        _gate[(grad.numel() // 1024,)](packed, seed, mask, grad, grad.contiguous(), dx, True, ctx.keep)
        return dx, None, None


def gate_body(ffn, save, x, seed):
    return ffn.out_proj(Gate.apply(ffn.in_proj(ffn.norm(x)), save, seed))


compiled_body = torch.compile(gate_body, dynamic=True, fullgraph=True)


def feed_forward(ffn, save, compiled, x):
    if not ffn.training or ffn.dp.p != 0.3 or ffn.act.approximate != "none":
        raise ValueError("Training only, GELU and dropout 0.3 required")
    # Draw the same int64 seed as the installed Inductor dropout before compilation.
    seed = torch.randint(-(2**63), 2**63 - 1, (1,), device=x.device)
    if compiled:
        return compiled_body(ffn, save, x, seed)
    norm = ffn.norm
    with torch.autocast(device_type="cuda", enabled=False):
        y = torch.nn.functional.layer_norm(x, norm.normalized_shape, norm.weight.to(x.dtype),
                                           norm.bias.to(x.dtype), norm.eps)
    return ffn.out_proj(Gate.apply(ffn.in_proj(y), save, seed))
