"""Fused projections and GEGLU for the BF16 256-wide VB training benchmark."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _project(X, W, B, SEED, PACKED, Y, DX, DB, ROWS, BACK: tl.constexpr,
             M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    tile = tl.program_id(0)
    block = tile // (1024 // N)
    row = block * M + tl.arange(0, M)
    col = (tile % (1024 // N)) * N + tl.arange(0, N)
    src = row[:, None] * 2048 + col[None, :]
    dst = row[:, None] * 1024 + col[None, :]
    valid = row[:, None] < ROWS
    acc = tl.zeros((M, N), dtype=tl.float32)
    if not BACK:
        second = tl.zeros((M, N), dtype=tl.float32)
    for i in range(0, 256 // K):
        k = i * K + tl.arange(0, K)
        x = tl.load(X + row[:, None] * 256 + k[None, :], valid, other=0)
        if BACK:
            w = tl.load(W + k[:, None] * 1024 + col[None, :])
        else:
            off = k[:, None] + col[None, :] * 256
            w = tl.load(W + off)
            v = tl.load(W + off + 1024 * 256)
            second = tl.dot(x, v, second)
        acc = tl.dot(x, w, acc)

    if BACK:
        a = tl.load(PACKED + src, valid, other=0).to(tl.float32)
        g = tl.load(PACKED + src + 1024, valid, other=0).to(tl.float32)
    else:
        a16 = (acc + tl.load(B + col)[None, :]).to(tl.bfloat16)
        g16 = (second + tl.load(B + col + 1024)[None, :]).to(tl.bfloat16)
        tl.store(PACKED + src, a16, valid)
        tl.store(PACKED + src + 1024, g16, valid)
        a = a16.to(tl.float32)
        g = g16.to(tl.float32)
    keep = tl.rand(tl.load(SEED), dst.to(tl.uint32)) > 0.3
    cdf = 0.5 * (1.0 + libdevice.erf(g * 0.7071067811865476))
    if BACK:
        dy = acc.to(tl.bfloat16).to(tl.float32)
        d = tl.where(keep, dy * (1.0 / 0.7), 0.0)
        deriv = cdf + g * (0.3989422804014327 * libdevice.exp(-0.5 * g * g))
        da = (d * (g * cdf)).to(tl.bfloat16)
        dg = ((d * a) * deriv).to(tl.bfloat16)
        tl.store(DX + src, da, valid)
        tl.store(DX + src + 1024, dg, valid)
        start = block * 2048 + col
        tl.store(DB + start, tl.sum(da.to(tl.float32), 0))
        tl.store(DB + start + 1024, tl.sum(dg.to(tl.float32), 0))
    else:
        tl.store(Y + dst, tl.where(keep, (g * cdf * a) * (1.0 / 0.7), 0.0), valid)


class ProjectedGate(torch.autograd.Function):
    """Fuse the expansion forward and the contraction's input gradient.

    Round each logical GEMM output to BF16 before applying the gate. Leave the
    two reduction-heavy weight gradients and the narrow output GEMMs to PyTorch.
    """
    @staticmethod
    def forward(ctx, x, up, bias, down, out_bias, seed):
        rows = x.numel() // 256
        if (x.shape[-1] != 256 or up.shape != (2048, 256) or down.shape != (256, 1024)
                or bias.shape != (2048,) or out_bias.shape != (256,)
                or rows <= 0 or rows > (2**31 - 1) // 2048 - 127):
            raise ValueError("Unsupported VB projection dimensions")
        for v in (x, up, bias, down, out_bias):
            if v.dtype != torch.bfloat16 or not v.is_contiguous() or not v.is_cuda:
                raise ValueError("Contiguous BF16 CUDA inputs required")
        packed = x.new_empty((rows, 2048))
        y = x.new_empty((rows, 1024))
        _project[(((rows + 127) // 128) * 16,)](
            x, up, bias, seed, packed, y, None, None, rows, False, 128, 64, 32,
            num_warps=4, num_stages=3
        )
        ctx.save_for_backward(x, up, down, packed, y, seed)
        return F.linear(y, down, out_bias).view_as(x)

    @staticmethod
    def backward(ctx, grad):
        x, up, down, packed, y, seed = ctx.saved_tensors
        dout = grad.contiguous().view(-1, 256)
        if dout.dtype != torch.bfloat16:
            raise ValueError("Expected the gradient of a BF16 projection")
        rows = dout.size(0)
        tiles = (rows + 63) // 64
        dx = torch.empty_like(packed)
        partial = packed.new_empty((tiles, 2048), dtype=torch.float32)
        _project[(tiles * 32,)](
            dout, down, None, seed, packed, None, dx, partial, rows, True, 64, 32, 64,
            num_warps=4, num_stages=3
        )
        db = partial.sum(0).bfloat16()
        return ((dx @ up).view_as(x), dx.T @ x.view(-1, 256), db,
                dout.T @ y, dout.sum(0), None)


@torch.compile(dynamic=True, fullgraph=True)
def projected_body(layer, x, seed):
    return ProjectedGate.apply(
        layer.norm(x).bfloat16().contiguous(),
        layer.in_proj.weight.bfloat16(), layer.in_proj.bias.bfloat16(),
        layer.out_proj.weight.bfloat16(), layer.out_proj.bias.bfloat16(), seed
    )


def projected_forward(layer, x):
    if not layer.training or layer.dp.p != 0.3 or layer.act.approximate != "none":
        raise ValueError("Only VB training with exact GELU and dropout 0.3")
    seed = torch.randint(-(2**63), 2**63 - 1, (1,), device=x.device)
    return projected_body(layer, x, seed)
