"""Attention backward and dropout/GELU for ZEN reward.

Only dense, unmasked, ragged BF16 attention at D=64, H=4. The native
forward supplies the exact output and logsumexp. No attention dropout.
"""
from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.language.random import philox


@triton.jit
def _mask(u):
    # curand_uniform4, compared at FP32 precision as in ATen CUDA Dropout.cu.
    return u.to(tl.uint32).to(tl.float32) * 2.3283064365386963e-10 + 1.1641532182693481e-10 < 0.9


@triton.jit(do_not_specialize=["n", "start", "seed"])
def _drop_gelu(X, Y, Mask, Table, n, seed, start, THREADS: tl.constexpr, B: tl.constexpr):
    # Native vectorized BF16 path assigns eight adjacent activations to
    # each thread. Each invocation generates four uniforms.
    idx = tl.program_id(0) * (B // 4) + tl.arange(0, B // 4)
    lane = (idx // 2) % THREADS
    group = (idx // (2 * THREADS)) * 2 + idx % 2
    ctr = group.to(tl.int64) + start
    zero = tl.full((B // 4,), 0, tl.uint32)
    a, b, c, d = philox(seed, ctr.to(tl.uint32), (ctr >> 32).to(tl.uint32),
                        lane.to(tl.uint32), zero)
    keep = tl.reshape(tl.join(tl.join(_mask(a), _mask(c)), tl.join(_mask(b), _mask(d))), (B,))
    p = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + p, p < n, 0.)
    y = tl.load(Table + x.to(tl.uint16, bitcast=True).to(tl.int32))
    tl.store(Y + p, tl.where(keep, y, 0.), p < n)
    tl.store(Mask + p, keep, p < n)


def activation_tables():
    # Round to BF16 after native dropout scaling, before computing GELU.
    bits = torch.arange(65536, dtype=torch.int32, device="cuda").short()
    x = (bits.view(torch.bfloat16).float() * (1. / .9)).bfloat16()
    y = torch.nn.functional.gelu(x)
    z = x.float()
    deriv = torch.ops.aten.gelu_backward(torch.ones_like(z), z)
    return y, deriv


@lru_cache(None)
def _max_threads(device):
    props = torch.cuda.get_device_properties(device)
    return props.multi_processor_count * (props.max_threads_per_multi_processor // 256) * 256


def drop_gelu(x, table, block=1024):
    n = x.numel()
    if (not x.is_cuda or x.dtype != torch.bfloat16 or not x.is_contiguous()
            or x.data_ptr() % 16 or n % 8 or not 0 < n < 2**31):
        raise ValueError("Expected aligned packed BF16 with eight elements per vector")
    y = torch.empty_like(x)
    mask = torch.empty_like(x, dtype=torch.bool)
    threads = min(triton.cdiv(n, 256) * 256, _max_threads(x.device))
    # Only used on the single training thread, outside graph capture.
    gen = torch.cuda.default_generators[x.device.index]
    offset = gen.get_offset()
    if offset % 4 or torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Requires eager execution and aligned generator offset")
    gen.set_offset(offset + triton.cdiv(n, 4 * threads) * 4)
    _drop_gelu[(triton.cdiv(n, block),)](x, y, mask, table, n, gen.initial_seed(),
                                          offset // 4, threads, block, num_warps=4)
    return y, mask


@triton.jit
def _deltas(O, G, Delta, n, B: tl.constexpr):
    # Each head uses eight groups of eight consecutive channels.
    row = tl.program_id(0) * B + tl.arange(0, B)
    pos = row[:, None] * 64 + tl.arange(0, 64)[None, :]
    o = tl.load(O + pos, row[:, None] < n, 0.).to(tl.float32)
    g = tl.load(G + pos, row[:, None] < n, 0.).to(tl.float32)
    even, odd = tl.split(tl.reshape(o * g, (B, 8, 2, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    x0, x4 = tl.split(a)
    x1, x5 = tl.split(b)
    x2, x6 = tl.split(c)
    x3, x7 = tl.split(d)
    z = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7
    # Same butterfly order as the CUDA reduction.
    u, v = tl.split(tl.permute(tl.reshape(z, (B, 2, 4)), (0, 2, 1)))
    i, j = tl.split(tl.permute(tl.reshape(u + v, (B, 2, 2)), (0, 2, 1)))
    l, r = tl.split(i + j)
    tl.store(Delta + row, l + r, row < n)


@triton.jit(do_not_specialize=["nq"])
def _bwd(Q, K, V, G, LSE, Delta, CQ, CK, DQ, DK, DV, nq,
         M: tl.constexpr, N: tl.constexpr, FMA: tl.constexpr, DQ_MODE: tl.constexpr,
         TRANS: tl.constexpr):
    # One program per KV tile, descending query order. With a single
    # reward query, allow narrower matrix products than general FlashAttention.
    z = tl.program_id(1)
    batch, h = z // 4, z % 4
    q0 = tl.load(CQ + batch)
    qlen = tl.load(CQ + batch + 1) - q0
    k0 = tl.load(CK + batch)
    klen = tl.load(CK + batch + 1) - k0
    tile = tl.program_id(0)
    if tile * N >= klen:
        return
    d = tl.arange(0, 64)
    col = tile * N + tl.arange(0, N)
    pk = ((k0 + col[:, None]) * 4 + h) * 64 + d[None, :]
    k = tl.load(K + pk, col[:, None] < klen, 0.)
    v = tl.load(V + pk, col[:, None] < klen, 0.)
    dk = tl.full((N, 64), 0., tl.float32)
    dv = tl.full((N, 64), 0., tl.float32)
    blocks = tl.cdiv(qlen, M)
    for j in range(0, blocks):
        ri = (blocks - j - 1) * M + tl.arange(0, M)
        row = q0 + ri
        pq = (row[:, None] * 4 + h) * 64 + d[None, :]
        q = tl.load(Q + pq, ri[:, None] < qlen, 0.)
        g = tl.load(G + pq, ri[:, None] < qlen, 0.)
        ls = tl.load(LSE + h * nq + row, ri < qlen, float("inf"))
        delta = tl.load(Delta + row * 4 + h, ri < qlen, 0.)
        if TRANS:
            scores = tl.trans(tl.dot(k, tl.trans(q)))
            dp = tl.trans(tl.dot(v, tl.trans(g)))
        else:
            scores = tl.dot(q, tl.trans(k))
            dp = tl.dot(g, tl.trans(v))
        neg = -ls[:, None] * 1.4426950408889634
        if FMA:
            logp = tl.fma(scores, 0.18033688011112042, tl.broadcast_to(neg, (M, N)))
        else:
            logp = scores * 0.18033688011112042 + neg
        p = tl.where(col[None, :] < klen, tl.exp2(logp), 0.)
        ds = (p * (dp - delta[:, None])).to(tl.bfloat16)
        dv = tl.dot(tl.trans(p.to(tl.bfloat16)), g, dv)
        dk = tl.dot(tl.trans(ds), q, dk)
        if DQ_MODE == 1:
            dq = tl.dot(ds, k)
            tl.atomic_add(DQ + pq, dq, mask=ri[:, None] < qlen, sem="relaxed")
    tl.store(DK + pk, dk * .125, col[:, None] < klen)
    tl.store(DV + pk, dv, col[:, None] < klen)


@triton.jit(do_not_specialize=["nq"])
def _dq(Q, K, V, G, LSE, Delta, CQ, CK, DQ, nq, M: tl.constexpr, FMA: tl.constexpr):
    z = tl.program_id(1)
    batch, h = z // 4, z % 4
    q0 = tl.load(CQ + batch)
    qlen = tl.load(CQ + batch + 1) - q0
    k0 = tl.load(CK + batch)
    klen = tl.load(CK + batch + 1) - k0
    start = tl.program_id(0) * M
    if start >= qlen:
        return
    d = tl.arange(0, 64)
    ri = start + tl.arange(0, M)
    row = q0 + ri
    pq = (row[:, None] * 4 + h) * 64 + d[None, :]
    q = tl.load(Q + pq, ri[:, None] < qlen, 0.)
    g = tl.load(G + pq, ri[:, None] < qlen, 0.)
    ls = tl.load(LSE + h * nq + row, ri < qlen, float("inf"))
    delta = tl.load(Delta + row * 4 + h, ri < qlen, 0.)
    dq = tl.full((M, 64), 0., tl.float32)
    for j in range(tl.cdiv(klen, 128)):
        col = j * 128 + tl.arange(0, 128)
        pk = ((k0 + col[:, None]) * 4 + h) * 64 + d[None, :]
        k = tl.load(K + pk, col[:, None] < klen, 0.)
        v = tl.load(V + pk, col[:, None] < klen, 0.)
        scores = tl.dot(q, tl.trans(k))
        dp = tl.dot(g, tl.trans(v))
        neg = -ls[:, None] * 1.4426950408889634
        if FMA:
            logp = tl.fma(scores, 0.18033688011112042, tl.broadcast_to(neg, (M, 128)))
        else:
            logp = scores * 0.18033688011112042 + neg
        p = tl.where(col[None, :] < klen, tl.exp2(logp), 0.)
        ds = (p * (dp - delta[:, None])).to(tl.bfloat16)
        # ATen adds 128-key partial results in FP32. Keep the previous
        # accumulator separate from the next dot product's first MMA.
        partial = tl.dot(ds, k)
        dq = tl.inline_asm_elementwise("add.rn.f32 $0,$1,$2;", constraints="=f,f,f",
                                       dtype=tl.float32, is_pure=True, pack=1,
                                       args=[dq, partial])
    tl.store(DQ + pq, dq * .125, ri[:, None] < qlen)


@triton.jit(do_not_specialize=["n"])
def _cast(X, Y, n, B: tl.constexpr):
    p = tl.program_id(0) * B + tl.arange(0, B)
    tl.store(Y + p, tl.load(X + p, p < n, 0.) * .125, p < n)


def backward(q, k, v, out, grad, lse, cq, ck, mq, mk, fma=False, separate=True,
             m=64, n=128, warps=4, stages=2, trans=False):
    if (q.shape[1:] != (4, 64) or k.shape != v.shape or k.shape[1:] != q.shape[1:]
            or any(t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (q, k, v, out))
            or lse.shape != (4, len(q)) or not lse.is_contiguous() or grad.dtype != q.dtype):
        raise ValueError(f"Unexpected layouts {q.shape} {k.shape} {out.stride()} {lse.shape} {lse.stride()}")
    g = grad.contiguous()
    delta = torch.empty(q.shape[:2], device=q.device, dtype=torch.float32)
    _deltas[(triton.cdiv(delta.numel(), 32),)](out, g, delta, delta.numel(), 32)
    dk, dv = torch.empty_like(k), torch.empty_like(v)
    dq = torch.empty_like(q)
    acc = dq if separate else torch.zeros_like(q, dtype=torch.float32)
    grid = (triton.cdiv(mk, n), (len(ck) - 1) * 4)
    _bwd[grid](q, k, v, g, lse, delta, cq, ck, acc, dk, dv, len(q), m, n, fma,
               int(not separate), trans, num_warps=warps, num_stages=stages, enable_fp_fusion=False)
    if separate:
        _dq[(triton.cdiv(mq, m), grid[1])](q, k, v, g, lse, delta, cq, ck, dq, len(q),
                                           m, fma, num_warps=warps, num_stages=stages,
                                           enable_fp_fusion=False)
    else:
        _cast[(triton.cdiv(dq.numel(), 1024),)](acc, dq, dq.numel(), 1024)
    return dq, dk, dv


@triton.jit
def _rgrad(x, c, s, N: tl.constexpr):
    # Transpose the rotation, including the swap of the two sine coefficients.
    even, odd = tl.split(tl.reshape(x, (N, 32, 2)))
    se, so = tl.split(tl.reshape(s, (N, 32, 2)))
    half = tl.reshape(tl.join(odd, -even), (N, 64))
    sin = tl.reshape(tl.join(so, se), (N, 64))
    a = (x.to(tl.float32) * c.to(tl.float32)).to(tl.bfloat16)
    b = (half.to(tl.float32) * sin.to(tl.float32)).to(tl.bfloat16)
    return (a.to(tl.float32) + b.to(tl.float32)).to(tl.bfloat16)


@triton.jit
def _cross_col(Q, K, V, G, LSE, Delta, CK, Part, DK, DV, Table,
               B: tl.constexpr, N: tl.constexpr, ROT: tl.constexpr):
    tile = tl.program_id(0)
    z = tl.program_id(1)
    batch, h = z // 4, z % 4
    start = tl.load(CK + batch)
    size = tl.load(CK + batch + 1) - start
    if tile * N >= size:
        return
    col = tile * N + tl.arange(0, N)
    d = tl.arange(0, 64)
    tok = start + col
    ind = tok[:, None] * 256 + h * 64 + d[None, :]
    k = tl.load(K + ind, col[:, None] < size, 0.)
    v = tl.load(V + ind, col[:, None] < size, 0.)
    # Only the first row of each tensor-core tile is needed. Broadcast to
    # a full tile for identical BF16 MMA product ordering to the native kernel.
    q = tl.load(Q + z * 64 + d)
    g = tl.load(G + z * 64 + d)
    ls = tl.load(LSE + h * B + batch)
    delta = tl.load(Delta + z)
    qtile = tl.broadcast_to(q[None, :], (16, 64))
    gtile = tl.broadcast_to(g[None, :], (16, 64))
    score = tl.dot(k, tl.trans(qtile))
    dp = tl.dot(v, tl.trans(gtile))
    probs = tl.exp2(score * 0.18033688011112042 - ls * 1.4426950408889634)
    ds = (probs * (dp - delta)).to(tl.bfloat16)
    dq = tl.dot(tl.trans(ds), k)
    first = tl.arange(0, 16)
    tl.store(Part + (z * tl.num_programs(0) + tile) * 64 + d[None, :] + first[:, None] * 64,
             dq, first[:, None] == 0)
    p1 = tl.max(probs, 1).to(tl.bfloat16)
    s1 = tl.max(ds.to(tl.float32), 1)
    dk = (s1[:, None] * q[None, :].to(tl.float32) * .125).to(tl.bfloat16)
    dv = (p1[:, None].to(tl.float32) * g[None, :].to(tl.float32)).to(tl.bfloat16)
    if ROT:
        pt = tok[:, None] * 128 + d[None, :]
        c = tl.load(Table + pt, col[:, None] < size, 0.).to(tl.bfloat16)
        s = tl.load(Table + pt + 64, col[:, None] < size, 0.).to(tl.bfloat16)
        dst = tok[:, None] * 512 + h * 64 + d[None, :]
        tl.store(DK + dst, _rgrad(dk, c, s, N), col[:, None] < size)
        tl.store(DK + dst + 256, _rgrad(dv, c, s, N), col[:, None] < size)
    else:
        tl.store(DK + ind, dk, col[:, None] < size)
        tl.store(DV + ind, dv, col[:, None] < size)


@triton.jit
def _cross_reduce(Part, CK, DQ, tiles):
    z = tl.program_id(0)
    batch = z // 4
    length = tl.load(CK + batch + 1) - tl.load(CK + batch)
    col = tl.arange(0, 64)
    dq = tl.full((64,), 0., tl.float32)
    for tile in range(tl.cdiv(length, 128)):
        dq += tl.load(Part + (z * tiles + tile) * 64 + col)
    tl.store(DQ + z * 64 + col, dq * .125)


def cross_backward(q, k, v, out, g, lse, cq, ck, mq, mk, table=None, warps=4):
    b = len(q)
    if mq != 1 or b + 1 != len(cq) or len(cq) != len(ck) or lse.shape != (4, b):
        raise ValueError("Requires a single query per trial")
    g = g.contiguous()
    tiles = triton.cdiv(mk, 128)
    partial = torch.empty((b * 4, tiles, 64), dtype=torch.float32, device=q.device)
    delta = torch.empty(q.shape[:2], device=q.device, dtype=torch.float32)
    _deltas[(triton.cdiv(delta.numel(), 32),)](out, g, delta, delta.numel(), 32)
    dq = torch.empty_like(q)
    if table is None:
        dk, dv = torch.empty_like(k), torch.empty_like(v)
    else:
        dk = k.new_empty((len(k), 512))
        dv = None
    _cross_col[(tiles, b * 4)](q, k, v, g, lse, delta, ck, partial, dk, dv, table,
                               b, 128, table is not None, num_warps=warps, enable_fp_fusion=False)
    _cross_reduce[(b * 4,)](partial, ck, dq, tiles, num_warps=1)
    return (dq, dk, dv) if table is None else (dq, dk)


class RewardCross(torch.autograd.Function):
    """Apply K/V rotary, native attention forward and fused cross backward."""

    @staticmethod
    def forward(ctx, q, kv, table, cq, ck, mq, mk, audit):
        from torch.nn.attention.varlen import AuxRequest
        from torch_brain.nn import RotaryTimeEmbedding
        from src.decoding.zen_kernels.rotary import apply_rotation
        from src.nn import rotary_attention

        if (mq != 1 or q.shape != (len(cq) - 1, 4, 64) or len(cq) != len(ck)
                or kv.shape != (len(table), 512) or not kv.is_contiguous()
                or table.dtype != torch.float32 or not table.is_contiguous()
                or q.dtype != torch.bfloat16 or not q.is_contiguous()):
            raise ValueError("Unexpected VB reward attention inputs")
        parts = kv.view(-1, 2, 4, 64).unbind(1)
        k, v = (apply_rotation(x, table, False, False) for x in parts)
        if audit is not None:
            for x, val in zip(parts, (k, v)):
                audit("forward", val, RotaryTimeEmbedding.rotate(x, table, 1))
        out, lse = rotary_attention.varlen_attn(q, k, v, cq, ck, mq, mk, return_aux=AuxRequest(lse=True))
        if not (out.is_contiguous() and lse.is_contiguous() and lse.shape == (4, len(q))):
            raise ValueError("Unexpected FlashAttention output layout")
        ctx.save_for_backward(q, k, v, out, lse, table, cq, ck)
        ctx.mk = mk
        ctx.audit = audit
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        q, k, v, out, lse, table, cq, ck = ctx.saved_tensors
        args = (q, k, v, out, grad, lse, cq, ck, 1, ctx.mk)
        dq, dkv = cross_backward(*args, table=table)
        if ctx.audit is not None:
            from src.decoding.zen_kernels.check_attention import check_cross
            check_cross(args, table, dq, dkv, ctx.audit)
        return dq, dkv, None, None, None, None, None, None
