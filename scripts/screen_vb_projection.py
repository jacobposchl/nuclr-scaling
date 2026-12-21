"""Test whether fusing tensor-core projections into the VB gate beats cuBLAS."""

import os
from src.nuclr_runtime import configure_nuclr_allocator

if __name__ == "__main__":
    configure_nuclr_allocator()
    os.environ["WANDB_MODE"] = "disabled"
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

from functools import partial
import json
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from scripts.profile_vb_ffn import measure, random, setup
from scripts.vb_geglu import _gate
from scripts.vb_geglu_reduce import gate_grad
from scripts.screen_vb_ffn import relative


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


CONFIGS = [(32, 64, 64, 4, 3), (32, 128, 64, 4, 3), (64, 32, 64, 4, 3),
           (64, 64, 64, 4, 3), (64, 64, 32, 4, 4), (64, 64, 64, 4, 2),
           (64, 128, 32, 4, 4), (64, 128, 64, 8, 2), (128, 32, 64, 4, 3),
           (128, 64, 32, 4, 3), (128, 64, 64, 8, 2), (128, 64, 32, 8, 4),
           (128, 128, 32, 8, 3), (64, 64, 64, 2, 2), (32, 64, 64, 2, 2)]

def screen(rows, back):
    x, b = random(rows, 256), random(2048)
    w = random(256, 1024) if back else random(2048, 256)
    w.mul_(1/16)
    seed = torch.tensor([1324567], device="cuda")
    packed = random(rows, 2048)

    def control():
        if back:
            return gate_grad(packed, seed, x @ w, 64, 32, 4)
        up = torch.addmm(b, x, w.T)
        y = x.new_empty((rows, 1024))
        _gate[(rows,)](up, seed, seed, y, y, up, False, False)
        return up, y

    def fused(m, n, k, warps, stages):
        tiles = triton.cdiv(rows, m)
        y = x.new_empty((0,) if back else (rows, 1024))
        db = x.new_empty((tiles, 2048) if back else (0,), dtype=torch.float32)
        result = torch.empty_like(packed)
        _project[(tiles * (1024 // n),)](
            x, w, b, seed, packed if back else result, y, result, db, rows,
            back, m, n, k, num_warps=warps, num_stages=stages
        )
        if back:
            return result, db.sum(0).bfloat16()
        return result, y

    ref = control()
    ops = {"separate": control}
    checks = {}
    for config in CONFIGS:
        label = "_".join(map(str, config))
        fn = partial(fused, *config)
        try:
            tests = fn()
            diffs = [relative(v, u) for v, u in zip(tests, ref)]
            checks[label] = diffs
            if all(x < .005 for x in diffs):
                ops[label] = fn
            del tests
        except triton.runtime.errors.OutOfResources as exc:
            checks[label] = str(exc)[:200]
    ms = measure(ops, repeats=6, rounds=5)
    return dict(rows=rows, backward=back, ms=ms, errors=checks)


def main():
    report, save = setup()
    for rows in (123660, 61820):
        for back in (True, False):
            result = screen(rows, back)
            report["rows"].append(result)
            print("RATES", rows, back, json.dumps(result["ms"]), flush=True)
            save()
    report["complete"] = True
    save()


if __name__ == "__main__":
    main()
