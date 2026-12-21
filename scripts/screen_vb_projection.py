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
from scripts.vb_geglu_project import _project
from scripts.profile_vb_ffn import measure, random, setup
from scripts.vb_geglu import _gate
from scripts.vb_geglu_reduce import gate_grad
from scripts.screen_vb_ffn import relative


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
