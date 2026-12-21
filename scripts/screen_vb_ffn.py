"""Screen bias reduction tiles and replay complete, differentiable BF16 blocks."""

from src.nuclr_runtime import configure_nuclr_allocator
import os

if __name__ == "__main__":
    configure_nuclr_allocator()
    os.environ["WANDB_MODE"] = "disabled"
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

from functools import partial
import json
import torch

from scripts.profile_vb_ffn import FFN, measure, random, setup
from scripts.vb_geglu import _gate, feed_forward
from scripts.vb_geglu_project import projected_forward
from scripts.vb_geglu_reduce import gate_grad, reduced_forward


TILES = [(8, 128, 4), (8, 256, 4), (16, 64, 4), (16, 128, 4),
         (16, 256, 8), (32, 32, 4), (32, 64, 4), (32, 64, 8), (32, 128, 8),
         (64, 32, 4), (64, 64, 8), (4, 256, 4), (8, 64, 2),
         (128, 32, 8), (128, 64, 8), (128, 16, 4), (256, 16, 8)]


def relative(test, base):
    return float((test.float() - base.float()).norm() / base.float().norm().clamp_min(1e-10))


def tiles(rows):
    x = random(rows, 2048)
    dy = random(rows, 1024)
    seed = torch.tensor([-46786711], device="cuda")

    def control():
        dx = torch.empty_like(x)
        _gate[(rows,)](x, seed, seed, dy, dy, dx, True, False)
        return dx, dx.sum(0)

    ref, db = control()
    ops = {"separate": control}
    checks = {}
    for m, n, w in TILES:
        label = f"{m}_{n}_{w}"
        op = partial(gate_grad, x, seed, dy, m, n, w)
        dx, grad = op()
        err, bias_err = relative(dx, ref), relative(grad, db)
        checks[label] = [err, bias_err]
        if err < 1e-4 and bias_err < 0.001:
            ops[label] = op
    ms = measure(ops, repeats=7, rounds=5)
    return dict(ms=ms, errors=checks)


def blocks(units, rank, candidates):
    layer = FFN(256, 4, 0.3, True).cuda().train()
    x = random(units, 20, 256) if rank == 3 else random(units*20, 256)
    dy = torch.randn_like(x)
    x.requires_grad_(True)

    def step(fn):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = fn(x)
        return (y.detach(), *torch.autograd.grad(y, (x, *layer.parameters()), dy))

    ops = {"compiled_lean": partial(step, partial(feed_forward, layer, False, True))}
    checks = {}
    rng = torch.cuda.get_rng_state()
    ref = ops["compiled_lean"]()
    for label in candidates:
        impl = (partial(projected_forward, layer) if label == "fused_proj"
                else partial(reduced_forward, layer, label))
        fn = partial(step, impl)
        torch.cuda.set_rng_state(rng)
        out = fn()
        diffs = [relative(y, z) for y, z in zip(out, ref, strict=True)]
        checks[label] = diffs
        if all(x < 0.002 for x in diffs):
            ops[label] = fn
    return dict(ms=measure(ops, repeats=10, rounds=6), errors=checks)


def main():
    report, save = setup()
    for units in (6183, 3091):
        row = dict(units=units, tiles=tiles(units * 20))
        report["rows"].append(row)
        save()
        ms = row["tiles"]["ms"]
        print("TILES", units, json.dumps(ms), flush=True)
        eligible = {"64_32_4", "64_64_8", "128_32_8", "128_64_8"}
        best = sorted(eligible.intersection(ms), key=ms.get)[:3]
        if not best:
            raise RuntimeError("No tiles matched the control")
        for rank in (3, 2):
            result = blocks(units, rank, best + ["fused_proj"])
            row[f"rank{rank}"] = result
            print("BLOCK", units, rank, json.dumps(result), flush=True)
            save()
    report["complete"] = True
    save()


if __name__ == "__main__":
    main()
