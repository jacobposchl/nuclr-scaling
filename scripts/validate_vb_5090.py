"""Numerical controls for the two VB epoch configurations on one RTX 5090."""

import argparse
import gc
import hashlib
from itertools import islice
import json
import os
from pathlib import Path

from src.nuclr_runtime import configure_nuclr_allocator

if __name__ == "__main__":
    configure_nuclr_allocator()
    os.environ["WANDB_MODE"] = "disabled"
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

import numpy as np
import torch
import torch.nn.functional as F

from scripts.benchmark_vb_5090 import compiler_headers, profile, timed, trainer_for
from scripts.benchmark_vb_b200 import pair_digest
from scripts.benchmark_vb_temporal import snapshot
from scripts.vb_fast import grouped_loss
from scripts.vb_geglu import Gate
from src.artifacts.lifecycle import atomic_json
from src.losses.nuclr_loss import NuCLRLoss
from src.utils.run_resources import check_free_storage, require_idle_gpu


def difference(test, ref):
    test, ref = test.flatten().float(), ref.flatten().float()
    return dict(relative_l2=float((test - ref).norm() / ref.norm().clamp_min(1e-12)),
                cosine=float(F.cosine_similarity(test, ref, dim=0)))


def check_loss():
    """Compare the whole FP32 projector, inputs, counts and scalar loss.

    Reuse probe and neuron labels across pairs, include unmatched anchors, unequal
    insertion sizes, missing positives and an insertion with no valid negatives.
    """
    cases = [
        [("a1 a2 a3 b4 b5 c6", "a2 a3 a7 b5 b8 c6"),
         ("a1 a3 b2", "a3 b2 b9"), ("a1 a4", "a3 a7"), ("a1 b2", "a1 b2")],
        [("a1 a2", "a3 a4"), ("a1 b2", "a1 b2")],
        [("a1 a2 a3 a4 a5", "a1 a2 a4 a5"), ("a1 b2 b3", "a4 b2 b7")],
    ]
    checks = []
    for windows in cases:
        items = [view.split() for pair in windows for view in pair]
        units = np.array([u for view in items for u in view])
        probes = np.array([u[0] for u in units])
        lens = torch.tensor(list(map(len, items)))
        loss = NuCLRLoss(16, 0.2, True, full_denom=True)
        x = torch.randn(len(units), 16, requires_grad=True)
        params = (x, *loss.parameters())
        ref, original = loss(x, lens, units, probes)
        value, logs = grouped_loss(loss, x, lens, units, probes)
        ref_grad = torch.autograd.grad(ref, params)
        grads = torch.autograd.grad(value, params)
        if logs["loss_weight"] != original["loss_weight"]:
            raise RuntimeError("Incorrect weight")
        torch.testing.assert_close(value, ref, atol=2e-6, rtol=1e-5)
        for grad, expected in zip(grads, ref_grad, strict=True):
            torch.testing.assert_close(grad, expected, atol=2e-6, rtol=1e-5)
        checks.append(dict(matches=logs["loss_weight"], loss_abs=float((value-ref).detach().abs()),
                           grad_abs=max(float((a-b).abs().max()) for a, b in zip(grads, ref_grad))))
    return checks


def check_gate():
    """Match compiled PyTorch dropout under a restored random state."""
    @torch.compile(dynamic=True, fullgraph=True)
    def reference(x):
        a, g = x.chunk(2, dim=-1)
        return F.dropout(F.gelu(g) * a, 0.3, training=True)

    x = torch.randn(1021, 2048, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    dy = torch.randn_like(x[:, :1024])
    rng = torch.cuda.get_rng_state()
    ref = reference(x)
    grad, = torch.autograd.grad(ref, x, dy)
    result = {}
    for save in (False, True):
        torch.cuda.set_rng_state(rng)
        seed = torch.randint(-(2**63), 2**63 - 1, (1,), device=x.device)
        y = Gate.apply(x, save, seed)
        dx, = torch.autograd.grad(y, x, dy)
        value = difference(y.detach(), ref.detach())
        backward = difference(dx, grad)
        if not (value["relative_l2"] < 0.001 and backward["relative_l2"] < 0.001):
            raise ValueError(f"Gate mismatch {value}, {backward}")
        result["saved" if save else "regenerated"] = dict(output=value, gradient=backward)
    return result


def parameters(t):
    return torch.cat([p.detach().float().flatten() for g in t.optimizer.param_groups for p in g["params"]])


def compare_updates(t, ffn_mode=None):
    """Independent comparisons from one warmed state. Include a 42-pair control."""
    baseline, candidate = ("compiled_lean", ffn_mode) if ffn_mode else ("stock", "compiled_lean")
    acc = t.accumulation_steps
    loader = t.train_loader
    loader.sampler.set_epoch(0)
    torch.manual_seed(42)
    try:
        data = list(islice(loader, 7 * acc))
    finally:
        loader.shutdown_workers()
    if len(data) != 7 * acc or any(b is None for b in data):
        raise ValueError("Incomplete validation inputs")
    timed(t, baseline, data[:3*acc])
    restore = snapshot(t)
    before = parameters(t)
    checks = []
    for i in range(3, 7):
        example = data[i*acc:i*acc+(acc if i < 6 else acc//2)]
        hashes = sorted(h for b in example for h in pair_digest(b))
        if len(hashes) != (84 if i < 6 else 42):
            raise ValueError("Invalid validation batch")
        for name in (baseline, candidate):
            restore()
            gradients, counts = [], []
            hook = t.ssl_loss.register_forward_hook(
                lambda m, inp, out: counts.append(int(out[1]["train/loss_weight"]))
            )
            try:
                loss = timed(t, name, example, gradients, half_update=(i == 6))["losses"][0]
            finally:
                hook.remove()
            grad = gradients[0]
            delta = parameters(t) - before
            if name == baseline:
                base, ref, update, matches = loss, grad, delta, counts
            else:
                case = dict(pairs=len(hashes), digest=hashlib.sha256("".join(hashes).encode()).hexdigest(),
                            matches=sum(counts), same_counts=counts == matches, loss_abs=abs(loss-base),
                            gradient=difference(grad, ref), adam=difference(delta, update))
                print("CHECK", json.dumps(case), flush=True)
                checks.append(case)
    timings = {}
    # Compare the integrated paths within the same process, including the transfer
    # of CPU-prepared indices. Every block starts from the warmed snapshot.
    modes = (baseline, candidate) if ffn_mode else ("stock", "recompute", "compiled_lean")
    for mode in modes:
        restore()
        timed(t, mode, data[3*acc:4*acc])
        timings[mode] = []
    for order in (modes, modes[::-1]) * (2 if ffn_mode else 1):
        for mode in order:
            restore()
            row = timed(t, mode, data[3*acc:7*acc])
            timings[mode].append(row)
            print("RATE", t.micro_batch_size, mode, row["pairs_s"], flush=True)
    if ffn_mode:
        p = {}
        for mode in modes:
            restore()
            p[mode] = profile(t, mode, data[3*acc:7*acc])
    else:
        restore()
        p = profile(t, candidate, data[3*acc:7*acc])
    return checks, timings, p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--python-include", type=Path)
    parser.add_argument("--ffn-mode", choices=("fused_bias", "fused_proj"),
                        help="Compare a feed-forward variant against compiled_lean")
    parser.add_argument("--data-root", default="/home/jposchl/data/processed")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    args = parser.parse_args()
    compiler_headers(args.python_include)
    base = args.output
    check_free_storage(base, 2)
    idle = require_idle_gpu(os.getenv("CUDA_VISIBLE_DEVICES", "0"))
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1 or "5090" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Select one idle RTX 5090")
    torch.cuda.set_device(0)
    torch.manual_seed(42)
    base.mkdir(parents=True, exist_ok=False)
    report = dict(complete=False, gpu=torch.cuda.get_device_name(), idle=idle,
                  torch=str(torch.__version__), checks={}, timings={}, profiles={})
    report["loss"] = check_loss()
    atomic_json(base / "results.json", report)
    report["gate"] = check_gate()
    atomic_json(base / "results.json", report)
    for micro in (6, 3):
        args.output = base / str(micro)
        args.output.mkdir()
        t = trainer_for(args, micro)
        try:
            checks, timings, p = compare_updates(t, args.ffn_mode)
            report["checks"][str(micro)] = checks
            report["timings"][str(micro)] = timings
            report["profiles"][str(micro)] = p
            atomic_json(base / "results.json", report)
        finally:
            t.logger.finish()
        del t
        gc.collect()
        torch.cuda.empty_cache()
    report["same_full_batches"] = all(a["digest"] == b["digest"]
                                      for a, b in zip(report["checks"]["3"][:3], report["checks"]["6"][:3]))
    for rows in report["checks"].values():
        for row in rows:
            if not (row["same_counts"] and row["gradient"]["relative_l2"] < .01
                    and row["loss_abs"] < .005 and row["adam"]["cosine"] > .99):
                raise RuntimeError("Numerical agreement check failed")
    report["complete"] = True
    atomic_json(base / "results.json", report)


if __name__ == "__main__":
    main()
