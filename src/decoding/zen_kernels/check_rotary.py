"""Numerical checks for a frozen-embedding ZEN benchmark, no optimizer updates."""
from collections import Counter
from contextlib import nullcontext
import json

import torch
import triton
from torch_brain.nn import RotaryTimeEmbedding

from src.decoding.zen_kernels.rotary import fused_rotations, rotate, _Inverse
from src.metrics.metrics import LOSS_DICT
from src.utils.util import move_to_device


def exact(label, actual, expected):
    if actual.dtype != expected.dtype or not torch.equal(actual, expected):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0, msg=lambda msg: f"{label}: {msg}")
    if not torch.isfinite(actual).all():
        raise ValueError(f"Nonfinite {label}")


def test_rotations():
    """Check packing/stride, boundary masks, the transpose and both signs."""
    cases = 0
    torch.manual_seed(2026)
    for n, pack in ((1, 1), (127, 3), (128, 1), (259, 2), (211456, 3), (129, 3)):
        table = torch.randn(n, 128, device="cuda", dtype=torch.float64 if n == 129 else torch.float32)
        for inverse in (False, True):
            x = torch.randn(n, pack, 4, 64, dtype=torch.bfloat16, device="cuda")[:, -1]
            x.requires_grad_()
            g = torch.randn(n, 2, 4, 64, dtype=x.dtype, device=x.device)[:, 0]
            ref = RotaryTimeEmbedding.rotate(x, RotaryTimeEmbedding.invert(table) if inverse else table, 1)
            candidate = rotate(x, _Inverse(table) if inverse else table, 1)
            exact("rotation", candidate, ref)
            exact("rotation gradient", torch.autograd.grad(candidate, x, g)[0],
                  torch.autograd.grad(ref, x, g)[0])
            cases += 1
    return cases


def compare_gradients(a, b):
    if a.keys() != b.keys() or not a:
        raise ValueError("Missing parameter gradients")
    denom = err = worst = changed = 0
    max_abs = 0
    worst_name = None
    for name in a:
        x, y = a[name], b[name]
        if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
            raise ValueError(f"Nonfinite gradients for {name}")
        delta = (x - y).norm().item()
        norm = x.norm().item()
        err += delta ** 2
        denom += norm ** 2
        changed += int(not torch.equal(x, y))
        max_abs = max(max_abs, (x - y).abs().max().item())
        relative = delta / max(norm, 1e-12)
        if relative > worst:
            worst, worst_name = relative, name
    if denom == 0:
        raise ValueError("All gradients are zero")
    return dict(tensors=len(a), changed=changed, max_abs=max_abs, rel_l2=(err / denom)**.5,
                worst_tensor_rel_l2=worst, worst_tensor=worst_name)


def check(trainer, out, blocks=False, fast=False):
    report = dict(torch=torch.__version__, triton=triton.__version__,
                  gpu=torch.cuda.get_device_name(), batches=[])

    def write():
        (out / "correctness.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        print(json.dumps(report), flush=True)

    with torch.random.fork_rng(devices=[0]):
        report["synthetic_cases"] = test_rotations()
        if blocks:
            from src.decoding.zen_kernels.check_blocks import synthetic
            from src.decoding.zen_kernels.blocks import block_kernels
            report["blocks"] = synthetic(True)
            write()
            if not report["blocks"]["passed"]:
                raise ValueError("Block verification failed")
            if fast:
                from src.decoding.zen_kernels.check_attention import warmup
                report["fast_reward"] = warmup()
    write()
    torch.cuda.empty_cache()
    trainer.set_model_mode("train")
    trainer.train_loader.sampler.set_epoch(0)
    loader = iter(trainer.train_loader)
    for batch in (1, 2):
        X, Y = move_to_device(next(loader), trainer.device)
        report["query_timestamps"] = str(Y["ts"].dtype)
        before = torch.cuda.get_rng_state()
        before_cpu = torch.get_rng_state()
        counts = Counter()

        def audit(name, candidate, expected):
            exact(name, candidate, expected)
            counts[name] += 1

        def replay(fused):
            trainer.optimizer.zero_grad(set_to_none=True)
            torch.set_rng_state(before_cpu)
            torch.cuda.set_rng_state(before)
            ctx = fused_rotations(trainer, audit) if fused else nullcontext()
            extra = block_kernels(trainer, audit, fast=fast) if fused and blocks else nullcontext()
            with ctx, extra:
                with torch.autocast("cuda", dtype=trainer.precision.dtype):
                    pred = trainer.forward(X, Y)
                    loss = LOSS_DICT[trainer.train_dataset.loss_name](pred, Y["values"])
                loss.backward()
            grads = {name: p.grad.detach().float().cpu() for name, p in trainer.decoder.named_parameters()
                     if p.requires_grad and p.grad is not None}
            missing = [name for name, p in trainer.decoder.named_parameters()
                       if p.requires_grad and p.grad is None]
            if missing:
                raise RuntimeError(f"Missing gradients: {missing}")
            return pred.detach(), loss.detach(), grads, torch.cuda.get_rng_state(), torch.get_rng_state()

        # Distinguish natural backward variation from a change in rotation.
        ref = replay(False)
        repeat = replay(False)
        candidate = replay(True)
        for result in (repeat, candidate):
            for i, label in ((0, "logits"), (1, "loss"), (3, "CUDA RNG"), (4, "CPU RNG")):
                exact(label, result[i], ref[i])
        expected = dict(forward=48, inverse=16, grad=48, inverse_grad=16)
        if blocks:
            expected.update(norm=20, mean=20, rstd=20, norm_dx=20, norm_dw=20, norm_db=20,
                            gelu_dropout_dx=8)
        if fast:
            expected.update(dropout_mask=8, dropout_rng=8, dropout_gelu=8, cross_dq=4,
                            raw_dq=4, raw_dk=4, raw_dv=4)
        if counts != expected:
            raise RuntimeError(f"Missing comparisons: {counts}")
        noise = compare_gradients(ref[2], repeat[2])
        diff = compare_gradients(ref[2], candidate[2])
        report["batches"].append(dict(batch=batch, samples=len(Y["values"]),
            neurons=len(X["decoder_input"]["bins"]), logits_loss_rng_exact=True,
            exact_rotations=dict(counts), loss=ref[1].item(), control=noise, fused=diff))
        write()
        # Local values/gradients above must be exact. The full decoder uses
        # FlashAttention, whose production backward can vary across replays.
        if diff["rel_l2"] > max(1e-6, 2 * noise["rel_l2"]) or diff["rel_l2"] > .01:
            raise RuntimeError(f"Full decoder gradient discrepancy: {diff} vs {noise}")
        del ref, repeat, candidate
        if blocks or (batch == 1 and (noise["changed"] or diff["changed"])):
            # Ask PyTorch to take the deterministic backward path in this
            # extra control only. The timed run uses ordinary FlashAttention.
            torch.use_deterministic_algorithms(True)
            try:
                fixed_ref = replay(False)
                fixed_candidate = replay(True)
                exact("deterministic logits", fixed_ref[0], fixed_candidate[0])
                exact("deterministic loss", fixed_ref[1], fixed_candidate[1])
                exact("deterministic CUDA RNG", fixed_ref[3], fixed_candidate[3])
                exact("deterministic CPU RNG", fixed_ref[4], fixed_candidate[4])
                fixed = compare_gradients(fixed_ref[2], fixed_candidate[2])
                report["deterministic"] = fixed
                report["batches"][-1]["deterministic"] = fixed
                write()
                if fixed["changed"]:
                    raise ValueError(f"Deterministic gradient mismatch: {fixed}")
                del fixed_ref, fixed_candidate
            except RuntimeError as exc:
                if blocks or "determin" not in str(exc).lower():
                    raise
                report["determinism_unavailable"] = str(exc)
            finally:
                torch.use_deterministic_algorithms(False)
    report["passed"] = True
    write()
