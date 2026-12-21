"""B200 VB temporal-attention drill-down and matched full-update tests. No retained training."""

import argparse
import copy
import json
import os
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from itertools import islice, pairwise
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

MODES = ("stock", "dense", "recompute", "save_p", "save_both")
STAGES = ("norm", "qkv", "rotate_qkv", "attention", "inverse_layout", "output")
STEPS = 5
ROUNDS = 4


def aggregate(rows, updates):
    """Each row starts and finishes inside one temporal layer."""
    if len(rows) != updates * 4 * 6:
        raise RuntimeError("Missing a temporal layer")
    totals = {}
    for direction in ("fwd", "bwd"):
        times = Counter()
        stages = STAGES if direction == "fwd" else STAGES[::-1]
        for row in rows:
            points = row[direction]
            if tuple(points) != (*stages, "end"):
                raise RuntimeError(
                    f"Unexpected {direction} event order: {list(points)}"
                )
            for a, b in pairwise(points):
                times[a] += points[a].elapsed_time(points[b]) / updates
        totals[direction] = dict(times)
    totals["total"] = {k: totals["fwd"][k] + totals["bwd"][k] for k in STAGES}
    return totals


def detailed(m, x, rotary, rows):
    """Replay the original temporal module operations with stream event boundaries."""
    import torch

    from src.nn.rotary_attention import RotaryTimeEmbedding, _attn_fixedlen

    row = {"fwd": {}, "bwd": {}}
    rows.append(row)

    def record(direction, name):
        points = row[direction]
        if name not in points:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            points[name] = event

    def edge(value, next_stage, grad_stage):
        record("fwd", next_stage)
        value.register_hook(lambda _: record("bwd", grad_stage))
        return value

    edge(x, "norm", "end")
    normalized = edge(m.norm(x), "qkv", "norm")
    packed = edge(m.to_qkv(normalized), "rotate_qkv", "qkv")
    q, k, v = (
        m.rotate(z.view(len(x), 20, 4, 64).permute(0, 2, 1, 3), rotary, 1)
        for z in packed.chunk(3, dim=-1)
    )
    for t in (q, k, v):
        t.register_hook(lambda _: record("bwd", "rotate_qkv"))
    record("fwd", "attention")
    context = edge(_attn_fixedlen(q, k, v), "inverse_layout", "attention")
    joined = m.rotate(context, RotaryTimeEmbedding.invert(rotary), 1)
    joined = edge(
        joined.permute(0, 2, 1, 3).reshape(len(x), 20, 256), "output", "inverse_layout"
    )
    return edge(m.to_out(joined), "end", "output")


def temporal(model):
    modules = [b[0] for b in model.t_blocks] + [b[2] for b in model.st_blocks]
    if len(modules) != 6 or any(
        (m.heads, m.dim_head, m.rotate_value) != (4, 64, True) for m in modules
    ):
        raise RuntimeError("Only the 20-token production VB encoder is supported")
    return modules


@contextmanager
def variant(model, mode, rows=None):
    from src.nn import rotary_attention as attn

    def dense(q, k, v):
        # Deliberately materialize each head's 20x20 scores and FP32 probabilities.
        scores = (q @ k.transpose(-2, -1)).float() * 0.125
        return scores.softmax(dim=-1).to(v.dtype) @ v

    def replacement(module):
        def forward(x, rotary):
            if mode == "detail":
                return detailed(module, x, rotary, rows)
            from scripts.vb_temporal_kernel import ShortAttention

            packed = module.to_qkv(module.norm(x))
            return module.to_out(ShortAttention.apply(packed, rotary, mode))

        return forward

    with ExitStack() as stack:
        if mode == "dense":
            stack.enter_context(patch.object(attn, "_attn_fixedlen", dense))
        elif mode in ("recompute", "save_p", "save_both", "detail"):
            for module in temporal(model):
                stack.enter_context(
                    patch.object(module, "forward", replacement(module))
                )
        elif mode != "stock":
            raise ValueError(mode)
        yield


def layer_check(model):
    """Compare actual outputs, input gradients and every trainable parameter gradient."""
    import torch

    m = temporal(model)[0]
    x = torch.randn(513, 20, 256, device="cuda", requires_grad=True)
    rot = model.rotary_emb(torch.arange(20, device="cuda").repeat(len(x), 1).float())
    dy = torch.randn_like(x).bfloat16()

    def run(mode):
        with variant(model, mode, []), torch.autocast("cuda", dtype=torch.bfloat16):
            out = m(x, rotary=rot)
        grads = torch.autograd.grad(out, (x, *m.parameters()), dy)
        return [out.detach(), *grads]

    def err(a, b):
        return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-9))

    ref = run("stock")
    results = {}
    for mode in ("detail", *MODES[1:]):
        try:
            test = run(mode)
            errors = [err(a, b) for a, b in zip(test, ref, strict=True)]
            if not all(e < 0.04 for e in errors) or errors[0] > 0.02:
                raise ValueError(f"Disagreement with BF16 reference {errors}")
            results[mode] = {
                "output_rel_l2": errors[0],
                "input_grad_rel_l2": errors[1],
                "max_param_grad_rel_l2": max(errors[2:]),
            }
        except Exception as exc:  # noqa: BLE001 - record backend failures before testing other variants
            results[mode] = {"error": str(exc)[:1400]}
        print("CHECK", mode, results[mode], flush=True)
    return results


class Replay:
    def __init__(self, sampler, batches):
        self.sampler, self.batches = sampler, batches

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        return iter(self.batches)


def run(trainer, mode, batches, detail=None, gradients=None, *, half_update=False):
    import torch

    losses = []
    start_step = trainer.train_step
    trainer.train_loader = Replay(trainer.train_loader.sampler, batches)
    original = trainer.logger.log_dict

    def capture(logs):
        losses.append(float(logs["train/loss"]))
        original(logs)

    def grab(optimizer, *args):
        if not gradients:
            gradients.append(
                torch.cat(
                    [
                        p.grad.detach().flatten().float()
                        for g in optimizer.param_groups
                        for p in g["params"]
                        if p.grad is not None
                    ]
                )
            )

    with ExitStack() as stack:
        stack.enter_context(variant(trainer.model, mode, detail))
        stack.enter_context(patch.object(trainer.logger, "log_dict", capture))
        if gradients is not None:
            stack.callback(trainer.optimizer.register_step_pre_hook(grab).remove)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        trainer.train_epoch()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    n = trainer.train_step - start_step
    if half_update:
        # One explicitly requested 42-pair numerical control, never a timing block.
        complete = n == 1 and 2 * len(batches) == trainer.accumulation_steps
    else:
        complete = n * trainer.accumulation_steps == len(batches)
    if n != len(losses) or not complete:
        raise RuntimeError("Incomplete updates")
    return {
        "mode": mode,
        "updates": n,
        "ms": 1000 * elapsed / n,
        "pairs_s": n * (42 if half_update else 84) / elapsed,
        "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "losses": losses,
    }


def snapshot(t):
    import torch

    objects = (t.model, t.ssl_loss, t.optimizer, t.lr_scheduler)
    saved = copy.deepcopy([obj.state_dict() for obj in objects])
    cpu = torch.get_rng_state()
    gpu = torch.cuda.get_rng_state()
    step = t.train_step

    def restore():
        t.optimizer.zero_grad(set_to_none=True)
        for obj, state in zip(objects, saved, strict=True):
            obj.load_state_dict(copy.deepcopy(state))
        t.train_step = step
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state(gpu)

    return restore


def results(blocks):
    final = {}
    for mode in MODES:
        items = [row for row in blocks if row["mode"] == mode]
        if len(items) != ROUNDS:
            continue
        ms = sum(b["ms"] for b in items) / ROUNDS
        final[mode] = {
            "ms": ms,
            "pairs_s": 84000 / ms,
            "peak_gib": max(b["allocated_gib"] for b in items),
            "blocks_ms": [b["ms"] for b in items],
        }
    if "stock" in final:
        for entry in final.values():
            entry["speedup_pct"] = 100 * (final["stock"]["ms"] / entry["ms"] - 1)
    return final


def benchmark(t, report, save):
    import torch

    from scripts.benchmark_pretraining_batches import full_population_stress

    loader = t.train_loader
    loader.sampler.set_epoch(0)
    torch.manual_seed(42)
    count = (4 + STEPS * ROUNDS) * 4
    print("Loading matched VB updates", flush=True)
    try:
        batches = list(islice(loader, count))
    finally:
        loader.shutdown_workers()
    if len(batches) != count or any(
        b is None or len(b["unit_seqlen"]) != 42 for b in batches
    ):
        raise RuntimeError("Unexpected VB pairs")
    report["units"] = [
        sum(len(b["unit_ids"]) for b in batches[i : i + 4]) for i in range(0, count, 4)
    ]
    print("Stock warmup", flush=True)
    report["warmup"] = run(t, "stock", batches[:16])
    restore = snapshot(t)
    report["layer_checks"] = layer_check(t.model)
    save()
    timed = batches[16:]
    if "error" not in report["layer_checks"]["detail"]:
        restore()
        rows = []
        report["detailed_loop"] = run(t, "detail", timed[:24], rows)
        report["temporal_ms"] = aggregate(rows, 6)
        print("TEMPORAL", json.dumps(report["temporal_ms"]), flush=True)
        save()

    # One identical production update, comparing gradients after normalization.
    eligible = []
    report["checks"] = {}
    for mode in MODES:
        if "error" in report["layer_checks"].get(mode, {}):
            continue
        restore()
        gradients = []
        block = run(t, mode, timed[:4], gradients=gradients)
        grad = gradients[0]
        if mode == "stock":
            reference, base_loss = grad, block["losses"][0]
        diff = float((grad - reference).norm() / reference.norm())
        loss_diff = abs(block["losses"][0] - base_loss)
        passed = diff < 0.07 and loss_diff < 0.01
        report["checks"][mode] = {
            "grad_rel_l2": diff,
            "loss_abs": loss_diff,
            "passed": passed,
        }
        if passed:
            eligible.append(mode)
        print("UPDATE", mode, report["checks"][mode], flush=True)
        save()
    if "stock" not in eligible:
        raise RuntimeError("Invalid stock gradient")
    del grad, gradients, reference

    # All arms in a round see the very same windows, weights, Adam state and RNG.
    # Reversing order on adjacent rounds balances early and late positions.
    for i in range(ROUNDS):
        data = timed[i * 4 * STEPS : (i + 1) * 4 * STEPS]
        for mode in eligible if i % 2 == 0 else eligible[::-1]:
            restore()
            block = run(t, mode, data)
            block["round"] = i
            report["blocks"].append(block)
            print(
                "BLOCK",
                i,
                mode,
                round(block["ms"], 2),
                round(block["allocated_gib"], 2),
                flush=True,
            )
            save()
    report["summary"] = results(report["blocks"])
    save()
    base = t.train_dataset.dataset
    rid = max(base.recording_ids, key=lambda r: len(base._recordings[r][2]["rows"]))
    largest = {"recording_id": rid, "units": len(base._recordings[rid][2]["rows"])}
    report["largest"] = largest
    report["stress"] = {}
    for mode in eligible:
        restore()
        torch.cuda.empty_cache()
        status = "passed"
        try:
            with variant(t.model, mode):
                full_population_stress(t, largest, 21)
        except torch.OutOfMemoryError:
            status = "oom"
        report["stress"][mode] = {
            "status": status,
            "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        }
        print("STRESS", mode, report["stress"][mode], flush=True)
        save()


def main():
    from src.nuclr_runtime import configure_nuclr_allocator

    configure_nuclr_allocator()
    os.environ["WANDB_MODE"] = "disabled"
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
    import torch
    from omegaconf import OmegaConf

    from scripts.benchmark_vb_b200 import configuration
    from src.artifacts.lifecycle import atomic_json
    from src.utils import instantiate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    if not os.getenv("SLURM_JOB_ID") or torch.cuda.device_count() != 1:
        raise RuntimeError("Requires one full B200 inside a Slurm allocation")
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    gpu = torch.cuda.get_device_properties(0)
    if "B200" not in gpu.name or "MIG" in gpu.name or gpu.total_memory < 140 * 2**30:
        raise RuntimeError("Wrong GPU")
    output.mkdir(exist_ok=False, parents=True)
    cfg = configuration(
        SimpleNamespace(candidate=21, workers=28, output=output, check_inputs=False)
    )
    t = instantiate(cfg.trainer, cfg=cfg)
    if (
        t.accumulation_steps != 4
        or t.optimizer_steps_per_epoch != 448
        or len(t.train_dataset.recording_ids) != 88
        or len(t.train_loader) != 1790
    ):
        raise RuntimeError("Wrong VB setup")
    OmegaConf.save(t.cfg, output / "resolved.yaml", resolve=True)
    report = {
        "complete": False,
        "slurm_job": os.environ["SLURM_JOB_ID"],
        "gpu": gpu.name,
        "torch": str(torch.__version__),
        "batch": 84,
        "micro": 21,
        "seed": 42,
        "updates_per_block": STEPS,
        "rounds": ROUNDS,
        "blocks": [],
    }

    def save():
        atomic_json(output / "temporal.json", report)

    try:
        benchmark(t, report, save)
        report["complete"] = True
        save()
        print("RESULT", json.dumps(report["summary"]), flush=True)
    finally:
        t.logger.finish()


if __name__ == "__main__":
    main()
