"""One full, unaugmented Allen probe pair on every fourth joint NuCLR update."""

from collections import defaultdict
import math
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from src.datasets.stimulus_pairs import VB, VC


PERIOD = 4
COEFFICIENT = 0.1


class OTCheckComplete(Exception):
    """Stop a disposable validation run after logging its final optimizer update."""


def symmetric_ot_loss(projected, mass, tau_inv):
    """Average the two conditional cross-entropies weighted by the joint OT mass."""
    if mass.ndim != 2 or sum(mass.shape) != len(projected):
        raise ValueError("OT target and projected unit counts disagree")
    vb, vc = F.normalize(projected, dim=-1).split(mass.shape)
    logits = (vb @ vc.T) * tau_inv
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    return -0.5 * (mass * (logits.log_softmax(dim=1) + logits.log_softmax(dim=0))).sum()


def _tokenize_pair(sample, tokenizer):
    from torch_brain.batching import collate

    vb, vc, mass = sample
    sizes = (len(vb.units), len(vc.units))
    if (min(sizes) < 2 or mass.shape != sizes or not np.isfinite(mass).all()
            or (mass < 0).any() or not np.isclose(mass.sum(dtype=np.float64), 1.0)):
        raise ValueError("Expected normalized joint OT mass for both full probes")
    inputs = []
    for raw, source in ((vb, VB), (vc, VC)):
        # OTWindowPairs verifies exact teacher order. NuCLR.tokenize preserves
        # that order including neurons without spikes in this window.
        probes, ids = raw.units.probe_id, raw.units.id
        if (len(set(probes)) != 1 or not probes[0].startswith(source + "/")
                or len(set(ids)) != len(ids) or not all(uid.startswith(source + "/") for uid in ids)):
            raise ValueError(f"Expected a single {source} probe with unique unit IDs")
        tokens = tokenizer(raw)
        if tokens is None:
            raise ValueError("Failed to tokenize an OT probe")
        inputs.append(tokens)
    batch = collate(inputs)
    if batch["spax_seqlen"].tolist() != list(sizes) or len(batch["bins"]) != sum(sizes):
        raise ValueError("OT tokenization changed probe boundaries")
    return batch, torch.from_numpy(mass)


class _Moments:
    """Population statistics over this invocation without retaining every update."""

    def __init__(self):
        self.count = 0
        self.mean = self.m2 = 0.
        self.minimum, self.maximum = math.inf, -math.inf

    def add(self, value):
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)
        self.minimum = min(self.minimum, value)
        self.maximum = max(self.maximum, value)

    def summary(self):
        return dict(count=self.count, mean=self.mean, std=math.sqrt(self.m2 / self.count),
                    min=self.minimum, max=self.maximum)


class JointOT:
    """Interleave OT at update boundaries, outside the normal NuCLR pair reduction."""

    def __init__(self, trainer, pairs):
        self.trainer, self.pairs = trainer, pairs
        self.start_step = trainer.train_step
        self.check_steps = trainer.cfg.get("ot_check_steps")
        if self.check_steps is not None and (type(self.check_steps) is not int or self.check_steps < 1):
            raise ValueError("ot_check_steps must be a positive integer")
        self.blocks = tuple(map(str, pairs.blocks))
        self.by_stimulus = dict.fromkeys(self.blocks, 0)
        if len(self.by_stimulus) != 3 or len(self.blocks) != 3:
            raise ValueError("Joint OT requires three distinct teacher blocks")
        self.warmup = PERIOD * len(self.blocks)
        self.policy = dict(coefficient=COEFFICIENT, every_optimizer_steps=PERIOD,
                           stimuli=list(self.blocks), tau=trainer.ssl_loss.tau,
                           target="joint_mass_symmetric_cross_entropy", full_probes=True)
        self.updates = 0
        self.seconds = 0.
        self.last = {}
        self.stats = defaultdict(_Moments)

    def start_epoch(self):
        # Time the complete input + training loop, excluding epoch checkpoint I/O.
        self.step_start = perf_counter()

    @property
    def checking(self):
        return self.check_steps is not None or self.updates < self.warmup

    def _add_pair(self, pair_index):
        t = self.trainer
        if self.checking and t.device.type == "cuda":
            torch.cuda.synchronize(t.device)
        started = perf_counter()
        inputs, mass = _tokenize_pair(self.pairs.sample(pair_index), t.model.tokenize)
        inputs = {k: v.to(t.device) for k, v in inputs.items()}
        with torch.autocast(device_type=t.device.type, dtype=t.precision.dtype):
            x = t.model(**inputs)
            # Invoke the existing projector directly. The ordinary loss hook
            # must see only the two-view NuCLR micro-batches.
            loss = symmetric_ot_loss(t.ssl_loss.projector(x), mass.to(t.device), t.ssl_loss.tau_inv)

        # Only this auxiliary pass uses x, so its retained gradient measures
        # the isolated weighted signal entering the shared encoder.
        x.retain_grad()
        (COEFFICIENT * loss).backward()
        value, norm = torch.stack((loss.detach(), x.grad.float().norm())).tolist()
        if not math.isfinite(value) or not (0 < norm < math.inf):
            raise FloatingPointError(f"Invalid OT pair {pair_index}: loss={value}, output gradient norm={norm}")
        self.last.update(ot_pair_index=pair_index, ot_stimulus_index=pair_index % len(self.blocks),
                         ot_loss=value, ot_weighted_loss=COEFFICIENT * value, ot_grad_norm=norm,
                         ot_seconds=perf_counter() - started, ot_vb_units=mass.size(0), ot_vc_units=mass.size(1))

    def before_step(self, logs):
        """Called after normalization of usable NuCLR gradients and before AdamW."""
        step = self.trainer.train_step + 1
        self.last = dict(ot_pair_index=None, ot_stimulus_index=None, ot_loss=None,
                         ot_weighted_loss=0., ot_grad_norm=None, ot_seconds=0., grad_norm=None)
        if step % PERIOD == 0:
            # Keep ordinary dropout draws on their original RNG stream.
            pair_index = step // PERIOD - 1
            cuda = self.trainer.device.type == "cuda"
            with torch.random.fork_rng(devices=[self.trainer.device] if cuda else []):
                aux_seed = (int(self.trainer.cfg.seed) << 32) + 0x4F540000 + pair_index
                torch.random.default_generator.manual_seed(aux_seed)
                if cuda:
                    torch.cuda.manual_seed(aux_seed)
                self._add_pair(pair_index)
        self.last["total_loss"] = logs["train/loss"] + self.last["ot_weighted_loss"]
        if not math.isfinite(self.last["total_loss"]):
            raise FloatingPointError(f"Nonfinite joint loss at update {step}")
        if self.checking:
            grads = [p.grad for group in self.trainer.optimizer.param_groups
                     for p in group["params"] if p.grad is not None]
            norm = torch.nn.utils.get_total_norm(grads).item()
            if not (0 < norm < math.inf):
                raise FloatingPointError(f"Invalid combined gradient norm at update {step}: {norm}")
            self.last["grad_norm"] = norm
        for key in ("ot_loss", "ot_weighted_loss", "ot_grad_norm", "grad_norm", "total_loss"):
            if self.last[key] is not None:
                logs["train/" + key] = self.last[key]

    def on_update(self, optimizer, args, kwargs):
        """Optimizer post-hook, registered before the launcher's per-step recorder."""
        if self.checking and self.trainer.device.type == "cuda":
            torch.cuda.synchronize(self.trainer.device)
        now = perf_counter()
        elapsed = now - self.step_start
        self.step_start = now
        self.last["step_seconds"] = elapsed
        self.seconds += elapsed
        self.updates += 1
        index = self.last["ot_stimulus_index"]
        if index is not None:
            self.by_stimulus[self.blocks[index]] += 1
            for key in ("ot_loss", "ot_grad_norm", "ot_seconds"):
                self.stats[key].add(self.last[key])
        timing = "step_seconds_without_ot" if index is None else "step_seconds_with_ot"
        self.stats[timing].add(elapsed)
        if self.updates > self.warmup:
            self.stats["warm_" + timing].add(elapsed)
        self.stats["total_loss"].add(self.last["total_loss"])
        if self.last["grad_norm"] is not None:
            self.stats["grad_norm"].add(self.last["grad_norm"])

    def check_complete(self, train_step):
        if train_step != self.start_step + self.updates:
            raise RuntimeError("OT and optimizer update counts diverged")
        if self.updates == self.check_steps:
            raise OTCheckComplete

    def summary(self):
        return dict(start_step=self.start_step, train_step=self.start_step + self.updates,
                    updates=self.updates, ot_updates=sum(self.by_stimulus.values()),
                    by_stimulus=dict(self.by_stimulus), seconds=self.seconds,
                    stats={k: v.summary() for k, v in self.stats.items()})
