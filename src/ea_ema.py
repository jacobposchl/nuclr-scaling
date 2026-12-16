"""Paired EMA experiment on six-area classifiers. No teacher feedback into SGD."""

import numpy as np
import torch
from torch.nn import functional as F

CONDITIONS = ("single", "mixed", "diverse")
N_CLASS = 6
WIDTH = 64


def split_animals(mouse, y, outer, seed):
    if set(mouse[outer]) & set(mouse[~outer]):
        raise ValueError("Test animal leakage")
    eligible = [m for m in np.unique(mouse[~outer])
                if np.bincount(y[mouse == m], minlength=N_CLASS).min() >= 16]
    if len(eligible) != 43 or len(np.unique(mouse[outer])) != 8:
        raise ValueError("Unexpected VB cohort")
    perm = np.random.default_rng(seed).permutation(eligible)
    role = np.full(len(y), "excluded", dtype="<U10")
    for name, group in zip(("fit", "validation", "reference"), np.split(perm, [32, 37])):
        role[np.isin(mouse, group)] = name
    role[outer] = "test"
    return role


def batches(mouse, y, role, cfg):
    """Each 32-step round is a permutation of exactly the same 3,072 draws.

    A cube is 16 mice x 16 neurons x 6 areas. Taking rows gives one mouse
    per batch. Taking columns gives 16. Both halves have 8 neurons per area.
    """
    rng = np.random.default_rng(cfg["seed"] + 1)
    pool = [[np.flatnonzero((mouse == m) & (y == c)) for c in range(N_CLASS)]
            for m in np.unique(mouse[role == "fit"])]
    if len(pool) != 32 or min(len(ix) for row in pool for ix in row) < 16:
        raise ValueError("Need 32 complete mice")
    draws = {k: [] for k in CONDITIONS}
    rounds = cfg["rounds_per_epoch"]
    if rounds % 2:
        raise ValueError("Even round count needed to balance each mouse's mixed exposure")
    for _ in range(cfg["epochs"]):
        for _ in range(rounds // 2):
            groups = rng.permutation(32).reshape(2, 16)
            for swap in (0, 1):
                blocks = {k: [] for k in CONDITIONS}
                for group_id, group in enumerate(groups):
                    cube = np.array([[rng.choice(ix, 16, replace=False) for ix in pool[i]]
                                     for i in rng.permutation(group)]).transpose(0, 2, 1)
                    single = cube.reshape(16, 96)
                    diverse = cube.transpose(1, 0, 2).reshape(16, 96)
                    blocks["single"].append(single)
                    blocks["diverse"].append(diverse)
                    blocks["mixed"].append(single if group_id == swap else diverse)
                order = rng.permutation(32)
                for k in CONDITIONS:
                    draws[k].append(np.concatenate(blocks[k])[order])
    plan = {k: np.concatenate(v) for k, v in draws.items()}
    validate_batches(plan, mouse, y, role)
    return plan


def validate_batches(plan, mouse, y, role):
    expected = np.sort(plan["single"].reshape(-1, 32 * 96))
    for key, ix in plan.items():
        if not (role[ix] == "fit").all():
            raise ValueError("Non-training examples in batch")
        np.testing.assert_array_equal(np.sort(ix.reshape(-1, 32 * 96)), expected)
        if np.any(np.diff(np.sort(ix), axis=1) == 0):
            raise ValueError("Repeated neuron within batch")
        halves = y[ix].reshape(-1, 48)
        for c in range(N_CLASS):
            if not np.all((halves == c).sum(axis=1) == 8):
                raise ValueError("Class composition changed")
        counts = np.array([len(set(row)) for row in mouse[ix]])
        if not set(counts) <= {1, 16} or not np.all(
                (counts == 1).reshape(-1, 32).sum(1) == dict(single=32, mixed=16, diverse=0)[key]):
            raise ValueError("Animal diversity changed")


def initialize(seed):
    torch.manual_seed(seed)
    layers = [torch.nn.Linear(256, WIDTH, dtype=torch.float64),
              torch.nn.Linear(WIDTH, N_CLASS, dtype=torch.float64)]
    return torch.cat([p.detach().flatten() for layer in layers for p in layer.parameters()])


def logits(w, x):
    # Flat storage makes exact post-hoc averaging inexpensive.
    a, b, c, d = w.split([256 * WIDTH, WIDTH, WIDTH * N_CLASS, N_CLASS])
    return F.linear(F.relu(F.linear(x, a.view(WIDTH, 256), b)), c.view(N_CLASS, WIDTH), d)


def evidence(a, b):
    denom = a.dot(a) + b.dot(b)
    if not torch.isfinite(denom):
        raise FloatingPointError("Nonfinite gradients")
    if denom <= 1e-12:
        return 0.
    return float((2 * a.dot(b) / (denom + 1e-12)).clamp(0., 1.))


def step(w, x, y, lr):
    param = w.detach().requires_grad_()
    losses = F.cross_entropy(logits(param, x), y, reduction="none").view(2, -1).mean(1)
    a, = torch.autograd.grad(losses[0], param, retain_graph=True)
    b, = torch.autograd.grad(losses[1], param)
    return w - lr * (a + b) / 2, evidence(a, b), float(losses.detach().mean())


def ema_schedules(smoothed, diverse, steps, cfg):
    """Warm up by copying, then match cumulative log retention per trajectory."""
    rng = np.random.default_rng(cfg["seed"] + 3)
    n = len(smoothed)
    order = np.arange(n).reshape(-1, steps)
    for row in order[1:]:
        rng.shuffle(row)
    out = {f"fixed_{m}": np.full(n, m) for m in cfg["fixed_grid"]}
    for key, score in (("gradient", smoothed), ("diversity", diverse)):
        m = cfg["max_decay"] - (cfg["max_decay"] - cfg["min_decay"]) * score
        out[key] = m
        out[key + "_shuffled"] = m[order.ravel()]
        post = m[steps:]
        matched = post[0] if np.ptp(post) == 0 else np.exp(np.log(post).mean())
        out[key + "_matched"] = np.full(n, matched)
    for m in out.values():
        m[:steps] = 0.
    return out


def replay(history, schedules, steps):
    """Compute each endpoint from its exact EMA weights, one epoch at a time."""
    states = history[steps - 1].expand(len(schedules), -1).clone()
    for start in range(steps, len(history), steps):
        m = torch.from_numpy(np.stack([v[start:start + steps] for v in schedules.values()]))
        retention = m.flip(1).cumprod(1).flip(1)
        weights = (1 - m) * F.pad(retention[:, 1:], (0, 1), value=1.)
        states = retention[:, :1] * states + weights @ history[start:start + steps]
    if not torch.isfinite(states).all():
        raise FloatingPointError("Invalid EMA state")
    return dict(zip(schedules, states))


def panel(x, y, mouse, indices):
    """Equal mouse weights, independent of the number of cells recorded."""
    _, animal, n = np.unique(mouse[indices], return_inverse=True, return_counts=True)
    weights = torch.from_numpy(1. / (len(n) * n[animal]))
    return x[indices], y[indices], weights


def loss(w, data):
    x, y, weights = data
    return float(F.cross_entropy(logits(w, x), y, reduction="none") @ weights)


def trajectory(x, y, mouse, ix, reference, cfg):
    steps = cfg["rounds_per_epoch"] * 32
    w = initialize(cfg["seed"])
    teacher = w
    history = torch.empty((len(ix), len(w)), dtype=w.dtype)
    rng = np.random.default_rng(cfg["seed"] + 2)
    # Diagnostic times are independent of score, diversity and outcomes.
    probes = set(8 * np.arange(len(ix) // 8) + rng.integers(8, size=len(ix) // 8))
    log = []
    for i, batch in enumerate(ix):
        prev = w
        w, raw, train_loss = step(w, x[batch], y[batch], cfg["learning_rate"])
        history[i] = w
        rho = cfg["evidence_decay"]
        smooth = raw if not i else rho * smooth + (1 - rho) * raw
        row = dict(step=i + 1, epoch=i // steps + 1, animals=len(set(mouse[batch])),
                   train_ce=train_loss, evidence=raw, smoothed=smooth)
        if i >= steps and i in probes:
            # Common pre-update teacher avoids confounding with the controller's past.
            fast = teacher.lerp(w, 1 - cfg["min_decay"])
            slow = teacher.lerp(w, 1 - cfg["max_decay"])
            row.update(student_gain=loss(prev, reference) - loss(w, reference),
                       fast_gain=loss(slow, reference) - loss(fast, reference))
        teacher = w if i < steps else teacher.lerp(w, 1 - cfg["reference_decay"])
        log.append(row)
    schedules = ema_schedules(np.array([r["smoothed"] for r in log]),
                              np.array([r["animals"] == 16 for r in log]), steps, cfg)
    states = replay(history, schedules, steps)
    torch.testing.assert_close(states[f"fixed_{cfg['reference_decay']}"], teacher,
                               atol=1e-12, rtol=1e-12)
    for i, row in enumerate(log):
        row.update({k: float(m[i]) for k, m in schedules.items() if not k.startswith("fixed_")})
    return {"student": w, **states}, log
