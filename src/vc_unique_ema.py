"""Distinct-trial sampling and post-update weight averaging for raw VC spikes."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters

REGIMES = ("constant", "random", "blocked")
PERIOD = 224
HIGH = 96


def expand(ix):
    """Exactly 80 slots. All selected distinct trials have the same multiplicity."""
    return np.tile(ix, (1, 80 // ix.shape[1]))


def schedules(y, train, cfg):
    """Each 32-per-class pool contributes 7 distinct draws and 14 slots per trial.

    Constant: 7 passes in groups of 40. Variable: 6 passes of 80 and 1 of 10.
    Only the order differs between the variable trajectories.
    """
    rng = np.random.default_rng(cfg["seed"])
    strata = [train[y[train] == k] for k in range(5)]
    if min(map(len, strata)) < 32:
        raise ValueError("Need 32 distinct training trials per frequency")
    warm = np.array([np.concatenate([rng.choice(s, 8, replace=False) for s in strata])
                     for _ in range(cfg["warmup"])])
    plan = {r: [expand(warm)] for r in REGIMES}
    for _ in range(cfg["cycles"]):
        bins = {k: [] for k in (10, 40, 80)}
        for _ in range(8):
            pool = [rng.choice(s, 32, replace=False) for s in strata]
            for size, passes in ((10, 1), (40, 7), (80, 6)):
                for _ in range(passes):
                    batch = np.column_stack([rng.permutation(p) for p in pool]).reshape(-1, size)
                    bins[size].append(expand(batch))
        stack = {k: rng.permutation(np.concatenate(v)) for k, v in bins.items()}
        blocked = np.concatenate([stack[80], stack[10]])
        plan["blocked"].append(blocked)
        plan["random"].append(rng.permutation(blocked))
        plan["constant"].append(stack[40])
    plan = {r: np.concatenate(parts) for r, parts in plan.items()}
    validate(plan, y, train, cfg)
    return plan


def validate(plan, y, train, cfg):
    warm = cfg["warmup"]
    for regime, ids in plan.items():
        if ids.shape != (warm + PERIOD * cfg["cycles"], 80) or not np.isin(ids, train).all():
            raise ValueError("Invalid training schedule")
        np.testing.assert_array_equal(ids[:warm], plan["constant"][:warm])
        for c in range(5):
            if not np.all((y[ids] == c).sum(1) == 16):
                raise ValueError("Unbalanced frequencies")
        for i in range(warm, len(ids), PERIOD):
            cycle = ids[i:i+PERIOD]
            baseline = plan["constant"][i:i+PERIOD]
            np.testing.assert_array_equal(np.sort(cycle.ravel()), np.sort(baseline.ravel()))
            unique = [np.unique(row, return_counts=True) for row in cycle]
            n = np.array([len(idx) for idx, _ in unique])
            if any(count.min() != count.max() for _, count in unique):
                raise ValueError("Unequal sample weights")
            expected = np.full(PERIOD, 40) if regime == "constant" else np.repeat([80, 10], [HIGH, PERIOD-HIGH])
            np.testing.assert_array_equal(np.sort(n) if regime == "random" else n,
                                          np.sort(expected) if regime == "random" else expected)
            np.testing.assert_array_equal(np.sort(np.concatenate([idx for idx, _ in unique])),
                                          np.sort(baseline[:, :40].ravel()))
            if regime == "random":
                if sorted(map(tuple, cycle)) != sorted(map(tuple, plan["blocked"][i:i+PERIOD])):
                    raise ValueError("Variable schedules have different batches")


def decays(n, cfg):
    start = cfg["warmup"]
    rng = np.random.default_rng(cfg["seed"] + 1)
    out = {f"fixed_{v}": np.full(len(n), v) for v in cfg["fixed_grid"]}
    out["adaptive"] = cfg["base"] ** (n / 80.)
    out["matched"] = np.full(len(n), cfg["base"] ** 0.5)
    out["shuffled"] = out["adaptive"].copy()
    # Reverse the evidence ranking and preserve the log-retention budget.
    reverse = 90. - n.astype(float)
    for i in range(start, len(n), PERIOD):
        rng.shuffle(out["shuffled"][i:i+PERIOD])
        block = reverse[i:i+PERIOD]
        block *= 40. / block.mean()
    out["inverted"] = cfg["base"] ** (reverse / 80.)
    for values in out.values():
        values[:start] = 0.
    for key in ("adaptive", "shuffled", "inverted"):
        np.testing.assert_allclose(np.log(out[key][start:]).reshape(-1, PERIOD).sum(1),
                                   PERIOD * np.log(out["matched"][-1]), atol=1e-12)
    return out


def classifier(channels):
    # No dropout, batch statistics, or stateful normalization. Repetition gives
    # exactly equal weights to all unique presentations in the mean objective.
    return nn.Sequential(nn.Conv1d(channels, 16, 1), nn.ReLU(),
                         nn.Conv1d(16, 24, 9, padding=4), nn.ReLU(), nn.AvgPool1d(2),
                         nn.Conv1d(24, 24, 7, padding=3), nn.ReLU(),
                         nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Linear(96, 5))


def evaluate(logits, y):
    ce = float(F.cross_entropy(logits.double(), y))
    ok = (logits.argmax(1) == y).double()
    ba = float(torch.stack([ok[y == k].mean() for k in range(5)]).mean())
    if not np.isfinite([ce, ba]).all():
        raise ValueError("Invalid loss or incomplete evaluation labels")
    return ce, ba


@torch.no_grad()
def predict(network, state, x):
    vector_to_parameters(state.float(), network.parameters())
    return network(x)


def train(x, y, valid, batches, cfg):
    """One student, all EMA rules and validation forks share this trajectory."""
    torch.manual_seed(cfg["seed"])
    model = classifier(x.shape[1])
    evaluator = classifier(x.shape[1]).eval()
    params = list(model.parameters())
    n = np.array([len(np.unique(row)) for row in batches])
    rules = decays(n, cfg)
    names = list(rules)
    m = torch.from_numpy(np.stack(list(rules.values()), axis=1))
    weights = torch.zeros((len(names), sum(p.numel() for p in params)), dtype=torch.float64)
    match = names.index("matched")
    rng = np.random.default_rng(cfg["seed"] + 2)
    warm = cfg["warmup"]
    probes = set(warm + 8*np.arange((len(n)-warm)//8) + rng.integers(8, size=(len(n)-warm)//8))
    vx, vy = x[valid], y[valid]
    steps, checkpoints = [], {}
    for i, idx in enumerate(batches):
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x[idx]), y[idx])
        loss.backward()
        norm = nn.utils.clip_grad_norm_(params, cfg["grad_clip"], error_if_nonfinite=True)
        with torch.no_grad():
            for p in params:
                p.add_(p.grad, alpha=-cfg["lr"])
            w = parameters_to_vector(params).double()
            row = dict(step=i+1, unique=int(n[i]), train_ce=float(loss), grad_norm=float(norm),
                       adaptive=rules["adaptive"][i], shuffled=rules["shuffled"][i],
                       inverted=rules["inverted"][i])
            if i in probes:
                # Same teacher before the step and same student after it for every m.
                values = [evaluate(predict(evaluator, weights[match].lerp(w, 1-beta), vx), vy)[0]
                          for beta in cfg["fork_grid"]]
                row.update({f"val_{b}": v for b, v in zip(cfg["fork_grid"], values)})
                row.update(fast_gain=values[-1]-values[0], preferred=cfg["fork_grid"][np.argmin(values)])
            weights.lerp_(w[None], 1. - m[i, :, None])
            steps.append(row)
            t = i+1-warm
            if t > (cfg["cycles"]-4)*PERIOD and t % PERIOD in (HIGH, 0) and t > 0:
                checkpoints[i+1] = dict(student=w, **{k: weights[j].clone() for j, k in enumerate(names)})
    if np.ptp(n) == 0:
        for k in ("adaptive", "shuffled", "inverted"):
            torch.testing.assert_close(checkpoints[len(n)][k], weights[match], rtol=1e-12, atol=1e-12)
    return steps, checkpoints
