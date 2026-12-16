"""Counterbalanced history probes for raw Visual Coding spike classifiers."""
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_, parameters_to_vector, vector_to_parameters

from src.vc_unique_ema import classifier, evaluate, predict

HISTORY = 16
ORDERS = ("alternating", "blocked")
ENDS = ("B", "A")


def order_indices():
    """The same A and B batches appear in the same within-group order in all arms."""
    a = np.arange(HISTORY)
    b = a + HISTORY
    return np.array([[np.column_stack([first, last]).ravel(), np.r_[first, last]]
                     for first, last in ((a, b), (b, a))])


def coverage(cells):
    """One minus total variation from the uniform 5 by 8 stimulus target."""
    counts = np.bincount(cells.ravel(), minlength=40)
    return 1. - .5 * np.abs(counts / counts.sum() - 1/40).sum()


def schedules(y, angles, fit, cfg):
    if not np.isin(angles[fit], np.arange(8)*45).all():
        raise ValueError("Expected eight grating directions in degrees")
    cells = np.full(len(y), -1, dtype=int)
    cells[fit] = 8*y[fit] + (angles[fit] / 45).astype(int)
    pools = [fit[cells[fit] == i] for i in range(40)]
    if min(map(len, pools)) < 4:
        raise ValueError("Need four training trials per frequency and direction")
    anchors = cfg["warmup"] + cfg["anchor_interval"] * np.arange(cfg["num_anchors"])
    if anchors[0] < 1 or np.any(np.diff(anchors) <= 0):
        raise ValueError("Invalid anchor schedule")
    ref_rng, fork_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(cfg["seed"]).spawn(2)]

    def draw(rng, groups, n):
        # Choose distinct trials in each cell independently at each step.
        draws = [rng.random((n, len(pool))).argsort(axis=1)[:, :80//len(groups)]
                 for pool in groups]
        return np.column_stack([pool[d] for pool, d in zip(groups, draws)])

    ref = draw(ref_rng, pools, anchors[-1])
    banks = np.stack([draw(fork_rng, pools[g::2], len(anchors)*HISTORY)
                      .reshape(len(anchors), HISTORY, 80) for g in (0, 1)], axis=1)
    banks = banks.reshape(len(anchors), 2*HISTORY, 80)
    orders = order_indices()
    for ids in (ref, banks.reshape(-1, 80)):
        if not np.isin(ids, fit).all() or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any():
            raise ValueError("Repeated or non-training trial in a batch")
        if not all(np.all((y[ids] == k).sum(1) == 16) for k in range(5)):
            raise ValueError("Unbalanced frequencies")
    np.testing.assert_array_equal(cells[ref], np.tile(np.repeat(np.arange(40), 2), (len(ref), 1)))
    for g in (0, 1):
        group = cells[banks[:, g*HISTORY:(g+1)*HISTORY]]
        if not (group == np.repeat(np.arange(g, 40, 2), 4)).all():
            raise ValueError("Incorrect direction composition")
    for pair in orders:
        for order in pair:
            np.testing.assert_array_equal(np.sort(order), np.arange(2*HISTORY))
        np.testing.assert_array_equal(banks[:, pair[0, -1]], banks[:, pair[1, -1]])
        for bank in banks:
            scores = [coverage(cells[bank[order[-HISTORY:]]]) for order in pair]
            np.testing.assert_allclose(scores, [1., .5], atol=1e-12)
    return dict(anchors=anchors, ref=ref, banks=banks, orders=orders, cells=cells)


def step(model, x, y, idx, cfg):
    model.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x[idx]), y[idx])
    loss.backward()
    clip_grad_norm_(model.parameters(), cfg["grad_clip"], error_if_nonfinite=True)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(p.grad, alpha=-cfg["lr"])


def fork(model, start, x, y, batches, cfg):
    # Restore an independent copy for plain SGD. No momentum or normalization state.
    vector_to_parameters(start.clone(), model.parameters())
    for batch in batches:
        step(model, x, y, batch, cfg)
    return parameters_to_vector(model.parameters()).detach().double()


def run_session(x, labels, fit, valid, angles, cfg):
    """Each branch runs from a common student. Only the reference path advances."""
    if np.intersect1d(fit, valid).size:
        raise ValueError("Training/validation overlap")
    plan = schedules(labels, angles, fit, cfg)
    grid = np.array(cfg["probe_grid"])
    if grid.size < 2 or not (np.diff(grid) < 0).all() or not (0 < grid[-1] < grid[0] < 1):
        raise ValueError("Expected decreasing teacher retentions between 0 and 1")
    torch.manual_seed(cfg["seed"])
    reference, branch, scorer = (classifier(x.shape[1]) for _ in range(3))
    scorer.eval()
    y = torch.as_tensor(labels, dtype=torch.long)
    vx, vy = x[valid], y[valid]
    rows, pairs, predictions = [], [], []
    last = 0
    teacher = None
    for t, bank in zip(plan["anchors"], plan["banks"]):
        for i in range(last, t):
            step(reference, x, y, plan["ref"][i], cfg)
            w = parameters_to_vector(reference.parameters()).detach().double()
            if i < cfg["warmup"]:
                teacher = w
            else:
                teacher.lerp_(w, 1-cfg["reference_m"])
        last = int(t)
        start = parameters_to_vector(reference.parameters()).detach()
        base = predict(scorer, teacher, vx)
        base_ce = evaluate(base, vy)[0]
        for end, pair in zip(ENDS, plan["orders"]):
            results = {}
            for name, order in zip(ORDERS, pair):
                batches = bank[order]
                evidence = coverage(plan["cells"][batches[-HISTORY:]])
                state = fork(branch, start, x, y, batches, cfg)
                # Each candidate is a single interpolation from the frozen anchor.
                probes = [predict(scorer, teacher.lerp(state, 1-float(m)), vx) for m in grid]
                student = predict(scorer, state, vx)
                predictions.append(torch.stack([base, *probes, student]).numpy())
                ce = [evaluate(z, vy)[0] for z in probes]
                row = dict(anchor=t, end=end, history=name, evidence=evidence,
                           recent_unique=len(np.unique(batches[-HISTORY:])),
                           distance=float(torch.linalg.vector_norm(state-teacher)),
                           teacher_ce=base_ce, student_ce=evaluate(student, vy)[0],
                           **{f"ce_{m}": v for m, v in zip(grid, ce)},
                           best_m=grid[np.argmin(ce)], fast_gain=ce[0]-ce[-1],
                           fast_vs_freeze=base_ce-ce[-1])
                rows.append(row)
                results[name] = row
            a, b = (results[k] for k in ORDERS)
            pairs.append(dict(anchor=t, end=end, alternating_gain=a["fast_gain"],
                              blocked_gain=b["fast_gain"], interaction=a["fast_gain"]-b["fast_gain"],
                              student_advantage=b["student_ce"]-a["student_ce"],
                              fast_advantage=b[f"ce_{grid[-1]}"]-a[f"ce_{grid[-1]}"]))
        torch.testing.assert_close(parameters_to_vector(reference.parameters()), start, rtol=0, atol=0)
    return rows, pairs, dict(**plan, logits=np.stack(predictions), truth=labels[valid],
                             retentions=np.r_[1., grid, 0.])
