"""Compare 1- and 16-mouse gradient estimates at the frozen VB pilot students."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import torch
from torch.nn import functional as F

from src.ea_ema import N_CLASS, evidence, logits, panel

PILOT = "73530597d6e82643ddeef4ec2ee3ad9f32256362b4a2891184f872ed8f1523d6"
BLOCKS = 128


def matched_draws(mouse, labels, fit, seed, blocks):
    """Within an independent block, transpose each 16 x 16 x 6 cube of cells."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 96, 16]))
    pool = [[fit[(mouse[fit] == m) & (labels[fit] == c)] for c in range(N_CLASS)]
            for m in np.unique(mouse[fit])]
    if len(pool) != 32 or min(len(cell) for row in pool for cell in row) < 16:
        raise ValueError("Expected 32 eligible fitting mice")
    plan = {k: np.empty((blocks, 32, 96), dtype=np.int64) for k in (1, 16)}
    for b in range(blocks):
        cube = np.array([[rng.choice(cell, 16, replace=False) for cell in pool[i]]
                         for i in rng.permutation(32)]).reshape(2, 16, 6, 16).transpose(0, 1, 3, 2)
        plan[1][b] = cube.reshape(32, 96)
        plan[16][b] = cube.transpose(0, 2, 1, 3).reshape(32, 96)
        np.testing.assert_array_equal(np.sort(plan[1][b].ravel()), np.sort(plan[16][b].ravel()))
        if np.unique(plan[1][b]).size != 3072:
            raise ValueError("Unexpected repeated cell in matched block")
    return plan


def gradient(w, x, y, weights=None):
    p = w.detach().requires_grad_()
    ce = F.cross_entropy(logits(p, x), y, reduction="none")
    g, = torch.autograd.grad(ce.mean() if weights is None else ce @ weights, p)
    return g


def balanced_weights(mouse, labels):
    """Equal mass per animal and per class within each animal."""
    _, a = np.unique(mouse, return_inverse=True)
    groups = N_CLASS * a + labels
    counts = np.bincount(groups, minlength=N_CLASS * (a.max() + 1))
    if not counts.min():
        raise ValueError("A mouse lacks a class")
    return torch.from_numpy(1. / (len(counts) * counts[groups]))


def population(w, x, y, mouse):
    """Exact mean and finite-population variance components for both designs."""
    centers, sizes, scatter = [], [], []
    for m in np.unique(mouse):
        means = []
        for c in range(N_CLASS):
            ix = np.flatnonzero((mouse == m) & (y.numpy() == c))
            if len(ix) < 16:
                raise ValueError("Not enough cells for sampling without replacement")
            g = torch.stack([gradient(w, x[i:i+1], y[i:i+1]) for i in ix])
            center = g.mean(0)
            means.append(center)
            sizes.append(len(ix))
            scatter.append(float((g - center).square().sum() / (len(ix) - 1)))
        centers.append(torch.stack(means).mean(0))
    centers = torch.stack(centers)
    mu = centers.mean(0)
    torch.testing.assert_close(mu, gradient(w, x, y, balanced_weights(mouse, y.numpy())),
                               rtol=1e-10, atol=1e-12)
    return mu, variance_parts(centers, np.array(sizes), np.array(scatter))


def variance_parts(centers, sizes, scatter):
    # Trace of covariance of the stratified mean. Sampling without replacement
    # occurs twice, first for mice and then within each mouse-area stratum.
    m = len(centers)
    between = float(centers.var(0, unbiased=True).sum())
    parts = {}
    for k in (1, 16):
        q = 16 // k
        animal = (1 / k - 1 / m) * between
        cell = np.mean((1 / q - 1 / sizes) * scatter) / (k * N_CLASS)
        parts[k] = (animal, float(cell))
    return parts


def measure(w, x, y, indices, targets):
    """Both halves at identical weights. No optimizer or momentum terms."""
    rows = []
    total = torch.zeros_like(w)
    for batch in indices:
        a, b = (gradient(w, x[half], y[half]) for half in np.split(batch, 2))
        g = (a + b) / 2
        total += g
        norm = float(g.norm())
        if norm == 0:
            raise ValueError("Undefined direction for a zero batch gradient")
        row = dict(norm=norm, agreement=evidence(a, b))
        for name, target in targets.items():
            row[name + "_cos"] = float(g.dot(target) / (norm * target.norm()))
            row[name + "_sqerr"] = float((g - target).square().sum())
        rows.append(row)
    return rows, total / len(indices)


def summarize(epoch, records, targets, parts):
    summary = []
    for name, target in targets.items():
        bias2 = float((targets["fit"] - target).square().sum())
        for k in (1, 16):
            subset = [r for r in records if r["mice"] == k]
            def col(key):
                return np.array([r[key] for r in subset])
            cos = col(name + "_cos")
            sq = col(name + "_sqerr")
            animal, cell = parts[k]
            norm = float(target.norm())
            mse = animal + cell + bias2
            summary.append(dict(checkpoint=epoch, target=name, mice=k, n=len(subset),
                target_norm=norm, mean_batch_norm=col("norm").mean(), mean_cos=cos.mean(),
                median_cos=np.median(cos), positive_cos=np.mean(cos > 0),
                mean_agreement=col("agreement").mean(),
                agreement_cos_r=np.corrcoef(col("agreement"), cos)[0, 1],
                between_mse=animal, within_mse=cell, bias_squared=bias2,
                rms_error=np.sqrt(mse), relative_rms=np.sqrt(mse)/norm,
                sampled_relative_rms=np.sqrt(sq.mean())/norm,
                population_cos=float(target.dot(targets["fit"]) / (norm * targets["fit"].norm()))))
    return summary


def run(folder, store, parent, cfg):
    from scripts.analyze_vb_ea_ema import inputs, table
    features, cohort, mouse, labels, role, signatures = inputs(store, cfg)
    audit = json.loads((parent / "audit.json").read_text())
    if signatures != audit["signatures"] or audit["steps"] != 3840:
        raise ValueError("Pilot inputs changed")
    with (parent / "cohort.csv").open() as f:
        original = list(csv.DictReader(f))
    if original != [{key: str(value) for key, value in row.items()} for row in cohort]:
        raise ValueError("Unexpected unit or role change")
    fit, ref = [np.flatnonzero(role == r) for r in ("fit", "reference")]
    plan = matched_draws(mouse, labels, fit, cfg["seed"], BLOCKS)
    np.savez_compressed(folder / "draws.npz", **{str(k): v for k, v in plan.items()})
    y = torch.from_numpy(labels).long()
    summary, contrasts = [], []
    for epoch, raw in features.items():
        with np.load(parent / f"{epoch}_normalization.npz") as norm:
            x = (raw - torch.from_numpy(norm["mean"])) / torch.from_numpy(norm["std"])
        with np.load(parent / epoch / "mixed" / "parameters.npz") as saved:
            w = torch.from_numpy(saved["student"])
        frozen = w.clone()
        mu, parts = population(w, x[fit], y[fit], mouse[fit])
        targets = dict(fit=mu, reference=gradient(w, *panel(x, y, mouse, ref)),
                       reference_balanced=gradient(w, x[ref], y[ref], balanced_weights(mouse[ref], labels[ref])))
        np.savez(folder / f"{epoch}_targets.npz", **{k: v.numpy() for k, v in targets.items()})
        records = []
        for block in range(BLOCKS):
            means = {}
            for k in plan:
                rows, means[k] = measure(w, x, y, plan[k][block], targets)
                records.extend(dict(block=block, mice=k, batch=i, **r) for i, r in enumerate(rows))
            torch.testing.assert_close(means[1], means[16], rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(w, frozen, rtol=0, atol=0)
        table(folder / f"{epoch}_batches.csv", records)
        results = summarize(epoch, records, targets, parts)
        summary.extend(results)
        for single, many in zip(results[::2], results[1::2]):
            name = single["target"]
            # Monte Carlo error for the paired difference, conditional on the fixed cohort.
            def blocks(k):
                return np.array([r[name + "_cos"] for r in records if r["mice"] == k]).reshape(BLOCKS, 32)
            change = (blocks(16) - blocks(1)).mean(1)
            contrasts.append(dict(checkpoint=epoch, target=name, delta_cos=change.mean(),
                paired_mc_se=change.std(ddof=1)/np.sqrt(BLOCKS),
                rms_reduction=1-many["relative_rms"]/single["relative_rms"]))
        print(epoch, "checked all paired blocks at fixed weights", flush=True)
    if not all(np.isfinite(v) for row in summary + contrasts for v in row.values() if not isinstance(v, str)):
        raise ValueError("Nonfinite results")
    table(folder / "summary.csv", summary)
    table(folder / "contrasts.csv", contrasts)


def main():
    from threadpoolctl import threadpool_limits
    from src.artifacts.store import ArtifactStore, implementation_stamp, file_digest, write_json
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    args = p.parse_args()
    store = ArtifactStore(args.store)
    cfg = store.read("analyses", PILOT, verify=True)["recipe"]["config"]
    parent = store.path("analyses", PILOT)
    recipe = dict(operation="vb_fixed_gradient_fidelity_v1", pilot=PILOT, state="mixed/student/3840",
                  blocks=BLOCKS, draw_seed=[cfg["seed"], 96, 16], config=cfg,
                  implementation=implementation_stamp(), script_sha256=file_digest(__file__),
                  git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    args.work.mkdir(exist_ok=True, parents=True)
    write_json(args.work / "resolved.json", recipe)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with store.build("analyses", recipe, "VB fixed-state gradient fidelity",
                     [dict(kind="analyses", id=PILOT)]) as (stage, aid):
        if stage is not None:
            with threadpool_limits(limits=1):
                run(stage, store, parent, cfg)
            shutil.copy2(__file__, stage / "runner.py")
    store.read("analyses", aid, verify=True)
    dest = store.path("analyses", aid)
    write_json(args.work / "result.json", dict(analysis_id=aid, path=str(dest), verified=True))
    print("Verified", dest, flush=True)


if __name__ == "__main__":
    main()
