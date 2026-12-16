"""Run the paired, single-seed visual-area EMA pilot as a local analysis artifact."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from scripts.compare_e10_visual_regions import read_dataset
from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json
from src.ea_ema import batches, logits, loss, panel, split_animals, trajectory


def table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def inputs(store, cfg):
    features = {}
    signatures = {}
    for epoch, entry in cfg["collections"].items():
        recipe = store.read("collections", entry["id"], verify=True)["recipe"]
        if recipe["checkpoint_id"] != entry["checkpoint_id"]:
            raise ValueError("Checkpoint mismatch")
        rows, x, windows, _ = read_dataset(store, dict(recipe=recipe, collection_id=entry["id"]),
                                            "allen_visual_behavior")
        signatures[epoch] = dict(metadata=digest(rows), windows=digest(windows))
        ids = [i for i, r in enumerate(rows)
               if r["brain_region"] in cfg["regions"] and r["firing_rate_hz"] > 0]
        features[epoch] = torch.tensor(x[ids], dtype=torch.float64)
    if len({digest(sig) for sig in signatures.values()}) != 1:
        raise ValueError("Unequal units or windows")
    cohort = [{k: rows[i][k] for k in ("unit_uid", "session_uid", "subject_uid", "brain_region", "split")}
              for i in ids]
    mouse = np.array([r["subject_uid"] for r in cohort])
    y = np.array([cfg["regions"].index(r["brain_region"]) for r in cohort])
    outer = np.array([r["split"] == "eval" for r in cohort])
    if (set(r["split"] for r in cohort) != {"pretrain", "eval"}
            or len(cohort) != 28787 or outer.sum() != 4525 or len(set(mouse)) != 54):
        raise ValueError("Unexpected six-area cohort")
    role = split_animals(mouse, y, outer, cfg["seed"])
    for i, row in enumerate(cohort):
        row.update(index=i, role=role[i])
    return features, cohort, mouse, y, role, signatures


def scores(z, truth, mice):
    ce = F.cross_entropy(z, truth, reduction="none").numpy()
    ok = (z.argmax(1) == truth).numpy()
    labels = truth.numpy()
    rows = []
    for m in np.unique(mice):
        mask = mice == m
        acc = [ok[mask & (labels == c)].mean() for c in range(6)]
        rows.append(dict(mouse=m, ce=ce[mask].mean(), ba=np.mean(acc)))
    return rows


def diagnostics(log, tag):
    """Adjust for training progress by centering within diagnostic epoch."""
    rows = [r for r in log if "fast_gain" in r]
    result = []
    for animals in (1, 16):
        subset = [r for r in rows if r["animals"] == animals]
        if subset:
            result.append(dict(**tag, animals=animals, n=len(subset), **{
                k: np.mean([r[k] for r in subset])
                for k in ("evidence", "smoothed", "student_gain", "fast_gain", "gradient")}))
    corr = []
    def residual(k):
        v = np.array([r[k] for r in rows], dtype=float)
        for e in set(r["epoch"] for r in rows):
            mask = np.array([r["epoch"] == e for r in rows])
            v[mask] -= v[mask].mean()
        return v
    for predictor in ("animals", "evidence", "smoothed"):
        a = residual(predictor)
        if np.ptp(a) == 0:
            continue
        for target in ("student_gain", "fast_gain"):
            b = residual(target)
            corr.append(dict(**tag, predictor=predictor, outcome=target,
                             within_epoch_r=np.corrcoef(a, b)[0, 1], n=len(a)))
    return result, corr


def run(store, cfg, folder):
    features, cohort, mouse, y, role, signatures = inputs(store, cfg)
    table(folder / "cohort.csv", cohort)
    plan = batches(mouse, y, role, cfg)
    np.savez_compressed(folder / "batches.npz", **plan)
    fit, val, ref, test = [np.flatnonzero(role == k) for k in ("fit", "validation", "reference", "test")]
    write_json(folder / "audit.json", dict(
        animals={r: sorted(set(mouse[role == r])) for r in np.unique(role)},
        units={r: int(sum(role == r)) for r in np.unique(role)}, signatures=signatures,
        matched_draws_per_round=3072, labels_per_half=[8] * 6, steps=len(plan["mixed"])))
    target = torch.from_numpy(y).long()
    records, per_mouse, differences, probes, correlations = [], [], [], [], []
    draws = np.random.default_rng(cfg["seed"] + 4).integers(8, size=(10000, 8))
    for epoch, raw in features.items():
        center = raw[fit].mean(0)
        scale = raw[fit].std(0, unbiased=False).clamp_min(1e-8)
        x = (raw - center) / scale
        validation = panel(x, target, mouse, val)
        reference = panel(x, target, mouse, ref)
        np.savez(folder / f"{epoch}_normalization.npz", mean=center.numpy(), std=scale.numpy())
        for condition, ix in plan.items():
            tag = dict(checkpoint=epoch, condition=condition)
            out = folder / epoch / condition
            out.mkdir(parents=True)
            states, log = trajectory(x, target, mouse, ix, reference, cfg)
            table(out / "steps.csv", log)
            diag, corr = diagnostics(log, tag)
            probes.extend(diag)
            correlations.extend(corr)
            values = {k: loss(w, validation) for k, w in states.items()}
            best = min((k for k in states if k.startswith("fixed_")), key=values.get)
            if condition != "mixed":
                expected = cfg["min_decay"] if condition == "diverse" else cfg["max_decay"]
                for k in ("diversity", "diversity_matched", "diversity_shuffled"):
                    torch.testing.assert_close(states[k], states[f"fixed_{expected}"], atol=1e-12, rtol=1e-12)
            np.savez_compressed(out / "parameters.npz", **{k: w.numpy() for k, w in states.items()})
            pred = {k: logits(w, x[test]) for k, w in states.items()}
            np.savez_compressed(out / "test_logits.npz", index=test, y=y[test],
                                **{k: z.numpy() for k, z in pred.items()})
            metrics = {}
            for k, z in pred.items():
                detail = scores(z, target[test], mouse[test])
                per_mouse.extend(dict(**tag, method=k, **r) for r in detail)
                a = np.array([[r["ce"], r["ba"]] for r in detail])
                if not np.isfinite(a).all() or not np.isfinite(values[k]):
                    raise FloatingPointError("Invalid metrics")
                metrics[k] = a
                records.append(dict(**tag, method=k, validation_ce=values[k], fixed_choice=best,
                                    test_ce=a[:, 0].mean(), test_ba=a[:, 1].mean()))
            for k in ("gradient", "diversity"):
                for control in [k + "_matched", k + "_shuffled", best, "student"]:
                    # Positive gain always favors adaptive EMA.
                    delta = (metrics[k] - metrics[control]) * np.array([-1., 1.])
                    low, high = np.quantile(delta[draws].mean(axis=1), [.025, .975], axis=0)
                    differences.append(dict(**tag, method=k, control=control,
                        ce_gain=delta[:, 0].mean(), ce_low=low[0], ce_high=high[0],
                        ce_wins=int((delta[:, 0] > 1e-12).sum()), ba_gain=delta[:, 1].mean(),
                        ba_low=low[1], ba_high=high[1]))
            print(epoch, condition, "fixed choice", best, "CE", {
                k: round(metrics[k][:, 0].mean(), 6) for k in ("student", best, "gradient", "diversity")
            }, flush=True)
    for name, rows in (("metrics", records), ("per_mouse", per_mouse), ("paired", differences),
                       ("diagnostics", probes), ("correlations", correlations)):
        table(folder / f"{name}.csv", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    store = ArtifactStore(args.store)
    args.work.mkdir(parents=True, exist_ok=True)
    recipe = dict(operation="vb_evidence_adaptive_ema_v1", config=cfg,
                  implementation=implementation_stamp(), script_sha256=file_digest(__file__),
                  git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    write_json(args.work / "resolved.json", recipe)
    parents = [dict(kind="collections", id=e["id"]) for e in cfg["collections"].values()]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with store.build("analyses", recipe, "VB six-area evidence-adaptive EMA", parents) as (stage, aid):
        if stage is not None:
            with threadpool_limits(limits=1):
                run(store, cfg, stage)
            shutil.copy2(__file__, stage / "runner.py")
            shutil.copy2("src/ea_ema.py", stage / "ea_ema.py")
    store.read("analyses", aid, verify=True)
    dest = store.path("analyses", aid)
    write_json(args.work / "result.json", dict(analysis_id=aid, path=str(dest), verified=True))
    print("Verified", dest, flush=True)


if __name__ == "__main__":
    main()
