"""Compare source-only calibration and limited target labels for the seed-42 VIS5 probes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts import evaluate_steinmetz_grid as grid
from scripts import evaluate_steinmetz_matrix_grid as matrix
from scripts import evaluate_steinmetz_source_transfer as transfer
from scripts.evaluate_steinmetz_regions import VIS, leave_mouse_out
from scripts.transfer_steinmetz_vis import check


GRID_JOB = "94137de53a754d90a1c1e6baa835106a"
E41_JOB = "ad760995e6e243069e721185719b291b"
GRID_SHA = "1f9178f5d5ce74bb724f02edbf9e3075fe5b5c956bcff8b4ee88c655cc39475e"
E41_SHA = "dd3d617b13909255af007a0c1d97754be82ca4dee570d5f483523da7e74c4987"
E41_PRED = "378e89c5f2233cc82c5de4279e47c084d560143b1fc6bd8ecf94de190f23c1f8"
SETTING = (0.03, "equal_dataset_class")
BUDGETS = (1, 5, 10, 25, 100)
REPEATS = 20
SEED = 281
METRICS = ("macro_f1", "macro_auroc_ovr", "within_mouse_macro_auroc_ovr", "balanced_accuracy", "log_loss")
PG_TOL = 1e-6


def weights(datasets, labels):
    """Each observed dataset and area combination has the same total weight."""
    names = np.unique(datasets)
    check(set(names) <= set(grid.SINGLES) and len(names) in (2, 3) and set(labels) == set(VIS),
          "Unexpected source labels")
    cells = len(VIS) * np.searchsorted(names, datasets) + np.searchsorted(VIS, labels)
    count = np.bincount(cells, minlength=len(names) * len(VIS))
    check(count.min() > 0, "Missing source dataset/area cell")
    return len(labels) / (len(count) * count[cells])


def probe(x, labels, datasets, query):
    scaler = StandardScaler()
    train = scaler.fit_transform(x.astype(np.float64))
    classifier = LogisticRegression(C=SETTING[0], solver="newton-cg", max_iter=1000)
    classifier.fit(train, labels, sample_weight=weights(datasets, labels))
    check(scaler.n_samples_seen_ == len(labels) and tuple(classifier.classes_) == VIS
          and classifier.n_iter_.max() < classifier.max_iter, "Invalid classifier fit")
    result = classifier.decision_function(scaler.transform(query.astype(np.float64)))
    check(np.isfinite(result).all(), "Nonfinite probe logits")
    return result, int(classifier.n_iter_.max())


def source_predictions(batches, query, workers):
    """Independent training-only scalers for three held-out sources and the full fit."""
    x = np.concatenate([batches[d][0] for d in grid.SINGLES])
    y = np.concatenate([batches[d][1] for d in grid.SINGLES])
    ds = np.concatenate([np.repeat(d, len(batches[d][1])) for d in grid.SINGLES])
    check(len(y) == matrix.N_TRAIN, "Unexpected source population")
    w, _ = grid.training_weights(ds, y)
    np.testing.assert_array_equal(w, weights(ds, y))
    oof = np.full((len(y), len(VIS)), np.nan)
    steps = {}
    with warnings.catch_warnings(), ThreadPoolExecutor(max_workers=min(workers, 4)) as pool:
        warnings.simplefilter("error", ConvergenceWarning)
        pooled = pool.submit(probe, x, y, ds, query)
        folds = {}
        for d in grid.SINGLES:
            keep = ds != d
            folds[d] = pool.submit(probe, x[keep], y[keep], ds[keep], x[~keep])
        for d, future in folds.items():
            oof[ds == d], steps[d] = future.result()
        base, steps["pooled"] = pooled.result()
    check(np.isfinite(oof).all(), "Missing held-out source predictions")
    return base, steps, calibrate(oof, y, w)


def objective(theta, logits, y, weight):
    """Summed weighted cross-entropy plus half squared distance to the identity."""
    scale, bias = theta.reshape(2, -1)
    logp = log_softmax(logits * scale + bias, axis=1)
    true = np.arange(len(y)), y
    residual = np.exp(logp)
    residual[true] -= 1
    residual *= weight[:, None]
    penalty = (np.sum((scale - 1)**2) + np.sum(bias**2)) / 2
    gradient = np.concatenate(((residual * logits).sum(0) + scale - 1, residual.sum(0) + bias))
    return penalty - weight @ logp[true], gradient


def calibrate(logits, labels, weight=None):
    """Nonnegative diagonal scales and free intercepts, both shrunk toward no change."""
    n, k = logits.shape
    check(n == len(labels) and k == len(VIS) and set(labels) == set(VIS), "Incomplete calibration cohort")
    if weight is None:
        weight = np.ones(n)
    check(np.all(weight > 0) and abs(weight.sum() - n) < 1e-8, "Invalid calibration weights")
    result = minimize(objective, np.r_[np.ones(k), np.zeros(k)], method="L-BFGS-B", jac=True,
                      args=(logits, np.searchsorted(VIS, labels), weight),
                      bounds=[(0, None)] * k + [(None, None)] * k,
                      options=dict(gtol=1e-8, ftol=1e-15, maxiter=500, maxls=80))
    scale, bias = result.x.reshape(2, k)
    # At an active lower bound a positive derivative satisfies the optimality condition.
    grad = result.jac.copy()
    grad[:k] = np.where(scale == 0, np.minimum(grad[:k], 0), grad[:k])
    pg = float(np.abs(grad).max() / n)
    check(np.all(scale >= 0) and np.isfinite(result.fun) and pg <= PG_TOL and result.nit < 500,
          f"Calibration failed: {result.message}, projected gradient per observation {pg}")
    return scale, bias, pg


def draw_plan(labels, mice):
    """One shared support permutation per area, fold and repeat; no held-out neuron is eligible."""
    folds = leave_mouse_out(mice, labels, VIS)
    tests = []
    support = np.empty((REPEATS, len(folds), len(VIS), max(BUDGETS)), dtype=np.int64)
    for f, (_, train, test) in enumerate(folds):
        pools = [np.flatnonzero(train & (labels == a)) for a in VIS]
        check(min(map(len, pools)) >= max(BUDGETS), "Insufficient training support")
        tests.append(np.flatnonzero(test))
        for r in range(REPEATS):
            rng = np.random.default_rng(np.random.SeedSequence([SEED, f, r]))
            for j, pool in enumerate(pools):
                support[r, f, j] = rng.choice(pool, size=max(BUDGETS), replace=False)
    np.testing.assert_array_equal(np.sort(np.concatenate(tests)), np.arange(len(labels)))
    return tests, support


def scores(logits, truth, mice):
    result = matrix.compact_scores(logits, truth, mice)
    cm = np.asarray(result["confusion"])
    result["recall"] = (cm.diagonal() / cm.sum(axis=1)).tolist()
    return result


def target_draw(task):
    """Apply each budget to the unmodified pooled logits, independent of source calibration."""
    logits, truth, mice, tests, support = task
    output = {}
    for k in BUDGETS:
        adjusted = np.full_like(logits, np.nan)
        worst = 0.0
        for test, selected in zip(tests, support, strict=True):
            train = selected[:, :k].reshape(-1)
            scale, bias, pg = calibrate(logits[train], truth[train])
            adjusted[test] = logits[test] * scale + bias
            worst = max(worst, pg)
        check(np.isfinite(adjusted).all(), "Incomplete held-out predictions")
        output[k] = dict(scores(adjusted, truth, mice), max_pg=worst)
    return output


def summarize(draws, k):
    rows = [draw[k] for draw in draws]
    fields = (*METRICS, "recall")
    values = {a: np.asarray([r[a] for r in rows]) for a in fields}
    eligible = [m for m, score in rows[0]["per_mouse"].items() if score is not None]
    mouse_means = [float(np.mean([r["per_mouse"][m] for r in rows])) for m in eligible]
    np.testing.assert_allclose(np.mean(mouse_means), values["within_mouse_macro_auroc_ovr"].mean())
    return dict(mean={a: v.mean(0).tolist() for a, v in values.items()},
                per_mouse_mean_auroc=mouse_means,
                sd={a: v.std(0, ddof=1).tolist() for a, v in values.items()},
                draws={a: values[a].round(8).tolist() for a in METRICS[:3]},
                summed_confusion=np.sum([r["confusion"] for r in rows], axis=0).tolist(),
                max_pg=max(r["max_pg"] for r in rows))


def verify_base(current, previous):
    check((previous["C"], previous["weighting"]) == SETTING, "Wrong grid cell")
    np.testing.assert_array_equal(current["confusion"], previous["confusion"])
    for name in METRICS:
        np.testing.assert_allclose(current[name], previous[name], rtol=0, atol=1e-10)
    for area in VIS:
        np.testing.assert_allclose(current["auroc_ovr"][area], previous["auroc_ovr"][area],
                                   rtol=0, atol=1e-12)


def main():
    from src.artifacts.store import ArtifactStore, file_digest, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("--store", "--processed", "--matrix-results", "--grid-results", "--e41-results"):
        parser.add_argument(arg, type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    args = parser.parse_args()
    meta = matrix.reference(args.matrix_results, file_digest)
    check(file_digest(args.grid_results / "summary.json") == GRID_SHA
          and file_digest(args.e41_results / "summary.json") == E41_SHA
          and file_digest(args.e41_results / "predictions.npz") == E41_PRED, "Changed grid reference")
    earlier = json.loads((args.grid_results / "summary.json").read_text())
    final = json.loads((args.e41_results / "summary.json").read_text())
    for ref in (earlier, final):
        for key in ("classes", "cohort_sha256", "source_split_sha256", "training_cohorts", "sessions"):
            check(ref[key] == meta[key], f"Changed grid {key}")
    check(earlier["weights"] == final["weights"], "Inconsistent grid weights")
    index = grid.GRID.index(SETTING)
    with np.load(args.matrix_results / "predictions.npz", allow_pickle=False) as pred:
        ids, truth, mice, sessions = (pred[k] for k in ("id", "area", "mouse", "session"))
    with np.load(args.e41_results / "predictions.npz", allow_pickle=False) as pred:
        for key, values in (("id", ids), ("area", truth), ("mouse", mice), ("session", sessions)):
            np.testing.assert_array_equal(pred[key], values)
        check((pred["C"][index], pred["weighting"][index]) == SETTING, "Wrong E41 prediction cell")
        final_logits = pred["logits"][index]
    tests, support = draw_plan(truth, mice)
    store = ArtifactStore(args.store)
    spec = json.loads(grid.SPEC.read_text())
    units = grid.load_units(args.processed, file_digest)
    np.testing.assert_array_equal([units[i]["session"] for i in ids], sessions)
    inputs = {(grid.DATA, grid.DATA_SHA)}
    collections = {aid: name for name, aid in transfer.SOURCES.values()}
    e41, extra = grid.joint_e41_plan(spec)
    records, pooled = {}, {}
    for name, entry, _, collection, target_id in [*transfer.conditions(spec), *extra]:
        last = entry["epoch"] == 41
        tag = f"Joint_E{entry['epoch']}" if name == "Joint" else name
        ref = final if last else earlier["conditions"][name]
        versions = ({d: e41["Joint", d][1] for d in grid.SINGLES} if last
                    else meta["conditions"][name]["sources"])
        check(ref["target_id"] == target_id and ref["checkpoint_id"] == entry["checkpoint_id"]
              and (ref["source_id"] == versions["VB"] if last else ref["sources"] == versions),
              f"Changed {tag} grid inputs")
        mapping = dict(spec, steinmetz={name: target_id})
        query, target_ids, target_mice, target_areas, _ = grid.all_visual(
            grid.target_data(store, entry, mapping, units, name))
        for values, prior in ((target_ids, ids), (target_mice, mice), (target_areas, truth)):
            np.testing.assert_array_equal(values, prior)
        batches = grid.source_batches(store, entry, versions, meta["training_cohorts"], joint=name == "Joint")
        if not last:
            check({d: b[2] for d, b in batches.items()} == ref["source_sessions"], "Changed coverage")
        base, steps, (scale, bias, pg) = source_predictions(batches, query, args.workers)
        baseline = scores(base, truth, mice)
        verify_base(baseline, ref["variants"][index])
        if last:
            np.testing.assert_array_equal(base.argmax(1), final_logits.argmax(1))
            np.testing.assert_allclose(base, final_logits, rtol=1e-10, atol=1e-10)
        pooled[tag] = base
        records[tag] = dict(**entry, sources=versions, target_id=target_id, probe_iterations=steps,
                            baseline=baseline, C=dict(scores(base * scale + bias, truth, mice),
                                                     scale=scale.tolist(), bias=bias.tolist(), max_pg=pg))
        inputs.add((collection, target_id))
        for aid in versions.values():
            cid = transfer.SOURCES["Joint"][0] if last else collections.get(aid, matrix.CROSS_COLLECTION)
            inputs.add((cid, aid))
        print(tag, "verified baseline and completed source calibration", baseline["macro_f1"],
              records[tag]["C"]["macro_f1"], flush=True)

    tasks = ((v, truth, mice, tests, draw) for v in pooled.values() for draw in support)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn"),
                             initializer=threadpool_limits, initargs=(1,)) as pool:
        results = pool.map(target_draw, tasks)
        for name, record in records.items():
            draws = [next(results) for _ in range(REPEATS)]
            record["D"] = {k: summarize(draws, k) for k in BUDGETS}
            print(name, "completed limited labels", [record["D"][k]["mean"]["macro_f1"] for k in BUDGETS],
                  flush=True)
    summary = dict(
        classes=VIS, n_train=matrix.N_TRAIN, n_test=len(ids), sessions=meta["sessions"],
        cohort_sha256=meta["cohort_sha256"], source_split_sha256=meta["source_split_sha256"],
        source_assignments={d: v["assignment_sha256"] for d, v in meta["training_cohorts"].items()},
        source_jobs=dict(matrix=matrix.SOURCE_JOB, grid=GRID_JOB, e41=E41_JOB),
        grid_sha256=GRID_SHA, e41_sha256=E41_SHA, probe=dict(C=SETTING[0], weighting=SETTING[1]),
        support_sha256=hashlib.sha256(support.astype("<i8").tobytes()).hexdigest(),
        eligible_mice=[str(m) for m in np.unique(mice) if len(set(truth[mice == m])) > 1],
        sampling_seed=SEED, draws=REPEATS, budgets=BUDGETS, workers=args.workers, max_pg_tolerance=PG_TOL,
        protocol="Frozen pooled logits, training-only unweighted scaling. C calibrates predictions from "
                 "three leave-one-source-out fits with equal total weight in all 15 dataset-area cells. "
                 "D uses original pooled logits and nested labels per area from eight training mice. "
                 "Each repeat scores all nine held-out mice once. SD is across support draws. "
                 "Both minimize summed weighted log loss plus 0.5*(||scale-1||^2+||bias||^2), scale >= 0. "
                 "max_pg is the maximum projected gradient per observation. Metrics are fractions.",
        conditions=records)
    output = Path(os.environ["EDEN_OUTPUT_DIR"])
    output.mkdir(parents=True, exist_ok=True)
    path = output / "summary.json"
    path.write_text(json.dumps(summary, allow_nan=False, separators=(",", ":")) + "\n")
    write_json(output / "eden-artifacts.json", dict(
        inputs=[dict(collectionId=c, versionId=v) for c, v in sorted(inputs)],
        outputs=[dict(kind="metrics", path=path.name, versionId=file_digest(path))]))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
