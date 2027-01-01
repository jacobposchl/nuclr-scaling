"""Zero-shot VIS5 probes for matched Joint and OT E41 unit means.

Follow the source-only protocol of evaluate_steinmetz_probe_sources_grid.py
(f46e203) and evaluate_steinmetz_grid.py. Both inputs use the repaired VC
recording. The earlier study used that session with corrupt spike timestamps.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import warnings

import h5py
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


VIS = ("VISam", "VISl", "VISp", "VISpm", "VISrl")
DATASETS = {"VB": "allen_visual_behavior", "VC": "allen_visual_coding",
            "IBL": "ibl_brain_wide_bench_2026"}
TARGET = "steinmetz_2019_probes"
SPLIT = Path(__file__).resolve().parents[1] / "configs/splits/allen_ibl_inductive_pretrain_probe_qc.json"
REPAIRED = "816200189"
# Historical counts apply outside the corrected session. It had no positive rates originally.
SUPPORT = {"VB": (4032, 4194, 4299, 4729, 3210), "VC": (2038, 1473, 2616, 1160, 1951),
           "IBL": (209, 123, 708, 156, 57)}
IBL_AREAS = {a + layer: a for a in VIS for layer in ("", "1", "2/3", "4", "5", "6a", "6b")}
TARGET_SHA = "c71516e1f6c281a2b396f81fe280d2a0d946ab2f41bf97c3b3958341e1ee6831"
C = 0.03


def check(condition, message):
    if not condition:
        raise ValueError(message)


def assignment_hash(records):
    # Same canonical unit, mouse and area assignments as the original all-session study.
    lines = sorted("|".join(record) for record in records)
    return hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()


def collection(store, aid, checkpoint_id):
    recipe = store.read("collections", aid, verify=True)["recipe"]
    window = recipe["window"]
    check(recipe["checkpoint_id"] == checkpoint_id and recipe["output"] == "unit_mean"
          and recipe["representation"] == "encoder" and recipe["normalization"] == "none"
          and recipe["population"] == "all_source_units_grouped_by_probe_no_dropout"
          and recipe["dtype"] == "bfloat16" and window["duration_seconds"] == window["step_seconds"] == 20
          and window.get("max_windows_per_session") is None and not window.get("cover_interval_end")
          and "sampling" not in recipe, "Wrong VIS5 encoder or extraction settings")
    root = store.path("collections", aid)
    index = json.loads((root / "index.json").read_text())
    check(index["dimension"] == 256, "Expected 256-dimensional unit means")
    return root, index["sessions"]


def unit_rows(root, shards, dataset, split):
    seen = set()
    for shard in shards:
        folder = root / shard["shard"]
        rows = json.loads((folder / "units.json").read_text())
        with h5py.File(folder / "embeddings.h5", "r") as handle:
            x = handle["unit_mean"][:]
            counts = handle["observation_count"][:]
        check(x.shape == (len(rows), 256) and len(rows) == shard["units"] and np.isfinite(x).all()
              and counts.shape == (len(rows),) and shard["windows"] > 0
              and np.all(counts == shard["windows"]), "Bad VIS5 means or observation counts")
        for row, vector in zip(rows, x, strict=True):
            uid, rate = row["unit_uid"], row["firing_rate_hz"]
            check(uid and uid not in seen and row["subject_uid"] and np.isfinite(rate) and rate >= 0
                  and row["split"] == shard["split"] == split and row["session_id"] == shard["session_id"]
                  and row["dataset_id"] == shard["dataset_id"] == dataset, "Unit identity or split mismatch")
            seen.add(uid)
            yield row, vector


def source_batch(data, partitions, name):
    root, index = data
    dataset = DATASETS[name]
    def sessions(split):
        group, = [g for g in partitions[split] if g["dataset_id"] == dataset]
        return group["sessions"]

    training, held_out = sessions("pretrain"), sessions("eval")
    shards = [s for s in index if s["dataset_id"] == dataset and s["split"] == "pretrain"]
    check(len(training) == len(set(training)) and set(training).isdisjoint(held_out)
          and sorted(s["session_id"] for s in shards) == sorted(training),
          f"{name}: incomplete or overlapping pretraining split")
    ids, features, repaired = [], [], Counter()
    previous = Counter()
    for row, x in unit_rows(root, shards, dataset, "pretrain"):
        raw = row["brain_region"]
        if name == "IBL":
            check(row["qc_neural"] in ("PASS", "WARNING"), "Unexpected IBL probe QC")
            area = IBL_AREAS.get(raw)
        else:
            area = raw if raw in VIS else None
        positive = row["firing_rate_hz"] > 0
        corrected = name == "VC" and row["session_id"] == REPAIRED
        if corrected:
            repaired["units"] += 1
            repaired["positive"] += int(positive)
            repaired["eligible"] += int(positive and area is not None)
        if positive and area is not None:
            if not corrected:
                previous[area] += 1
            ids.append((dataset, row["unit_uid"], row["subject_uid"], area))
            features.append(x)
    check(tuple(previous[a] for a in VIS) == SUPPORT[name], f"Unexpected {name} support outside repair")
    if name == "VC":
        check(repaired["units"] == 634 and repaired["positive"] > 0, "Missing or unrepaired VC session")
    labels = np.asarray([r[-1] for r in ids])
    info = dict(n=len(ids), sessions=len(shards), mice=len({r[2] for r in ids}),
                support=dict(Counter(labels.tolist())), assignment_sha256=assignment_hash(ids))
    if name == "VC":
        info["repaired_session"] = dict(session=REPAIRED, **repaired)
    return np.asarray(features), labels, info


def target_batch(data):
    root, index = data
    shards = [s for s in index if s["dataset_id"] == TARGET]
    check(len(shards) == len({s["session_id"] for s in shards}) == 92
          and sum(s["units"] for s in shards) == 48661 and sum(s["windows"] for s in shards) == 14871,
          "Unexpected Steinmetz probe coverage")
    rows, features = [], []
    for row, x in unit_rows(root, shards, TARGET, "eval"):
        if row["brain_region"] in VIS:
            check(row["firing_rate_hz"] > 0, "Nonpositive VIS5 target rate")
            session = row["session_id"].rsplit("_p", 1)[0]
            rows.append((row["unit_id"], row["subject_id"], row["brain_region"], session))
            features.append(x)
    check(len(rows) == len({r[0] for r in rows}) == 4746 and len({r[1] for r in rows}) == 9
          and len({r[3] for r in rows}) == 23 and assignment_hash(r[:3] for r in rows) == TARGET_SHA,
          "Steinmetz VIS5 cohort differs from the published all-mouse cohort")
    order = np.argsort([r[0] for r in rows])
    cols = {k: np.asarray(col)[order] for k, col in zip(("id", "mouse", "area", "session"), zip(*rows))}
    return np.asarray(features)[order], cols


def fit(parts, query):
    """Fit a single source or all three, without access to target labels."""
    check(len(parts) in (1, 3), "Expected one source or pooled VB, VC, IBL")
    cells = []
    for i, (x, y) in enumerate(parts):
        check(len(x) == len(y) and set(y) == set(VIS), "Missing source or visual area")
        cells.append(i * len(VIS) + np.searchsorted(VIS, y))
    features = np.concatenate([x for x, _ in parts], dtype=np.float64)
    labels = np.concatenate([y for _, y in parts])
    weights = None
    if len(parts) == 3:
        index = np.concatenate(cells)
        weights = len(labels) / (15 * np.bincount(index)[index])
        np.testing.assert_allclose(np.bincount(index, weights=weights), len(labels) / 15)
    scaler = StandardScaler()
    train = scaler.fit_transform(features)
    check(scaler.n_samples_seen_ == len(labels), "Wrong scaling partition")
    model = LogisticRegression(C=C, solver="newton-cg", max_iter=1000,
                               class_weight="balanced" if weights is None else None)
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(train, labels, sample_weight=weights)
        check(tuple(model.classes_) == VIS and model.n_iter_.max() < 1000, "Failed VIS5 fit")
        test = scaler.transform(query.astype(np.float64))
        logits = model.decision_function(test)
        check(np.isfinite(logits).all(), "Nonfinite test logits")
        np.testing.assert_array_equal(model.predict(test), np.asarray(VIS)[logits.argmax(1)])
    head = dict(scaler_mean=scaler.mean_, scaler_scale=scaler.scale_,
                coef=model.coef_, intercept=model.intercept_)
    return logits, head, int(model.n_iter_.max())


def scores(logits, labels, mice):
    """Pooled one-vs-rest softmax log-odds, plus the prior within-mouse diagnostic."""
    calls = np.asarray(VIS)[logits.argmax(1)]
    matrix = confusion_matrix(labels, calls, labels=VIS)
    odds = np.stack([logits[:, i] - np.logaddexp.reduce(np.delete(logits, i, axis=1), axis=1)
                     for i in range(len(VIS))], axis=1)
    by_area = {a: float(roc_auc_score(labels == a, odds[:, i])) for i, a in enumerate(VIS)}
    within = {}
    for mouse in np.unique(mice):
        sel = mice == mouse
        if len(set(labels[sel])) > 1:
            values = [roc_auc_score(labels[sel] == a, odds[sel, i])
                      for i, a in enumerate(VIS) if a in labels[sel]]
            within[str(mouse)] = float(np.mean(values))
    check(within, "No within-mouse comparisons")
    return dict(macro_f1=float(f1_score(labels, calls, labels=VIS, average="macro")),
                balanced_accuracy=float(np.mean(matrix.diagonal() / matrix.sum(1))),
                macro_auroc_ovr=float(np.mean(list(by_area.values()))), auroc_ovr=by_area,
                within_mouse_macro_auroc_ovr=float(np.mean(list(within.values()))),
                mouse_auroc_ovr=within, confusion=matrix.tolist())


def evaluate(store, source_id, target_id, checkpoint_id, output):
    """Evaluate one checkpoint. The caller compares coverage across the paired extractions."""
    source = collection(store, source_id, checkpoint_id)
    target = source if source_id == target_id else collection(store, target_id, checkpoint_id)
    partitions = json.loads(SPLIT.read_text())["partitions"]
    batches = {name: source_batch(source, partitions, name) for name in DATASETS}
    query, rows = target_batch(target)
    coverage = dict(sources={name: b[2] for name, b in batches.items()},
                    target=dict(n=len(query), sessions=23, mice=9, assignment_sha256=TARGET_SHA,
                                support=dict(Counter(rows["area"].tolist()))))
    probes, heads, predictions = {}, {}, {}
    variants = {name: (name,) for name in DATASETS}
    variants["Pooled"] = tuple(DATASETS)
    for name, sources in variants.items():
        parts = [batches[s][:2] for s in sources]
        logits, head, iterations = fit(parts, query)
        result = scores(logits, rows["area"], rows["mouse"])
        probes[name] = dict(datasets=list(sources), n_train=sum(len(x) for x, _ in parts),
                            iterations=iterations, **result)
        heads.update({f"{name}_{k}": v for k, v in head.items()})
        predictions[name + "_logits"] = logits
        predictions[name] = np.asarray(VIS)[logits.argmax(1)]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    meta = dict(checkpoint_id=checkpoint_id, source_id=source_id, target_id=target_id, classes=VIS)
    np.savez_compressed(output / "steinmetz-heads.npz", **meta, **heads)
    np.savez_compressed(output / "steinmetz-predictions.npz", **meta, **rows, **predictions)
    return dict(**meta, C=C, scaler="unweighted source-only StandardScaler",
                weighting="equal datasets, equal visual areas within dataset",
                solver="newton-cg", penalty="l2", max_iter=1000, coverage=coverage, probes=probes)
