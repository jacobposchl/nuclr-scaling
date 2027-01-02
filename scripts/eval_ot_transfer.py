"""Frozen Joint vs Joint OT transfer on matched, repaired E41 collections.

The extraction runner calls evaluate once per encoder. No target-domain
calibration, parameter selection, or estimator reuse between encoders.
"""
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np


NAMES = {"allen_visual_behavior": "VB", "allen_visual_coding": "VC",
         "ibl_brain_wide_bench_2026": "IBL"}
VIS = ("VISal", "VISam", "VISl", "VISp", "VISpm", "VISrl")
PAIR = ("Sst", "Vip")
SPLIT = Path(__file__).resolve().parents[1] / "configs/splits/allen_ibl_inductive_pretrain_probe_qc.json"


def spans(windows):
    """Keep adjacent ISIs across touching windows, never across a gap."""
    result = []
    for i, row in enumerate(windows):
        a, b = row["start"], row["end"]
        if (row["index"] != i or not np.isfinite([a, b]).all() or abs(b - a - 20) > 1e-8
                or (result and a < result[-1][1] - 1e-8)):
            raise ValueError("Expected chronological, disjoint full 20 s windows")
        if result and abs(a - result[-1][1]) < 1e-8:
            result[-1][1] = b
        else:
            result.append([a, b])
    if not result:
        raise ValueError("No embedding windows")
    return result


def accumulate(times, raw, inverse, start, width, offset, previous, last, sums, pairs, counts):
    """One streaming pass for CV2 (2d1f399) and one-second counts (c835d60)."""
    for j in range(len(times)):
        if raw[j] < 0 or raw[j] >= len(inverse):
            raise ValueError("Invalid spike index")
        i = inverse[raw[j]]
        if i < 0:
            continue
        t = times[j]
        if not np.isfinite(t) or t < last[i] or t < start or t - start > width + 1e-8:
            raise ValueError("Invalid spike time")
        counts[i, offset + min(int(t - start), width - 1)] += 1
        if np.isfinite(previous[i]) and t > previous[i]:
            a, b = last[i] - previous[i], t - last[i]
            sums[i] += 2 * abs(b - a) / (a + b)
            pairs[i] += 1
        previous[i], last[i] = last[i], t


def coupling(counts, probes):
    """Pearson r against summed other retained units, before region selection."""
    result = np.full(len(counts), np.nan)
    for probe in np.unique(probes):
        selected = probes == probe
        x = counts[selected].astype(float)
        y = x.sum(axis=0) - x
        x -= x.mean(axis=1, keepdims=True)
        y -= y.mean(axis=1, keepdims=True)
        denom = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
        result[selected] = np.divide(np.einsum("ij,ij->i", x, y), denom,
                                     out=np.full(len(x), np.nan), where=denom > 0)
    return result


def _initialize():
    from numba import njit
    global _update
    _update = njit(accumulate)


def _targets(task):
    """Bind each cache shard to source, unit metadata and exact window bounds."""
    import h5py
    from src.datasets.allen_sessions import lower_bound, text

    file, shard, cache = task
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            return saved["cv2"], saved["coupling"]
    rows = json.loads((shard / "units.json").read_text())
    windows = json.loads((shard / "windows.json").read_text())
    n = len(rows)
    counts = np.zeros((n, len(windows) * 20), dtype=np.int32)
    sums, pairs = np.zeros(n), np.zeros(n, dtype=np.int64)
    with h5py.File(file, "r") as f:
        ids = f["units/id"][:]
        lookup = {text(uid): i for i, uid in enumerate(ids)}
        if len(ids) != len(lookup):
            raise ValueError(f"Duplicate source units in {file}")
        inverse = np.full(len(ids), -1, dtype=np.int64)
        inverse[[lookup[r["unit_id"]] for r in rows]] = np.arange(n)
        times, units = f["spikes/timestamps"], f["spikes/unit_index"]
        offset = 0
        for a, b in spans(windows):
            previous, last = np.full(n, -np.inf), np.full(n, -np.inf)
            stop, width = lower_bound(times, b), round(b - a)
            for i in range(lower_bound(times, a), stop, 1_000_000):
                end = min(i + 1_000_000, stop)
                _update(times[i:end].astype(np.float64), units[i:end].astype(np.int64),
                        inverse, a, width, offset, previous, last, sums, pairs, counts)
            offset += width
    np.testing.assert_allclose(counts.sum(axis=1) / counts.shape[1],
                               [r["firing_rate_hz"] for r in rows], rtol=1e-10, atol=1e-12)
    cv2 = np.divide(sums, pairs, out=np.full(n, np.nan), where=pairs > 0)
    corr = coupling(counts, np.array([r["probe_uid"] for r in rows]))
    tmp = cache.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez(tmp, cv2=cv2, coupling=corr)
    tmp.replace(cache)
    return cv2, corr


def _atlas(tree):
    if tree is None:
        return {a + layer: a for a in VIS for layer in ("", "1", "2/3", "4", "5", "6a", "6b")}, {}
    from scripts.decode_pretrain_eval_cosmos import cosmos_mapping

    with tree.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = {int(r["id"]): r["acronym"] for r in rows if r["acronym"] in VIS}
    if set(ids.values()) != set(VIS):
        raise ValueError("Missing visual areas in Allen structure tree")
    mapping = {}
    for row in rows:
        ancestors = [int(v) for v in row["structure_id_path"].split("/") if v]
        matches = [ids[v] for v in ancestors if v in ids]
        if len(matches) > 1:
            raise ValueError("Nested visual areas")
        if matches:
            mapping[row["acronym"]] = matches[0]
    return mapping, cosmos_mapping(tree)


def _labels(rows, labels):
    if labels is not None:
        from src.datasets.allen_vc_optotagging import join_vc_labels
        rows = join_vc_labels(rows, labels)
    result = []
    for r in rows:
        label = r.get("cell_type")
        if NAMES[r["dataset_id"]] == "VB" and label in PAIR:
            if r.get("optotagging_cre_positive") != "True" or r.get("optotagged_cell_type") != label:
                raise ValueError("VB cell type lacks positive tagging evidence")
        result.append(label or "")
    return np.asarray(result)


def _sessions(entries, *, allen_only=False):
    expected = [(d["dataset_id"], str(s), split)
                for split, parts in json.loads(SPLIT.read_text())["partitions"].items()
                for d in parts for s in d["sessions"]]
    if allen_only:
        expected = [row for row in expected if NAMES[row[0]] in ("VB", "VC")]
    selected = entries if allen_only else [r for r in entries if r["dataset_id"] in NAMES]
    actual = [(r["dataset_id"], r["session_id"], r["split"]) for r in selected]
    if len(actual) != (161 if allen_only else 581) or sorted(actual) != sorted(expected):
        raise ValueError("Collection does not match Joint animal partitions")
    return selected


def _load(store, collection_id, registry, atlas, cache, *, allen_only=False):
    import h5py
    from src.artifacts.store import digest, file_digest
    from src.datasets.allen_sessions import AllenRegistry

    folder = store.path("collections", collection_id)
    manifest = store.read("collections", collection_id)
    recipe, files = manifest["recipe"], manifest["files"]
    w = recipe["window"]
    if (recipe["normalization"] != "none" or recipe["representation"] != "encoder"
            or w["duration_seconds"] != 20 or w["step_seconds"] != 20
            or w.get("max_windows_per_session") is not None or w.get("cover_interval_end")):
        raise ValueError("Expected complete, unnormalized encoder means over 20 s windows")
    entries = _sessions(json.loads((folder / "index.json").read_text())["sessions"], allen_only=allen_only)
    areas, broad = _atlas(atlas)
    source = AllenRegistry(registry)
    script_sha = file_digest(__file__)
    recorded = {(source["dataset_id"], r["session_id"]): r
                for source in recipe["sources"] for r in source["files"]}
    rows, embeddings, tasks, keys = [], [], [], []
    for entry in entries:
        dataset, session, split = (entry[k] for k in ("dataset_id", "session_id", "split"))
        if NAMES[dataset] == "IBL" and split == "eval":
            continue  # Allen targets only
        name = entry["shard"]
        shard = folder / name
        chunk = json.loads((shard / "units.json").read_text())
        if (len(chunk) != entry["units"] or len({r["subject_uid"] for r in chunk}) != 1
                or any(r["dataset_id"] != dataset or r["split"] != split or r["session_id"] != session
                       or r.get("qc_neural") == "FAIL" for r in chunk)):
            raise ValueError(f"Invalid session metadata for {session}")
        with h5py.File(shard / "embeddings.h5", "r") as h:
            x, n = h["unit_mean"][:], h["observation_count"][:]
        if (x.shape != (len(chunk), 256) or not np.isfinite(x).all()
                or n.shape != (len(chunk),) or not (n == entry["windows"]).all()):
            raise ValueError(f"Invalid unit means for {session}")
        path = source.path(dataset, session).resolve(strict=True)
        stat = path.stat()
        rec = recorded[dataset, session]
        if (str(path), stat.st_size, stat.st_mtime_ns) != (rec["path"], rec["size"], rec["mtime_ns"]):
            raise ValueError(f"Spike source changed after extraction for {session}")
        key = digest([script_sha, str(path), stat.st_size, stat.st_mtime_ns,
                      files[f"{name}/units.json"], files[f"{name}/windows.json"]])
        tasks.append((path, shard, cache / (key + ".npz")))
        keys.append(key)
        rows.extend(chunk)
        embeddings.append(x)
    data = {k: np.array([r[k] for r in rows]) for k in
            ("unit_uid", "subject_uid", "probe_uid", "session_id", "split", "firing_rate_hz")}
    data["dataset"] = np.array([NAMES[r["dataset_id"]] for r in rows])
    data["area"] = np.array([areas.get(r["brain_region"], "") for r in rows])
    data["continuous"] = np.array([bool(broad.get(r["brain_region"])) if NAMES[r["dataset_id"]] == "IBL"
                                   else r["brain_region"] in areas for r in rows])
    train = data["split"] == "pretrain"
    rate = data["firing_rate_hz"]
    if (len(set(data["unit_uid"])) != len(rows)
            or set(data["subject_uid"][train]) & set(data["subject_uid"][~train])
            or not np.isfinite(rate).all() or (rate < 0).any()
            or not np.any(rate[data["session_id"] == "816200189"] > 0)):
        raise ValueError("Duplicate units, overlapping mice or invalid activity (check VC repair)")
    data["x"] = np.concatenate(embeddings)
    return data, rows, tasks, recipe["checkpoint_id"], digest([keys, file_digest(atlas) if atlas else None])


def _add_targets(data, tasks, workers):
    print("OT_TRANSFER_TARGETS", len(tasks), "sessions", len(data["x"]), "units", flush=True)
    if all(task[-1].exists() for task in tasks):
        results = list(map(_targets, tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_initialize,
                                 mp_context=mp.get_context("spawn")) as pool:
            results = []
            for i, stat in enumerate(pool.map(_targets, tasks), 1):
                results.append(stat)
                if i % 100 == 0:
                    print("OT_TRANSFER_TARGETS", i, "of", len(tasks), flush=True)
    data["cv2"], data["coupling"] = (np.concatenate(v) for v in zip(*results))
    if (len(data["cv2"]) != len(data["x"]) or np.any((data["cv2"] < 0) | (data["cv2"] > 2 + 1e-10))
            or np.any(abs(data["coupling"]) > 1 + 1e-10)):
        raise ValueError("Invalid spike statistics")


def _ranks(x):
    """One-based ranks, averaging ties."""
    _, indices, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts - 1) / 2)[indices]


def _auc(positive, score):
    n = int(positive.sum())
    if not 0 < n < len(score):
        raise ValueError("Missing class in test set")
    return float((_ranks(score)[positive].sum() - n * (n + 1) / 2) / (n * (len(score) - n)))


def classification_metrics(y, logits, classes):
    """Softmax log odds preserve OVR ranking even at probability saturation."""
    if not np.isfinite(logits).all() or set(y) != set(classes):
        raise ValueError("Missing evaluation labels or invalid scores")
    if logits.ndim == 1:
        pred = classes[(logits > 0).astype(int)]
        auc = _auc(y == classes[1], logits)
    else:
        pred = classes[logits.argmax(axis=1)]
        auc = np.mean([_auc(y == c, logits[:, i] - np.logaddexp.reduce(
            np.delete(logits, i, axis=1), axis=1)) for i, c in enumerate(classes)])
    matrix = np.array([[np.sum((y == a) & (pred == b)) for b in classes] for a in classes])
    tp = matrix.diagonal()
    return dict(auroc=float(auc), balanced_accuracy=float(np.mean(tp / matrix.sum(1))),
                macro_f1=float(np.mean(2 * tp / (matrix.sum(0) + matrix.sum(1)))),
                classes=classes.tolist(), confusion=matrix.tolist())


def _conditions(data, eligible, cell=False):
    """All single sources and, for Allen targets, the two other sources pooled."""
    sources = ["VB", "VC"]
    if not cell and np.any(eligible & (data["dataset"] == "IBL")):
        sources += ["IBL", "VB+IBL", "VC+IBL"]
    for name in sources:
        parts = name.split("+")
        train = np.flatnonzero(eligible & (data["split"] == "pretrain") & np.isin(data["dataset"], parts))
        targets = [d for d in ("VB", "VC") if len(parts) == 1 or d not in parts]
        if not len(train):
            raise ValueError(f"No training data for {name}")
        yield name, train, targets


def _support(data, train, test):
    a, b = (set(data["subject_uid"][idx]) for idx in (train, test))
    if a & b or not a or not b:
        raise ValueError("Empty or overlapping training/test mice")
    return dict(n_train=len(train), n_test=len(test), train_mice=len(a), test_mice=len(b))


def _classify(data, task, output):
    from scripts.decode_pretrain_eval_cosmos import fit_logreg

    cell = task == "sst_vip"
    eligible = (data["area"] != "") & (data["rate_hz"] > 0)
    y = data["cell"] if cell else data["area"]
    if cell:
        eligible &= np.isin(y, PAIR) | ((y == "Pvalb") & (data["dataset"] == "VC"))
    scores, archive = [], {}
    for source, train, targets in _conditions(data, eligible, cell):
        classes = np.asarray((("Pvalb", *PAIR) if source == "VC" else PAIR) if cell else VIS)
        model = fit_logreg(data["x"][train], y[train], classes)
        scaler, head = model.named_steps["scaler"], model.named_steps["classifier"]
        if (head.C != 1 or head.class_weight != "balanced" or head.solver != "newton-cg"
                or scaler.n_samples_seen_ != len(train)):
            raise ValueError("Expected the original standardized, balanced Allen probe")
        np.testing.assert_allclose(scaler.mean_, data["x"][train].mean(axis=0, dtype=np.float64), atol=1e-10)
        archive.update({source + "_" + k: v for k, v in dict(train=train, classes=classes,
                        mean=scaler.mean_, scale=scaler.scale_, coef=head.coef_, intercept=head.intercept_).items()})
        for target in targets:
            test = np.flatnonzero(eligible & (data["split"] == "eval") & (data["dataset"] == target)
                                  & (y != "Pvalb"))
            logits = model.decision_function(data["x"][test].astype(float))
            if cell and source == "VC":
                # The VC fit includes PV. Only VIP vs SST is shared with VB.
                logits = logits[:, 2] - logits[:, 1]
            metrics = classification_metrics(y[test], logits, np.asarray(PAIR) if cell else classes)
            scores.append(dict(task=task, source=source, target=target, **_support(data, train, test), **metrics))
            archive[f"{source}_{target}_test"] = test
            archive[f"{source}_{target}_logits"] = logits
    np.savez(output / f"{task}.npz", **archive)
    return scores


def fit_ols(x, y):
    """Source-only standardization and ordinary least squares, as in db3a8a9."""
    x = np.array(x, dtype=np.float64, copy=True)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1.
    x -= mean
    x /= scale
    intercept = y.mean(axis=0)
    coef, _, rank, _ = np.linalg.lstsq(x, y - intercept, rcond=None)
    return dict(mean=mean, scale=scale, coef=coef, intercept=intercept, rank=rank)


def _mouse_metrics(truth, predicted):
    error = predicted - truth
    values = dict(rho=np.corrcoef(_ranks(truth), _ranks(predicted))[0, 1],
                  pearson=np.corrcoef(truth, predicted)[0, 1],
                  r2=1 - error @ error / np.sum((truth - truth.mean()) ** 2),
                  mae=np.mean(abs(error)), bias=error.mean())
    if not np.isfinite(list(values.values())).all():
        raise ValueError("Undefined within-mouse score")
    return {k: float(v) for k, v in values.items()}


def _regress(data, tasks, eligible, output):
    # 2d1f399 and db3a8a9 retained the finite coupling cohort for all readouts.
    y = np.column_stack([data[name] for name in tasks])
    scores, mice, archive = [], [], {}
    for source, train, targets in _conditions(data, eligible):
        head = fit_ols(data["x"][train], y[train])
        archive.update({source + "_" + k: v for k, v in dict(train=train, **head).items()})
        for target in targets:
            test = np.flatnonzero(eligible & (data["split"] == "eval") & (data["dataset"] == target))
            p = ((data["x"][test] - head["mean"]) / head["scale"]) @ head["coef"] + head["intercept"]
            archive[f"{source}_{target}_test"] = test
            archive[f"{source}_{target}_predicted"] = p
            animals = data["subject_uid"][test]
            for i, task in enumerate(tasks):
                fields = dict(task=task, source=source, target=target)
                values = []
                for mouse in np.unique(animals):
                    m = animals == mouse
                    row = _mouse_metrics(y[test[m], i], p[m, i])
                    values.append(row)
                    mice.append(dict(**fields, mouse=str(mouse), n=int(m.sum()), **row))
                means = {k: float(np.mean([r[k] for r in values])) for k in values[0]}
                scores.append(dict(**fields, **_support(data, train, test), **means))
    np.savez(output / f"{tasks[0]}.npz", tasks=np.array(tasks), **archive)
    return scores, mice


def evaluate(store, collection_id, registry, atlas, vc_labels, output, workers):
    """Score one encoder on held-out Allen mice. Keep the extracted targets reusable."""
    from src.artifacts.lifecycle import atomic_json
    from src.artifacts.store import file_digest
    from threadpoolctl import threadpool_limits

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cache = output.parent / "targets"
    cache.mkdir(exist_ok=True)
    if workers < 1:
        raise ValueError("Use at least one target extraction worker")
    if atlas is not None and atlas.is_dir():
        atlas = atlas / "allen_structure_tree.csv"
    if vc_labels is not None and vc_labels.is_file():
        vc_labels = vc_labels.parent
    data, rows, tasks, checkpoint, cohort = _load(store, collection_id, registry, atlas, cache)
    data["rate_hz"] = data.pop("firing_rate_hz")
    report = dict(collection_id=collection_id, checkpoint_id=checkpoint, cohort_sha256=cohort,
                  classification=[], continuous=[], warnings=[],
                  methods=dict(classification="Positive-rate six-area neurons, source StandardScaler, balanced "
                               "C=1 L2 logistic regression, no tuning. Visual macro one-vs-rest AUROC.",
                               continuous="Source-standardized OLS with intercept. Six Allen areas and IBL "
                               "ten Cosmos groups. Mean of held-out mouse scores. CV2 requires a valid ISI pair.",
                               cells="VB SST/VIP, VC PV/SST/VIP, evaluate VIP minus SST at zero. "
                               "Standard VC positive optotags from the strongest pulses."))
    if atlas is None:
        report["warnings"].append("No atlas. Exact area and layer names only. No IBL continuous source.")
    with threadpool_limits(limits=min(workers, 4)):
        report["classification"].extend(_classify(data, "visual_area", output))
        atomic_json(output / "progress.json", report)
        if vc_labels is not None:
            try:
                data["cell"] = _labels(rows, vc_labels)
                report["vc_labels_sha256"] = file_digest(vc_labels / "labels.csv")
                report["classification"].extend(_classify(data, "sst_vip", output))
            except (OSError, ValueError, KeyError, AssertionError, RuntimeError) as e:
                report["warnings"].append(f"Cell transfer unavailable: {e}")
        else:
            report["warnings"].append("VC labels unavailable. Skipped SST/VIP.")
        del rows
        atomic_json(output / "progress.json", report)
        _add_targets(data, tasks, workers)
        np.savez_compressed(output / "cohort.npz", **{k: v for k, v in data.items() if k != "x"})
        eligible = data["continuous"] & np.isfinite(data["coupling"])
        mice = []
        for outcomes, keep in ((["rate_hz", "coupling"], eligible),
                               (["cv2"], eligible & np.isfinite(data["cv2"]))):
            scores, animals = _regress(data, outcomes, keep, output)
            report["continuous"].extend(scores)
            mice.extend(animals)
            atomic_json(output / "mice.json", mice)
            atomic_json(output / "progress.json", report)
    atomic_json(output / "summary.json", report)
    return report
