"""Evaluate checkpoint-matched five-area and four-region NuCLR readouts."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

import h5py
import numpy as np

from scripts.transfer_steinmetz_vis import check, load_units


BASE = Path(__file__).resolve().parents[1] / "configs"
SPEC = BASE / "analyses/steinmetz_regions.json"
PLAN = BASE / "extraction/steinmetz_joint.json"
IBL = "ibl_brain_wide_bench_2026"
VIS = ("VISam", "VISl", "VISp", "VISpm", "VISrl")
FOUR = ("HPF", "MB", "TH", "VIS")


def leave_mouse_out(mice, labels, classes):
    mice, labels = np.asarray(mice), np.asarray(labels)
    check(len(mice) == len(labels) and len(mice), "Bad cohort")
    folds = []
    for subject in np.unique(mice):
        test = mice == subject
        check(set(labels[~test]) == set(classes), f"Missing training support excluding {subject}")
        folds.append((str(subject), ~test, test))
    return folds


def aggregate(y, pred, classes):
    check(len(y) == len(pred) and set(y) == set(classes) and set(pred) <= set(classes),
          "Unknown or missing target class")
    ids = {label: i for i, label in enumerate(classes)}
    matrix = np.zeros((len(classes), len(classes)), dtype=np.int64)
    np.add.at(matrix, ([ids[t] for t in y], [ids[p] for p in pred]), 1)
    correct = np.diag(matrix)
    support = matrix.sum(axis=1)
    return dict(classes=list(classes), confusion=matrix.tolist(), n=len(y),
                macro_f1=float(np.mean(2 * correct / (support + matrix.sum(axis=0)))),
                balanced_accuracy=float(np.mean(correct / support)))


def assignment_hash(rows):
    records = sorted("|".join(row) for row in rows)
    return hashlib.sha256(("\n".join(records) + "\n").encode()).hexdigest()


def validated_shards(store, aid, checkpoint, dataset, sessions):
    # Read and verify the whole immutable collection, including its index.
    recipe = store.read("collections", aid, verify=True)["recipe"]
    check(recipe["checkpoint_id"] == checkpoint, "Encoder mismatch")
    check(recipe["output"] == "unit_mean" and recipe["normalization"] == "none"
          and recipe["representation"] == "encoder" and recipe["dtype"] == "bfloat16"
          and recipe["window"]["duration_seconds"] == recipe["window"]["step_seconds"] == 20,
          "Feature recipe changed")
    root = store.path("collections", aid)
    index = json.loads((root / "index.json").read_text())
    check(index["dimension"] == 256, "Embedding shape")
    shards = [s for s in index["sessions"] if s["dataset_id"] == dataset
              and (dataset != IBL or s["split"] == "pretrain")]
    check(sorted(s["session_id"] for s in shards) == sorted(sessions), "Session coverage")
    for shard in shards:
        folder = root / shard["shard"]
        rows = json.loads((folder / "units.json").read_text())
        with h5py.File(folder / "embeddings.h5", "r") as f:
            x = f["unit_mean"][:]
            check(np.all(f["observation_count"][:] == shard["windows"]), "Window count")
        check(len(rows) == shard["units"] and x.shape == (len(rows), 256)
              and np.isfinite(x).all(), "Feature rows")
        for i, row in enumerate(rows):
            check(row["session_id"] == shard["session_id"] and row["dataset_id"] == dataset
                  and row["split"] == shard["split"] and np.isfinite(row["firing_rate_hz"])
                  and row["firing_rate_hz"] >= 0, "Row alignment")
            yield row, x[i], i


def target_data(store, entry, spec, units, key):
    mapping = {area: label for label, areas in spec["regions"].items() for area in areas}
    sessions = {u["probe"] for u in units.values()}
    check(len(mapping) == 26 and len(sessions) == 92, "Unexpected atlas or recording count")
    data = validated_shards(store, spec["steinmetz"][key], entry["checkpoint_id"],
                            "steinmetz_2019_probes", sessions)
    seen, records, features = set(), [], []
    for row, x, i in data:
        uid, area, mouse = row["unit_id"], row["brain_region"], row["subject_id"]
        src = units[uid]
        check(uid not in seen and src["probe"] == row["session_id"] and src["brain_area"] == area
              and src["session"].split("_")[0] == mouse and int(src["local_unit"]) == i,
              "Steinmetz unit identity")
        seen.add(uid)
        if area in mapping:
            split = "test" if mouse in spec["test_mice"] else "train"
            records.append((uid, mouse, area, mapping[area], split))
            features.append(x)
            if area in VIS:
                check(row["firing_rate_hz"] > 0, "Visual cohort changed")
    check(seen == set(units), "Missing target IDs")
    check(assignment_hash(records) == spec["expected_assignment_sha256"],
          "Steinmetz assignments differ from published split")
    cols = [np.asarray(c) for c in zip(*records)]
    return np.asarray(features), *cols


def source_data(store, entry, spec, key):
    split = json.loads((BASE / "splits/ibl_pretrain_neural_qc.json").read_text())["partitions"]
    sessions = split["pretrain"][0]["sessions"]
    check(len(set(sessions)) == 391 and set(sessions).isdisjoint(split["eval"][0]["sessions"]),
          "IBL split changed")
    data = validated_shards(store, spec["ibl"][key], entry["checkpoint_id"], IBL, sessions)
    seen, rows, features = set(), [], []
    for row, x, _ in data:
        uid = row["unit_uid"]
        check(uid not in seen and row["qc_neural"] in ("PASS", "WARNING")
              and row["split"] == "pretrain", "IBL source membership")
        seen.add(uid)
        region = row["brain_region"]
        label = spec["ibl_to_four"].get(region)
        if label and row["firing_rate_hz"] > 0:
            rows.append((uid, row["subject_id"], region, label))
            features.append(x)
    check(len(seen) == 50639, "IBL unit count changed")
    _, subjects, areas, labels = [np.asarray(c) for c in zip(*rows)]
    support = {k: dict(n=int(sum(labels == k)), mice=len(set(subjects[labels == k])),
                       areas=dict(Counter(areas[labels == k].tolist()))) for k in FOUR}
    return np.asarray(features), labels, dict(n=len(rows), mice=len(set(subjects)), support=support,
                                              identity=assignment_hash(rows))


def fit(features, y, classes, storage, name):
    from scripts.decode_pretrain_eval_cosmos import fit_logreg
    model = fit_logreg(features, y, np.asarray(classes))
    scaler, head = model.named_steps["scaler"], model.named_steps["classifier"]
    check(scaler.n_samples_seen_ == len(y) and head.C == 1 and head.class_weight == "balanced"
          and head.solver == "newton-cg", "Unexpected classifier")
    np.testing.assert_allclose(scaler.mean_, features.mean(axis=0, dtype=np.float64),
                               atol=1e-9, rtol=1e-9)
    for key, values in dict(scaler_mean=scaler.mean_, scaler_scale=scaler.scale_,
                            classes=head.classes_, coef=head.coef_, intercept=head.intercept_).items():
        storage[name + "_" + key] = values
    return model


def predict(model, x):
    return model.predict(x.astype(np.float64, copy=False))


def report(y, prediction, classes, subjects):
    from sklearn.metrics import balanced_accuracy_score, f1_score
    result = aggregate(y, prediction, classes)
    np.testing.assert_allclose(result["macro_f1"], f1_score(y, prediction, average="macro"))
    np.testing.assert_allclose(result["balanced_accuracy"], balanced_accuracy_score(y, prediction))
    result["mice"] = sorted(set(subjects.tolist()))
    result["per_mouse"] = {}
    for mouse in result["mice"]:
        sel = subjects == mouse
        result["per_mouse"][mouse] = dict(n=int(sel.sum()), correct=int(sum(y[sel] == prediction[sel])),
                                           support=dict(Counter(y[sel].tolist())))
    return result


def evaluate_steinmetz(task):
    from src.artifacts.store import ArtifactStore, file_digest

    store_path, processed, entry = task
    spec = json.loads(SPEC.read_text())
    store = ArtifactStore(store_path)
    key = f"{entry['seed']}-{entry['epoch']}"
    units = load_units(processed, file_digest)
    x, ids, mice, areas, y, split = target_data(store, entry, spec, units, key)
    test = split == "test"
    check(len(y) == 19872 and test.sum() == 7137 and len(set(mice[test])) == 3
          and len(set(mice[~test])) == 7 and not set(mice[test]) & set(mice[~test]),
          "Wrong published train/test split")
    visual = np.isin(areas, VIS)
    vx, vm, vy = x[visual], mice[visual], areas[visual]
    check(len(vy) == 4746 and len(np.unique(vm)) == 9, "Changed five-area cohort")
    heads, scores = {}, {}
    calls = np.full(len(y), "", dtype="<U8")
    oof = np.full(len(vy), "", dtype="<U8")
    for mouse, train_mask, test_mask in leave_mouse_out(vm, vy, VIS):
        head = fit(vx[train_mask], vy[train_mask], VIS, heads, "vis_exclude_" + mouse)
        check(np.all(oof[test_mask] == ""), "Duplicate held-out call")
        oof[test_mask] = predict(head, vx[test_mask])
    calls[visual] = oof
    scores["visual_lomo"] = report(vy, oof, VIS, vm)
    print(key, "five-area LOMO complete", flush=True)
    stz = fit(x[~test], y[~test], FOUR, heads, "steinmetz_seven")
    held_calls = np.full(len(y), "", dtype="<U8")
    held_calls[test] = predict(stz, x[test])
    scores["steinmetz_three"] = report(y[test], held_calls[test], FOUR, mice[test])
    return entry, x, ids, mice, areas, y, split, calls, held_calls, heads, scores


def evaluate_transfer(task):
    from src.artifacts.store import ArtifactStore

    store_path, output, state = task
    entry, x, ids, mice, areas, y, split, calls, held_calls, heads, scores = state
    test = split == "test"
    key = f"{entry['seed']}-{entry['epoch']}"
    spec = json.loads(SPEC.read_text())
    ibl_x, ibl_y, source = source_data(ArtifactStore(store_path), entry, spec, key)
    # Predict once. The published three mice are a strict subset of the ten.
    ibl = fit(ibl_x, ibl_y, FOUR, heads, "ibl_pretrain")
    ibl_calls = predict(ibl, x)
    scores["ibl_three"] = report(y[test], ibl_calls[test], FOUR, mice[test])
    scores["ibl_all"] = report(y, ibl_calls, FOUR, mice)
    np.savez_compressed(output / f"heads-{key}.npz", **heads)
    with gzip.open(output / f"predictions-{key}.csv.gz", "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "mouse", "area", "label", "split", "vis_lomo", "stz", "ibl"))
        writer.writerows(zip(ids, mice, areas, y, split, calls, held_calls, ibl_calls, strict=True))
    print(key, {k: round(v["macro_f1"], 5) for k, v in scores.items()}, flush=True)
    return dict(**entry, ibl_source=source, scores=scores, target_id=spec["steinmetz"][key],
                source_id=spec["ibl"][key])


def wait_for_source(directory, expected_ids, deadline):
    """Only accept final extraction receipts. Verify each collection again in source_data."""
    while True:
        try:
            receipts = json.loads((directory / "eden-artifacts.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            if time.monotonic() >= deadline:
                raise TimeoutError("IBL source collections were not ready within the CPU step budget")
            time.sleep(15)
            continue
        got = {item["versionId"] for item in receipts["outputs"]}
        check(len(receipts["outputs"]) == 4 and got == expected_ids, "IBL receipt mismatch")
        return


def main():
    from src.artifacts.store import file_digest, write_json
    from scripts.transfer_steinmetz_vis import DATA_SHA

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--processed", required=True, type=Path)
    parser.add_argument("--ibl-output", type=Path, help="Concurrent extraction output to verify")
    args = parser.parse_args()
    deadline = time.monotonic() + 39 * 60
    output = Path(os.environ["EDEN_OUTPUT_DIR"])
    plan = json.loads(PLAN.read_text())["checkpoints"]
    check({(x["seed"], x["epoch"]) for x in plan} == {(s, e) for s in (42, 43, 44) for e in (14, 41)}
          and len(plan) == 6, "Incomplete checkpoint grid")
    with ProcessPoolExecutor(max_workers=3) as pool:
        states = list(pool.map(evaluate_steinmetz, [(args.store, args.processed, item) for item in plan]))
        within = [dict(**state[0], scores=state[-1]) for state in states]
        write_json(output / "within_progress.json", within)
        print("All six Steinmetz evaluations complete", flush=True)
        if args.ibl_output:
            sources = json.loads(SPEC.read_text())["ibl"]
            wait_for_source(args.ibl_output, {v for k, v in sources.items() if not k.startswith("42-")},
                            deadline)
        records = list(pool.map(evaluate_transfer, [(args.store, output, state) for state in states]))
    check(len({r["ibl_source"]["identity"] for r in records}) == 1, "Different IBL cohorts")
    write_json(output / "summary.json", {"conditions": records, "mapping": json.loads(SPEC.read_text())})
    inputs = [dict(collectionId="nuclr-artifact-steinmetz-2019-sorted-v2", versionId=DATA_SHA)]
    outputs = [dict(kind="metrics", path="summary.json", versionId=file_digest(output / "summary.json"))]
    for r in records:
        inputs.append(dict(collectionId="nuclr-embeddings-steinmetz-joint-10m", versionId=r["target_id"]))
        source = ("nuclr-art-betty-extract" if r["seed"] == 42 else "nuclr-ibl-joint-triton-transfer-s43-s44")
        inputs.append(dict(collectionId=source, versionId=r["source_id"]))
        for kind, extension in (("heads", "npz"), ("predictions", "csv.gz")):
            path = f"{kind}-{r['seed']}-{r['epoch']}.{extension}"
            outputs.append(dict(kind=kind, path=path, versionId=file_digest(output / path),
                                seed=r["seed"], epoch=r["epoch"], step=r["step"]))
    write_json(output / "eden-artifacts.json", dict(inputs=inputs, outputs=outputs))
    print("Verified six matched readouts per task", flush=True)


if __name__ == "__main__":
    # One BLAS thread per worker keeps all fits within a five-core CPU step.
    from threadpoolctl import threadpool_limits

    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "1"
    with threadpool_limits(limits=1):
        main()
