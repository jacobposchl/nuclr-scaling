"""Fit a five-area Allen probe on source animals and export its frozen parameters."""

from collections import Counter
import json

import h5py
import numpy as np

from scripts.evaluate_steinmetz_regions import BASE, IBL, VIS, assignment_hash, fit, predict
from scripts.transfer_steinmetz_vis import check


DATASETS = {"VB": "allen_visual_behavior", "VC": "allen_visual_coding", "IBL": IBL}
SPLIT = BASE / "splits/allen_ibl_inductive_pretrain_probe_qc.json"
FLAGGED = "816200189"
# Positive-rate pretraining counts from the six-area audit, dropping VISal.
# Columns follow VIS = (VISam, VISl, VISp, VISpm, VISrl).
EXPECTED = {"VB": (4032, 4194, 4299, 4729, 3210),
            "VC": (2038, 1473, 2616, 1160, 1951),
            "IBL": (209, 123, 708, 156, 57)}
# Exact descendants in the Allen tree used by the frozen six-area probes
# (SHA-256 63654b8d35c7c1b5665636b645da774776ee8263658192f5dca1e815095e9147).
# A prefix match would, for example, also map VISpm to VISp.
AREAS = {area + suffix: area for area in VIS for suffix in ("", "1", "2/3", "4", "5", "6a", "6b")}


def _source_rows(root, index, name, partitions):
    """Read exactly the pretraining shards, preserving the unit order of each shard."""
    dataset = DATASETS[name]
    def sessions(split):
        group, = [r for r in partitions[split] if r["dataset_id"] == dataset]
        return group["sessions"]

    training = sessions("pretrain")
    check(len(training) == len(set(training)) and set(training).isdisjoint(sessions("eval")),
          f"{name} split overlap or duplicate session")
    shards = [s for s in index["sessions"]
              if s["dataset_id"] == dataset and s["split"] == "pretrain"]
    check(sorted(s["session_id"] for s in shards) == sorted(training), f"{name} session coverage")
    seen, selected, features = set(), [], []
    flagged = Counter()
    for shard in shards:
        session = shard["session_id"]
        folder = root / shard["shard"]
        rows = json.loads((folder / "units.json").read_text())
        with h5py.File(folder / "embeddings.h5", "r") as f:
            x = f["unit_mean"][:]
            counts = f["observation_count"][:]
        check(len(rows) == shard["units"] and x.shape == (len(rows), 256) and np.isfinite(x).all()
              and counts.shape == (len(rows),) and shard["windows"] > 0
              and np.all(counts == shard["windows"]), f"{name} unit means or window counts")
        for row, vector in zip(rows, x):
            uid, mouse, rate = row["unit_uid"], row["subject_uid"], row["firing_rate_hz"]
            check(uid and uid not in seen and mouse and row["dataset_id"] == dataset
                  and row["split"] == "pretrain" and row["session_id"] == session
                  and np.isfinite(rate) and rate >= 0, f"{name} source row alignment")
            seen.add(uid)
            if name == "IBL":
                check(row["qc_neural"] in ("PASS", "WARNING"), "Unexpected IBL probe QC")
            raw = row["brain_region"]
            label = AREAS.get(raw)
            check(name == "IBL" or label is None or raw == label, "Unexpected Allen layer label")
            if name == "VC" and session == FLAGGED:
                flagged["units"] += 1
                flagged["positive"] += int(rate > 0)
                flagged["eligible"] += int(rate > 0 and label is not None)
            if rate > 0 and label is not None:
                selected.append((dataset, uid, mouse, label))
                features.append(vector)
    support = dict(Counter(row[-1] for row in selected))
    check(support == dict(zip(VIS, EXPECTED[name])), f"{name} changed five-area support: {support}")
    info = dict(n=len(selected), support=support, sessions=len(shards),
                mice=len({row[2] for row in selected}), assignment_sha256=assignment_hash(selected))
    if name == "VC":
        check(flagged == {"units": 634, "positive": 0, "eligible": 0}, "Historical VC session changed")
        info["flagged_session"] = dict(session=FLAGGED, **flagged)
    return np.asarray(features), np.asarray([row[-1] for row in selected]), info


def fit_source_head(store, entry, source_id, sources):
    """Return an np.savez-ready head and JSON metadata. Joint fits pool neurons once."""
    sources = tuple(sources)
    check(sources == tuple(DATASETS) or (len(sources) == 1 and sources[0] in DATASETS),
          "Expected one source or pooled VB, VC, IBL")
    recipe = store.read("collections", source_id, verify=True)["recipe"]
    check(recipe["checkpoint_id"] == entry["checkpoint_id"], "Source checkpoint mismatch")
    check(recipe["output"] == "unit_mean" and recipe["representation"] == "encoder"
          and recipe["normalization"] == "none" and recipe["dtype"] == "bfloat16"
          and recipe["window"]["duration_seconds"] == recipe["window"]["step_seconds"] == 20,
          "Unexpected source embedding recipe")
    root = store.path("collections", source_id)
    index = json.loads((root / "index.json").read_text())
    check(index["dimension"] == 256, "Source feature dimension")
    partitions = json.loads(SPLIT.read_text())["partitions"]
    batches = [_source_rows(root, index, name, partitions) for name in sources]
    x = np.concatenate([b[0] for b in batches])
    y = np.concatenate([b[1] for b in batches])
    storage = {}
    model = fit(x, y, VIS, storage, "source")
    head = {k.removeprefix("source_"): v for k, v in storage.items()}
    head.update(checkpoint_id=np.asarray(entry["checkpoint_id"]), source_id=np.asarray(source_id),
                sources=np.asarray(sources))
    np.testing.assert_array_equal(predict_source_head(head, entry, x), predict(model, x))
    metadata = dict(checkpoint_id=entry["checkpoint_id"], source_id=source_id, sources=list(sources),
                    n=len(y), support=dict(Counter(y.tolist())),
                    datasets={name: batch[2] for name, batch in zip(sources, batches)})
    return head, metadata


def source_logits(head, entry, x):
    """Score matching target unit means in the fixed VIS class order."""
    check(head["checkpoint_id"].item() == entry["checkpoint_id"], "Target checkpoint mismatch")
    classes = head["classes"]
    mean, scale = head["scaler_mean"], head["scaler_scale"]
    coef, intercept = head["coef"], head["intercept"]
    check(tuple(classes) == VIS and mean.shape == scale.shape == (256,)
          and coef.shape == (len(VIS), 256) and intercept.shape == (len(VIS),)
          and np.all(scale > 0) and np.isfinite(scale).all(), "Invalid five-area source head")
    x = np.asarray(x, dtype=np.float64)
    check(x.ndim == 2 and x.shape[1] == 256, "Unexpected target feature dimension")
    logits = ((x - mean) / scale) @ coef.T + intercept
    check(np.isfinite(logits).all(), "Nonfinite source probe scores")
    return logits


def predict_source_head(head, entry, x):
    """Apply a saved head to unit means from the matching target checkpoint."""
    return head["classes"][source_logits(head, entry, x).argmax(axis=1)]
