"""Transfer frozen five-area source probes to the three held-out Steinmetz mice."""

import argparse
import csv
import gzip
import json
import os
from pathlib import Path

import numpy as np

from scripts.evaluate_steinmetz_regions import PLAN, SPEC, VIS, assignment_hash, report, target_data
from scripts.evaluate_steinmetz_single import DATA, EMBEDDINGS, TARGETS
from scripts.steinmetz_source_probe import EXPECTED, fit_source_head, predict_source_head
from scripts.transfer_steinmetz_vis import DATA_SHA, check, load_units


# Version IDs of the source unit means at the encoder checkpoints in the extraction plans.
SOURCES = {
    "VB": ("nuclr-art-ws-collections-vb", "16d43779f08d1f3ac849fb744f26a7d2cdd9d9f2c97eb6b9eeda6b6ad38856a5"),
    "VC": ("nuclr-art-ws-collections-vc", "e7ff4dcce253f8598e5b556237e090584636774f3ddfd9d85d19505f1b568079"),
    "IBL": ("nuclr-art-betty-trajectory", "f45ed2d648c1dc32d78c97286e97b76242a973b2ec41ffe8a654cf5789fb913c"),
    "Joint": ("nuclr-art-betty-extract", "2e58127fe592a7cbb7734360720902dbcec3a135548823ec4ef6206b13e6da9d"),
}
SOURCE_COUNTS = {name: sum(counts) for name, counts in EXPECTED.items()}
JOINT_TARGETS = "nuclr-embeddings-steinmetz-joint-10m"
MICE = ("cori", "forssmann", "hench")
# Sorted (id, subject_id, brain_area) from inductive_zs_subject1.pkl test, restricted to VIS.
COHORT_SHA = "f151e08a3a0254fe9fb518985b690a34638c78d06473882467c5fa81c688285e"


def conditions(spec):
    single = json.loads(PLAN.with_name("steinmetz_single_50k.json").read_text())["checkpoints"]
    entries = {e["family"]: e for e in single}
    joint = json.loads(PLAN.read_text())["checkpoints"]
    entries["joint"], = [e for e in joint if e["seed"] == 42 and e["epoch"] == 14]
    for name, epoch in (("VB", 112), ("VC", 214), ("IBL", 45), ("Joint", 14)):
        family = "joint" if name == "Joint" else name.lower() + "-only"
        entry = entries[family]
        check(entry["seed"] == 42 and entry["epoch"] == epoch, "Wrong transfer checkpoint")
        if name == "Joint":
            yield name, entry, tuple(SOURCE_COUNTS), JOINT_TARGETS, spec["steinmetz"]["42-14"]
        else:
            yield name, entry, (name,), EMBEDDINGS, TARGETS[family]


def held_out(data):
    x, ids, mice, areas, _, split = data
    sel = np.flatnonzero((split == "test") & np.isin(areas, VIS))
    sel = sel[np.argsort(ids[sel])]
    ids, mice, areas = ids[sel], mice[sel], areas[sel]
    check(len(ids) == len(np.unique(ids)) == 2026 and set(areas) == set(VIS)
          and set(mice) == set(MICE), "Incomplete held-out five-area cohort")
    check(assignment_hash(zip(ids, mice, areas, strict=True)) == COHORT_SHA,
          "Published held-out unit assignments changed")
    return x[sel], ids, mice, areas


def score(areas, calls, mice):
    from sklearn.metrics import confusion_matrix

    result = report(areas, calls, VIS, mice)
    # Some mice lack entire classes. Keep all five rows and columns and pool before scoring.
    total = np.zeros((len(VIS), len(VIS)), dtype=np.int64)
    for mouse in MICE:
        sel = mice == mouse
        matrix = confusion_matrix(areas[sel], calls[sel], labels=VIS)
        result["per_mouse"][mouse]["confusion"] = matrix.tolist()
        total += matrix
    np.testing.assert_array_equal(total, result["confusion"])
    return result


def validate_source(meta, entry, source_id, sources, assignments):
    check(meta["checkpoint_id"] == entry["checkpoint_id"] and meta["source_id"] == source_id
          and tuple(meta["sources"]) == sources and set(meta["datasets"]) == set(sources),
          "Unexpected source head provenance")
    check(meta["n"] == sum(SOURCE_COUNTS[s] for s in sources)
          and set(meta["support"]) == set(VIS) and min(meta["support"].values()) > 0
          and sum(meta["support"].values()) == meta["n"], "Unexpected source support")
    for dataset in sources:
        evidence = meta["datasets"][dataset]
        key = evidence["assignment_sha256"]
        check(evidence["n"] == SOURCE_COUNTS[dataset] and assignments.setdefault(dataset, key) == key,
              f"Unmatched source cohort for {dataset}")


def main():
    from threadpoolctl import threadpool_limits
    from src.artifacts.store import ArtifactStore, file_digest, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--processed", type=Path, required=True)
    args = parser.parse_args()
    output = Path(os.environ["EDEN_OUTPUT_DIR"])
    output.mkdir(parents=True, exist_ok=True)
    store = ArtifactStore(args.store)
    spec = json.loads(SPEC.read_text())
    units = load_units(args.processed, file_digest)
    inputs = [dict(collectionId=DATA, versionId=DATA_SHA)]
    outputs, records, predictions, assignments = [], {}, {}, {}
    with threadpool_limits(limits=1):
        for name, entry, sources, collection, target_id in conditions(spec):
            source_collection, source_id = SOURCES[name]
            head, meta = fit_source_head(store, entry, source_id, sources)
            validate_source(meta, entry, source_id, sources, assignments)
            archive = f"heads-{name}.npz"
            np.savez_compressed(output / archive, **head)
            # The only target rows passed to a classifier are the fixed held-out units.
            mapping = dict(spec, steinmetz={name: target_id})
            x, ids, mice, areas = held_out(target_data(store, entry, mapping, units, name))
            with np.load(output / archive, allow_pickle=False) as saved:
                calls = predict_source_head(saved, entry, x)
            scores = score(areas, calls, mice)
            records[name] = dict(**entry, source=meta, target_id=target_id, scores=scores)
            predictions[name] = calls
            inputs.extend([dict(collectionId=source_collection, versionId=source_id),
                           dict(collectionId=collection, versionId=target_id)])
            outputs.append(dict(kind="heads", path=archive, versionId=file_digest(output / archive),
                                seed=entry["seed"], epoch=entry["epoch"], step=entry["step"]))
            print(name, "source", meta["n"], "target", scores["n"], "macro F1",
                  scores["macro_f1"], "balanced accuracy", scores["balanced_accuracy"], flush=True)

    # Every condition passed the same assignment digest and was sorted by the same unique ID.
    with gzip.open(output / "predictions.csv.gz", "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "mouse", "area", *predictions))
        writer.writerows(zip(ids, mice, areas, *predictions.values(), strict=True))
    summary = dict(classes=list(VIS), test_mice=list(MICE), split=spec["split"],
                   split_sha256=spec["split_sha256"], manifest_sha256=DATA_SHA,
                   cohort_sha256=COHORT_SHA, conditions=records,
                   probe=dict(scaler="source-only StandardScaler", class_weight="balanced",
                              penalty="l2", C=1.0, solver="newton-cg", max_iter=1000),
                   protocol="Source-only supervised fit, pooled Steinmetz test, true rows and predicted columns.")
    write_json(output / "summary.json", summary)
    for name, kind in (("summary.json", "metrics"), ("predictions.csv.gz", "predictions")):
        outputs.append(dict(kind=kind, path=name, versionId=file_digest(output / name)))
    write_json(output / "eden-artifacts.json", dict(inputs=inputs, outputs=outputs))


if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    main()
