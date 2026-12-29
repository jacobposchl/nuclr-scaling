"""Fit the fixed-split Steinmetz E424 visual probe and score all five test areas."""

import argparse
import csv
import gzip
import json
import os
from pathlib import Path

import numpy as np

from scripts.evaluate_steinmetz_only import EMBEDDINGS
from scripts.evaluate_steinmetz_regions import SPEC, VIS, assignment_hash, fit, predict, target_data
from scripts.evaluate_steinmetz_single import DATA
from scripts.evaluate_steinmetz_source_transfer import COHORT_SHA, MICE, held_out, score
from scripts.transfer_steinmetz_vis import DATA_SHA, check, load_units


ENTRY = dict(seed=42, run_id="6ryqx3eg", epoch=424, step=50032,
             checkpoint_id="bfc7c43d5231582980ee0783db170e376b07551e1f231ee13e24eda84cd7358d")
COLLECTION = "a7b7ad963e8c163fc58859b9533e733fdc625b34aed486e80dd3cb8460c92104"
TRAIN_SHA = "9cf3df6120d4b0393b574ee9499d2cd8173c51a7fed56e0e3f56bfbfa326bfe2"
TRAIN_CLASSES = tuple(area for area in VIS if area != "VISl")


def evaluate(data, output):
    x, ids, mice, areas, _, split = data
    query, test_ids, test_mice, truth = held_out(data)
    assigned = sorted(set(mice[split == "train"].tolist()))
    train = (split == "train") & np.isin(areas, VIS)
    contributing = sorted(set(mice[train].tolist()))
    check(len(assigned) == 7 and set(assigned).isdisjoint(MICE)
          and set(assigned) - set(contributing) == {"richards"}, "Unexpected training mice")
    check(assignment_hash(zip(ids[train], mice[train], areas[train], strict=True)) == TRAIN_SHA,
          "Published training unit assignments changed")
    support = {a: int((areas[train] == a).sum()) for a in VIS}
    test_support = {a: int((truth == a).sum()) for a in VIS}
    check(tuple(support.values()) == (1154, 0, 1016, 383, 167)
          and tuple(test_support.values()) == (252, 531, 715, 317, 211), "Visual support changed")

    # VISl has no training examples. Its 531 test neurons stay in the five-way score.
    storage = {}
    model = fit(x[train], areas[train], TRAIN_CLASSES, storage, "source")
    calls = predict(model, query)
    scores = score(truth, calls, test_mice)
    check("VISl" not in calls and scores["n"] == 2026, "Unexpected prediction coverage")
    head = {k.removeprefix("source_"): v for k, v in storage.items()}
    np.savez_compressed(output / "heads.npz", **head, checkpoint_id=ENTRY["checkpoint_id"],
                        source_id=COLLECTION)
    with gzip.open(output / "predictions.csv.gz", "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "mouse", "area", "Steinmetz"))
        writer.writerows(zip(test_ids, test_mice, truth, calls, strict=True))
    source = dict(n=int(train.sum()), support=support, classes=list(TRAIN_CLASSES),
                  assigned_mice=assigned, contributing_mice=contributing, assignment_sha256=TRAIN_SHA)
    return dict(**ENTRY, source=source, target_id=COLLECTION, test_support=test_support, scores=scores)


def main():
    from threadpoolctl import threadpool_limits
    from src.artifacts.store import ArtifactStore, file_digest, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--processed", type=Path, required=True)
    args = parser.parse_args()
    output = Path(os.environ["EDEN_OUTPUT_DIR"])
    output.mkdir(parents=True, exist_ok=True)
    spec = json.loads(SPEC.read_text())
    units = load_units(args.processed, file_digest)
    mapping = dict(spec, steinmetz={"only": COLLECTION})
    data = target_data(ArtifactStore(args.store), ENTRY, mapping, units, "only")
    with threadpool_limits(limits=1):
        result = evaluate(data, output)
    summary = dict(classes=list(VIS), test_mice=list(MICE), split=spec["split"],
                   split_sha256=spec["split_sha256"], manifest_sha256=DATA_SHA,
                   cohort_sha256=COHORT_SHA, conditions={"Steinmetz": result},
                   probe=dict(scaler="training-only StandardScaler", class_weight="balanced",
                              penalty="l2", C=1.0, solver="newton-cg", max_iter=1000),
                   protocol="Four observed training areas. All five test areas contribute to "
                            "pooled macro F1 and balanced accuracy, including zero for VISl.")
    write_json(output / "summary.json", summary)
    inputs = [dict(collectionId=DATA, versionId=DATA_SHA), dict(collectionId=EMBEDDINGS, versionId=COLLECTION)]
    outputs = [dict(kind=kind, path=name, versionId=file_digest(output / name),
                    seed=42, epoch=424, step=50032)
               for kind, name in (("heads", "heads.npz"), ("predictions", "predictions.csv.gz"),
                                  ("metrics", "summary.json"))]
    write_json(output / "eden-artifacts.json", dict(inputs=inputs, outputs=outputs))
    print("Steinmetz E424", result["source"], result["scores"], flush=True)


if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    main()
