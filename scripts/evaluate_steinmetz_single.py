"""Fit Steinmetz probes on frozen single-dataset NuCLR collections."""

import argparse
import json
import os
from pathlib import Path

from scripts.evaluate_steinmetz_only import JOINT_JOB, SPEC, evaluate
from scripts.transfer_steinmetz_vis import DATA_SHA, check


EXTRACTION_JOB = "bf2bed2dbd154e0f86896bdf7f824a02"
EMBEDDINGS = "nuclr-embeddings-steinmetz-single-10m"
DATA = "nuclr-artifact-steinmetz-2019-sorted-v2"
TARGETS = {
    "vb-only": "8d490bfa72bbf1bfb3741cbe6c28768cc28a432a3a48c7384523b492b3960620",
    "vc-only": "498132f1c8747f457c9d38fabc8187b0e144b3e277ce1bd86e20e303030c16ec",
    "ibl-only": "a408c155b47c64dcd64b56c82d0a3b89e507a5a313a11bfb3f48f4d8b9d8016f",
}


def verify_extraction(entries, manifest):
    check(len(entries) == 3 and {i["family"] for i in entries} == set(TARGETS)
          and all(i["seed"] == 42 for i in entries), "Expected three seed-42 encoders")
    sources = {(DATA, DATA_SHA)}
    sources.update((f"nuclr-checkpoints-{i['run_id']}", i["checkpoint_id"]) for i in entries)
    check(len(manifest["inputs"]) == 4 and
          {(r["collectionId"], r["versionId"]) for r in manifest["inputs"]} == sources,
          "Wrong extraction inputs")
    expected = {(EMBEDDINGS, TARGETS[i["family"]], 42, i["epoch"], i["step"]) for i in entries}
    actual = {(r["collectionId"], r["versionId"], r["seed"], r["epoch"], r["step"])
              for r in manifest["outputs"]}
    check(len(manifest["outputs"]) == 3 and actual == expected, "Wrong embedding receipts")


def evaluate_repeats(store, entries, receipts, processed, output):
    """Fit just the fixed seven-to-three mouse probe for every new collection."""
    import csv
    import gzip

    import numpy as np
    from threadpoolctl import threadpool_limits
    from scripts.evaluate_steinmetz_regions import FOUR, fit, predict, report, target_data
    from scripts.transfer_steinmetz_vis import load_units
    from src.artifacts.store import file_digest, write_json

    spec = json.loads(SPEC.read_text())
    units = load_units(processed, file_digest)
    outputs, records = [], []
    with threadpool_limits(limits=1):
        for entry, receipt in zip(entries, receipts, strict=True):
            aid = receipt["versionId"]
            stamp = {k: entry[k] for k in ("seed", "epoch", "step")}
            check(receipt["collectionId"] == EMBEDDINGS and all(receipt[k] == v for k, v in stamp.items()),
                  "Wrong embedding receipt")
            # target_data checks every unit's ID, mouse, area, label and split against the published hash.
            x, ids, mice, areas, labels, split = target_data(
                store, entry, dict(spec, steinmetz={"only": aid}), units, "only")
            test = split == "test"
            check(len(ids) == 19872 and test.sum() == 7137 and len(set(mice[~test])) == 7
                  and set(mice[test]) == set(spec["test_mice"]) and not set(mice[test]) & set(mice[~test]),
                  "Changed Steinmetz holdout")
            heads = {}
            model = fit(x[~test], labels[~test], FOUR, heads, "steinmetz_seven")
            calls = np.full(len(ids), "", dtype="<U8")
            calls[test] = predict(model, x[test])
            score = report(labels[test], calls[test], FOUR, mice[test])
            records.append(dict(**entry, target_id=aid, split=spec["split"], split_sha256=spec["split_sha256"],
                                assignment_sha256=spec["expected_assignment_sha256"],
                                test_mice=spec["test_mice"], scores={"steinmetz_three": score}))
            folder = output / f"{entry['family']}-s{entry['seed']}"
            folder.mkdir()
            np.savez_compressed(folder / "heads.npz", **heads)
            with gzip.open(folder / "predictions.csv.gz", "wt", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("id", "mouse", "area", "label", "split", "stz"))
                writer.writerows(zip(ids, mice, areas, labels, split, calls, strict=True))
            for kind, name in (("heads", "heads.npz"), ("predictions", "predictions.csv.gz")):
                outputs.append(dict(kind=kind, path=f"{folder.name}/{name}",
                                    versionId=file_digest(folder / name), **stamp))
            print("Verified", folder.name, score["macro_f1"], score["balanced_accuracy"], flush=True)

    summary = output / "regions.json"
    write_json(summary, dict(conditions=records, manifest_sha256=DATA_SHA,
                             probe=dict(scaler="training-only StandardScaler", penalty="l2", C=1.0,
                                        class_weight="balanced", solver="newton-cg", max_iter=1000)))
    outputs.append(dict(kind="metrics", path=summary.name, versionId=file_digest(summary)))
    return outputs


def main():
    from threadpoolctl import threadpool_limits
    from scripts.extract_steinmetz import SINGLE_PLAN
    from src.artifacts.store import ArtifactStore, file_digest, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True, help="Project Eden run directory")
    args = parser.parse_args()
    output = Path(os.environ["EDEN_OUTPUT_DIR"])
    store = ArtifactStore(args.store)
    spec = json.loads(SPEC.read_text())
    entries = json.loads(SINGLE_PLAN.read_text())["checkpoints"]
    manifest = args.runs / EXTRACTION_JOB / "output/eden-artifacts.json"
    joint = args.runs / JOINT_JOB / "output/predictions-42-14.csv.gz"
    verify_extraction(entries, json.loads(manifest.read_text()))

    inputs = [dict(collectionId=DATA, versionId=DATA_SHA)]
    outputs, records = [], []
    with threadpool_limits(limits=1):
        for entry in entries:
            family = entry["family"]
            aid = TARGETS[family]
            folder = output / family
            folder.mkdir(parents=True)
            # evaluate verifies the collection, label assignments and the joint calls by unit.
            result = evaluate(store, entry, aid, spec, args.processed, folder, joint)
            records.append(result)
            inputs.append(dict(collectionId=EMBEDDINGS, versionId=aid))
            for kind, name in (("heads", "heads.npz"), ("predictions", "predictions.csv.gz")):
                outputs.append(dict(kind=kind, path=f"{family}/{name}", versionId=file_digest(folder / name),
                                    seed=entry["seed"], epoch=entry["epoch"], step=entry["step"]))
            print("Verified", family, {k: v["macro_f1"] for k, v in result["scores"].items()}, flush=True)

    write_json(output / "summary.json", dict(extraction_job=EXTRACTION_JOB,
               extraction_manifest_sha256=file_digest(manifest), conditions=records))
    outputs.append(dict(kind="metrics", path="summary.json", versionId=file_digest(output / "summary.json")))
    write_json(output / "eden-artifacts.json", dict(inputs=inputs, outputs=outputs))


if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    main()
