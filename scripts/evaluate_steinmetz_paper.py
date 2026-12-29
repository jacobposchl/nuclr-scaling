"""Apply the published four-region probe to five saved Steinmetz-only NuCLR epochs."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from scripts.evaluate_steinmetz_only import CHECKPOINTS, EMBEDDINGS, validate_training
from scripts.evaluate_steinmetz_regions import SPEC, target_data
from scripts.extract_steinmetz import DATASET, make_registry, verify_collection, verify_source
from scripts.transfer_steinmetz_vis import DATA_SHA, check, load_units
from src.artifacts.store import ArtifactStore, digest, file_digest, write_json


BASELINE_JOB = "b858a1348c744da0abfb42609108b49f"
MANIFEST_SHA = "d88e0b8a92a734672b99fc276743a8f970a081c674945b750ba4d854bcae2456"
SUMMARY_SHA = "64e853b46b258593ec9c0552e05c5ffd41f5e0638e10f892f329e130600e192b"
FINAL = "a7b7ad963e8c163fc58859b9533e733fdc625b34aed486e80dd3cb8460c92104"
SOURCE = "nuclr-artifact-steinmetz-2019-sorted-v2"
EPOCHS = (85, 170, 254, 339, 424)


def checkpoints(store, baseline, probes, test_mice):
    check(file_digest(baseline / "eden-artifacts.json") == MANIFEST_SHA
          and file_digest(baseline / "summary.json") == SUMMARY_SHA, "Wrong baseline job")
    manifest = json.loads((baseline / "eden-artifacts.json").read_text())
    summary = json.loads((baseline / "summary.json").read_text())
    check(summary["epoch"] == 424 and summary["steps_per_epoch"] == 118
          and summary["run_id"] == "6ryqx3eg" and tuple(summary["keep_epochs"]) == EPOCHS
          and summary["split"]["manifest_sha256"] == DATA_SHA, "Unexpected baseline run")
    versions = summary["checkpoint_ids"]
    expected = {(CHECKPOINTS, versions[str(e)], 42, e, e * 118) for e in EPOCHS}
    expected.add((EMBEDDINGS, FINAL, 42, 424, 50032))
    actual = [(r["collectionId"], r["versionId"], r["seed"], r["epoch"], r["step"])
              for r in manifest["outputs"] if r.get("collectionId") in (CHECKPOINTS, EMBEDDINGS)]
    check(len(actual) == len(expected) and set(actual) == expected, "Unexpected baseline receipts")

    def training(cid):
        return store.read("checkpoints", cid, verify=True)["recipe"]["training"]

    final = training(summary["checkpoint_id"])
    validate_training(summary, final, probes, test_mice)
    entries = []
    for epoch in EPOCHS:
        cid = versions[str(epoch)]
        t = final if epoch == 424 else training(cid)
        cfg = t["config"]
        check(t["model"] == "nuclr" and cfg["seed"] == 42 and t["run_id"] == summary["run_id"]
              and t["completed_epochs"] == epoch and t["train_step"] == epoch * 118
              and cfg["model"] == final["config"]["model"]
              and cfg["data_provenance"]["split_manifest"] == summary["split"],
              f"Checkpoint mismatch at epoch {epoch}")
        entries.append(dict(epoch=epoch, step=t["train_step"], seed=42, run_id=t["run_id"],
                            checkpoint_id=cid))
    return entries


def extract(store, entries, processed, output):
    from src.artifacts.multi_extract import extract_many

    registry_path = output / "registry.json"
    registry = make_registry(processed.resolve(), registry_path)
    units, bounds, counts = verify_source(registry, DATA_SHA)
    check((counts["probes"], counts["clusters"], counts["windows"]) == (92, 48661, 14871),
          "Unexpected probe population or sampling windows")
    entries[-1]["target_id"] = FINAL
    verify_collection(store, FINAL, entries[-1]["checkpoint_id"], units, bounds)
    items = [dict(e, label=f"steinmetz-only-s42-e{e['epoch']}", family="NuCLR",
                  rate_separation=False, path=str(store.checkpoint_path(e["checkpoint_id"])))
             for e in entries[:-1]]
    key = digest([DATA_SHA, [i["checkpoint_id"] for i in items]])
    work = store.root / ".working/extraction" / f"steinmetz-{key[:16]}"
    config = dict(registry=str(registry_path), store=str(store.root), work_directory=str(work),
                  output="unit_mean", step_seconds=20.0, checkpoints=items,
                  datasets=[dict(dataset_id=DATASET, sessions="all", split="eval")])
    write_json(output / "extraction.json", config)
    results = extract_many(config, device="cuda", workers=4, batch_windows=32, max_batch_units=16000)
    receipts = []
    for entry, item, result in zip(entries[:-1], items, results, strict=True):
        check(result["label"] == item["label"] and result["epoch"] == entry["epoch"],
              "Unexpected extraction order")
        aid = result["collection_id"]
        verify_collection(store, aid, entry["checkpoint_id"], units, bounds)
        name = item["label"] + ".json"
        write_json(output / name, {**result, **entry, **counts, "manifest_sha256": DATA_SHA, "dimension": 256})
        entry["target_id"] = aid
        receipts.append(dict(kind="embeddings", collectionId=EMBEDDINGS, versionId=aid, path=name,
                             seed=42, epoch=entry["epoch"], step=entry["step"]))
    return receipts


def main():
    from threadpoolctl import threadpool_limits
    from scripts.steinmetz_paper_probe import evaluate_epochs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True, help="Original training job output directory")
    args = parser.parse_args()
    output = Path(os.environ["EDEN_OUTPUT_DIR"])
    store = ArtifactStore(args.store)
    spec = json.loads(SPEC.read_text())
    units = load_units(args.processed, file_digest)
    probes = {row["probe"] for row in units.values()}
    entries = checkpoints(store, args.baseline, probes, spec["test_mice"])
    print("Verified source and baseline checkpoints", EPOCHS, flush=True)
    inputs = [dict(collectionId=SOURCE, versionId=DATA_SHA), dict(collectionId=EMBEDDINGS, versionId=FINAL)]
    inputs.extend(dict(collectionId=CHECKPOINTS, versionId=e["checkpoint_id"]) for e in entries)
    outputs = extract(store, entries, args.processed, output)
    write_json(output / "eden-artifacts.json", dict(inputs=inputs, outputs=outputs))

    datasets = []
    for entry in entries:
        mapping = dict(spec, steinmetz={"only": entry["target_id"]})
        data = target_data(store, entry, mapping, units, "only")
        check(data[0].dtype == np.float32, "Expected float32 unit means")
        datasets.append((entry, data))
    with threadpool_limits(limits=1):
        result = evaluate_epochs(datasets, output)
    result["provenance"] = dict(
        baseline_job=BASELINE_JOB, baseline_manifest_sha256=MANIFEST_SHA, baseline_summary_sha256=SUMMARY_SHA,
        epochs=entries, manifest_sha256=DATA_SHA, split_sha256=spec["split_sha256"],
        assignment_sha256=spec["expected_assignment_sha256"])
    write_json(output / "summary.json", result)
    for kind, name in (("heads", "heads.npz"), ("predictions", "predictions.csv.gz"),
                       ("metrics", "summary.json")):
        outputs.append(dict(kind=kind, path=name, versionId=file_digest(output / name)))
    write_json(output / "eden-artifacts.json", dict(inputs=inputs, outputs=outputs))
    print("Verified Steinmetz probe", result["winning_epoch"], result["scores"], flush=True)


if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
    with tempfile.TemporaryDirectory(prefix="stz-", dir="/tmp") as tmp:
        tempfile.tempdir = os.environ["TMPDIR"] = tmp
        main()
