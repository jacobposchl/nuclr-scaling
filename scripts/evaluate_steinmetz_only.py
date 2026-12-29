"""Evaluate the final Steinmetz-only NuCLR checkpoint with the matched joint protocols.

The four-region classifier trains on seven mice and tests on three. For visual
areas, each fold trains on the other eight mice with visual labels. The three
SSL-naive mice contribute a subset of those out-of-fold predictions. VISl
occurs only in the SSL-naive mice so a seven-mouse visual probe is undefined.
"""

import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from scripts.evaluate_steinmetz_regions import (
    FOUR, SPEC, VIS, fit, leave_mouse_out, predict, report, target_data,
)
from scripts.transfer_steinmetz_vis import DATA_SHA, check, load_units


JOINT_JOB = "288c1232cb3249b5b6be114299ee8d77"
JOINT_SHA = "f87014086ab613806b466be1e6639270943f7ae123704925a7d80d953c7e555c"
CHECKPOINTS = "nuclr-steinmetz-only-s42-50k-checkpoints"
EMBEDDINGS = "nuclr-steinmetz-only-s42-embeddings"


def validate_training(summary, training, probes, test_mice):
    """Verify a completed checkpoint and the exact source probes before inference."""
    check(summary["state"] == "complete" and summary["seed"] == 42
          and summary["epoch"] == summary["target_epochs"] > 0
          and summary["train_step"] == summary["epoch"] * summary["steps_per_epoch"]
          and summary["train_step"] > 0 and summary["target_steps"] > 0,
          "Expected the completed Steinmetz seed 42 run")
    check(summary["checkpoint_ids"][str(summary["epoch"])] == summary["checkpoint_id"],
          "Final checkpoint ID differs from the training inventory")
    config = training["config"]
    model = config["model"]
    check(training["model"] == "nuclr" and config["seed"] == 42
          and training["run_id"] == summary["run_id"]
          and training["completed_epochs"] == summary["epoch"]
          and training["train_step"] == summary["train_step"], "Checkpoint metadata mismatch")
    expected = dict(dim=256, ctx_duration=20, bin_size=0.02, latent_step=1,
                    st_layers=4, t_layers=2, self_heads=4, dim_head=64)
    check(all(model[k] == v for k, v in expected.items()) and not model.get("rate_separation", False),
          "Wrong NuCLR architecture")
    split = config["data_provenance"]["split_manifest"]
    parts = split["partitions"]
    check(sorted(split["test_mice"]) == sorted(test_mice) and not parts["eval"]
          and len(parts["pretrain"]) == 1, "Unexpected SSL split")
    group = parts["pretrain"][0]
    expected_probes = sorted(p for p in probes if p.partition("_")[0] not in test_mice)
    check(group["dataset_id"] == "steinmetz_2019_probes"
          and sorted(group["sessions"]) == expected_probes, "Wrong SSL training probes")
    return dict(seed=42, epoch=summary["epoch"], step=summary["train_step"],
                run_id=summary["run_id"], checkpoint_id=summary["checkpoint_id"])


def extract(args, output, store, spec):
    from scripts.extract_steinmetz import DATASET, make_registry, verify_collection, verify_source
    from src.artifacts.multi_extract import extract_many
    from src.artifacts.store import write_json

    registry_path = output / "registry.json"
    registry = make_registry(args.processed.resolve(), registry_path)
    units, bounds, counts = verify_source(registry, DATA_SHA)
    check((counts["probes"], counts["clusters"], counts["windows"]) == (92, 48661, 14871),
          "Unexpected probe population or sampling windows")
    summary = json.loads(args.summary.read_text())
    cid = summary["checkpoint_id"]
    training = store.read("checkpoints", cid, verify=True)["recipe"]["training"]
    entry = validate_training(summary, training, units, spec["test_mice"])
    label = f"steinmetz-only-s42-e{entry['epoch']}"
    item = dict(entry, path=str(store.checkpoint_path(cid)), family="NuCLR",
                rate_separation=False, label=label)
    job = os.environ.get("EDEN_JOB_ID", output.parent.name)
    work = store.root / ".working/extraction" / f"{label}-{job}-{cid[:16]}"
    config = dict(registry=str(registry_path), store=str(store.root), work_directory=str(work),
                  output="unit_mean", step_seconds=20.0, checkpoints=[item],
                  datasets=[dict(dataset_id=DATASET, sessions="all", split="eval")])
    write_json(output / "extraction.json", config)
    print("Verified checkpoint and inputs", entry, counts, flush=True)
    result, = extract_many(config, device="cuda", workers=args.workers,
                           batch_windows=32, max_batch_units=16000)
    aid = result["collection_id"]
    verify_collection(store, aid, cid, units, bounds)
    write_json(output / "embeddings.json", dict(**result, **counts, checkpoint_id=cid, dimension=256,
                                               seed=42, step=entry["step"], manifest_sha256=DATA_SHA))
    return entry, aid


def fit_calls(x, mice, areas, labels, test):
    """Fit exactly one four-class and nine visual-area probes."""
    heads = {}
    visual = np.isin(areas, VIS)
    calls = np.full(len(labels), "", dtype="<U8")
    visual_indices = np.flatnonzero(visual)
    for mouse, train, held in leave_mouse_out(mice[visual], areas[visual], VIS):
        rows, query = visual_indices[train], visual_indices[held]
        model = fit(x[rows], areas[rows], VIS, heads, "vis_exclude_" + mouse)
        calls[query] = predict(model, x[query])
    four_calls = np.full(len(labels), "", dtype="<U8")
    model = fit(x[~test], labels[~test], FOUR, heads, "steinmetz_seven")
    four_calls[test] = predict(model, x[test])
    return heads, calls, four_calls


def scores(mice, areas, labels, test, calls, four_calls):
    visual = np.isin(areas, VIS)
    subset = visual & test
    check(np.array_equal(visual, calls != "") and np.array_equal(test, four_calls != ""),
          "Unexpected prediction coverage")
    return {
        "visual_lomo": report(areas[visual], calls[visual], VIS, mice[visual]),
        "visual_lomo_three": report(areas[subset], calls[subset], VIS, mice[subset]),
        "steinmetz_three": report(labels[test], four_calls[test], FOUR, mice[test]),
    }


def reference_calls(rows, assignments):
    """Join the published joint calls by identity, independently of shard order."""
    by_id = {}
    for row in rows:
        uid = row["id"]
        check(uid not in by_id, f"Duplicate reference ID: {uid}")
        by_id[uid] = row
    vis, stz = [], []
    for uid, mouse, area, label, split in assignments:
        row = by_id.pop(uid, None)
        check(row is not None and (row["mouse"], row["area"], row["label"], row["split"])
              == (mouse, area, label, split), f"Reference mismatch: {uid}")
        vis.append(row["vis_lomo"])
        stz.append(row["stz"])
    check(not by_id, "Extra reference IDs")
    return np.asarray(vis), np.asarray(stz)


def evaluate(store, entry, aid, spec, processed, output, joint=None):
    from src.artifacts.store import file_digest

    # Reuse the exact target join, assignment hash and unit-mean checks from the joint run.
    data = target_data(store, entry, dict(spec, steinmetz={"only": aid}),
                       load_units(processed, file_digest), "only")
    x, ids, mice, areas, labels, split = data
    test = split == "test"
    visual = np.isin(areas, VIS)
    check(len(ids) == 19872 and test.sum() == 7137 and visual.sum() == 4746
          and (visual & test).sum() == 2026 and len(np.unique(mice[visual])) == 9
          and len(np.unique(mice[~test])) == 7 and set(mice[test]) == set(spec["test_mice"])
          and not set(mice[test]) & set(mice[~test]), "Steinmetz cohort changed")
    result = dict(**entry, target_id=aid, split=spec["split"], split_sha256=spec["split_sha256"],
                  assignment_sha256=spec["expected_assignment_sha256"], test_mice=spec["test_mice"],
                  probe=dict(scaler="training-only StandardScaler", penalty="l2", C=1.0,
                             class_weight="balanced", solver="newton-cg", max_iter=1000),
                  visual_lomo_three_protocol=(
                      "Out-of-fold calls on the three mice excluded from Steinmetz-only pretraining. "
                      "Each probe trained on the other eight VIS mice."))
    if joint is not None:
        check(file_digest(joint) == JOINT_SHA, "Expected joint seed 42 E14 predictions")
        with gzip.open(joint, "rt", newline="") as stream:
            ref = reference_calls(csv.DictReader(stream), zip(ids, mice, areas, labels, split, strict=True))
        result["joint_reference"] = dict(
            job_id=JOINT_JOB, predictions_sha256=JOINT_SHA, seed=42, epoch=14, step=51212,
            target_id=spec["steinmetz"]["42-14"], scores=scores(mice, areas, labels, test, *ref))
    heads, calls, four_calls = fit_calls(x, mice, areas, labels, test)
    check(len(heads) == 50, "Expected ten complete probe parameter sets")
    result["scores"] = scores(mice, areas, labels, test, calls, four_calls)
    np.savez_compressed(output / "heads.npz", **heads)
    with gzip.open(output / "predictions.csv.gz", "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "mouse", "area", "label", "split", "vis_lomo", "stz"))
        writer.writerows(zip(ids, mice, areas, labels, split, calls, four_calls, strict=True))
    return result


def main():
    from threadpoolctl import threadpool_limits
    from src.artifacts.store import ArtifactStore, file_digest, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True, help="Completed training summary.json")
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--joint-predictions", type=Path, help="Original joint predictions-42-14.csv.gz")
    args = parser.parse_args()
    output = Path(os.environ["EDEN_OUTPUT_DIR"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    store = ArtifactStore(args.store)
    spec = json.loads(SPEC.read_text())
    entry, aid = extract(args, output, store, spec)
    stamp = {k: entry[k] for k in ("seed", "epoch", "step")}
    inputs = [dict(collectionId="nuclr-artifact-steinmetz-2019-sorted-v2", versionId=DATA_SHA),
              dict(collectionId=CHECKPOINTS, versionId=entry["checkpoint_id"])]
    outputs = [dict(**stamp, kind="embeddings", path="embeddings.json",
                    collectionId=EMBEDDINGS, versionId=aid)]
    write_json(output / "eden-artifacts.json", dict(inputs=inputs, outputs=outputs))
    with threadpool_limits(limits=1):
        result = evaluate(store, entry, aid, spec, args.processed, output, args.joint_predictions)
    result["training_summary_sha256"] = file_digest(args.summary)
    write_json(output / "summary.json", result)
    for name, kind in (("summary.json", "metrics"), ("predictions.csv.gz", "predictions"),
                       ("heads.npz", "heads")):
        outputs.append(dict(**stamp, kind=kind, path=name, versionId=file_digest(output / name)))
    write_json(output / "eden-artifacts.json", dict(inputs=inputs, outputs=outputs))
    print("Verified", {k: v["macro_f1"] for k, v in result["scores"].items()}, flush=True)


if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
    with tempfile.TemporaryDirectory(prefix="stz-", dir="/tmp") as tmp:
        tempfile.tempdir = os.environ["TMPDIR"] = tmp
        main()
