"""Extract NuCLR unit means on the probe-split Steinmetz release."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import tempfile

import h5py
import numpy as np

from src.artifacts.store import ArtifactStore, digest, file_digest, write_json
from src.datasets.allen_sessions import AllenRegistry, windows


DATASET = "steinmetz_2019_probes"
PLAN = Path(__file__).resolve().parents[1] / "configs/extraction/steinmetz_joint.json"
SINGLE_PLAN = PLAN.with_name("steinmetz_single_50k.json")
REPEAT_PLAN = PLAN.with_name("steinmetz_single_repeats.json")
REPEAT_SOURCES = {"vb-only": "nuclr-checkpoints-8zqz0ko7",
                  "ibl-only": "nuclr-checkpoints-ibl-only-50k-triton-s43-s44"}
VISUAL = {"VISp", "VISam", "VISpm", "VISl", "VISrl"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def make_registry(root, path):
    spec = {"directory": DATASET, "session_id_format": "steinmetz_probe",
            "subject_namespace": "steinmetz", "probe_key": "probe_id",
            "region_key": "brain_area", "domain": "domain"}
    write_json(path, {"schema_version": 1, "root": str(root), "datasets": {DATASET: spec}})
    return AllenRegistry(path)


def row_keys(rows):
    return [(row["unit_id"], row["probe_id"], row["brain_region"]) for row in rows]


def verify_source(registry, expected_digest):
    root = registry.root
    path = root / "manifest.json"
    check(file_digest(path) == expected_digest, "Wrong preprocessing manifest")
    info = json.loads(path.read_text())
    hashes = {path.replace("\\", "/"): value for path, value in info["sha256"].items()}
    table = root / "units.csv"
    check(file_digest(table) == hashes[table.name], "Changed unit table")
    units = defaultdict(list)
    with table.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            group = units[row["probe"]]
            check(len(group) == int(row["local_unit"]), "Unexpected local unit order")
            group.append((row["unit_id"], row["source_probe"], row["brain_area"]))
    sessions = registry.sessions(DATASET)
    check(len(sessions) == info["probes"] and set(sessions) == set(units), "Probe coverage mismatch")
    bounds = {}
    for name in sessions:
        source = registry.path(DATASET, name)
        check(file_digest(source) == hashes[source.relative_to(root).as_posix()],
              f"Changed probe file: {name}")
        desc = registry.describe(DATASET, name)
        check(row_keys(desc["rows"]) == units[name], f"Source unit mapping mismatch: {name}")
        bounds[name] = list(windows(desc["intervals"], 20.0, 20.0))
        check(len(units[name]) >= 2 and bounds[name], f"No valid NuCLR input: {name}")
    areas = Counter(area for group in units.values() for _, _, area in group)
    check(sum(areas.values()) == info["clusters"], "Unexpected cluster count")
    counts = {k: info[k] for k in ("mice", "sessions", "probes", "clusters")}
    counts.update(windows=sum(map(len, bounds.values())), shared_areas={a: areas[a] for a in sorted(VISUAL)})
    return units, bounds, counts


def checkpoint(store, item):
    cid = item["checkpoint_id"]
    recipe = store.read("checkpoints", cid, verify=False)["recipe"]
    training = recipe["training"]
    family = item.get("family", "joint")
    if "checkpoint_sha256" in item:
        check(recipe["checkpoint_sha256"] == item["checkpoint_sha256"], f"Wrong payload: {cid}")
    path = store.checkpoint_path(cid)  # Resolves legacy locations and verifies the payload digest.
    if family == "ibl-only" and item["seed"] == 42:
        # The legacy E45 manifest records only the epoch, family and run directory.
        import torch

        check(training["completed_epochs"] == item["epoch"], f"Wrong manifest epoch: {cid}")
        raw = torch.load(path, map_location="cpu", weights_only=False)
        observed = (raw["cfg"]["seed"], raw["run_id"], raw["epoch"] + 1, raw["train_step"])
    else:
        observed = (training["config"]["seed"], training["run_id"], training["completed_epochs"],
                    training["train_step"])
    check(observed == tuple(item[k] for k in ("seed", "run_id", "epoch", "step")),
          f"Checkpoint metadata mismatch: {cid}")
    label = f"steinmetz-{family}-s{item['seed']}-e{item['epoch']}"
    return dict(item, label=label, path=str(path), family=family, rate_separation=False)


def verify_collection(store, collection_id, checkpoint_id, units, bounds):
    recipe = store.read("collections", collection_id)["recipe"]
    check(recipe["checkpoint_id"] == checkpoint_id, "Wrong encoder")
    root = store.path("collections", collection_id)
    index = json.loads((root / "index.json").read_text())
    check(index["dimension"] == 256, "Unexpected embedding dimension")
    check([s["session_id"] for s in index["sessions"]] == sorted(units), "Incomplete coverage")
    for shard in index["sessions"]:
        name = shard["session_id"]
        folder = root / shard["shard"]
        rows = json.loads((folder / "units.json").read_text())
        check(row_keys(rows) == units[name], f"Output unit mapping mismatch: {name}")
        times = json.loads((folder / "windows.json").read_text())
        check([(w["start"], w["end"]) for w in times] == bounds[name], f"Wrong windows: {name}")
        with h5py.File(folder / "embeddings.h5", "r") as f:
            values = f["unit_mean"][:]
            counts = f["observation_count"][:]
            check(values.shape == (len(rows), 256) and np.isfinite(values).all(),
                  f"Invalid embeddings: {name}")
            check(counts.shape == (len(rows),) and np.all(counts == len(times)),
                  f"Wrong observation count: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Processed Steinmetz directory")
    parser.add_argument("--store", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--single-50k", action="store_true",
                      help="Use VB-only, VC-only and IBL-only seed 42 near 50k steps")
    mode.add_argument("--single-region-repeats", action="store_true",
                      help="Extract VB E112 and IBL E45 seeds 43 and 44, then fit the four-region probes")
    parser.add_argument("--epochs", type=int, nargs="+", choices=(14, 41), help="Joint epochs")
    parser.add_argument("--seeds", type=int, nargs="+", choices=(42, 43, 44))
    args = parser.parse_args()
    plan = json.loads(PLAN.read_text())
    if args.single_region_repeats:
        if args.epochs or args.seeds:
            parser.error("--single-region-repeats uses fixed epochs and seeds 43 and 44")
        selected = json.loads(REPEAT_PLAN.read_text())["checkpoints"]
        expected = {(f, s, e, t) for f, e, t in (("vb-only", 112, 50176), ("ibl-only", 45, 49950))
                    for s in (43, 44)}
        check(len(selected) == 4 and {(i["family"], i["seed"], i["epoch"], i["step"])
                                      for i in selected} == expected, "Wrong repeat grid")
        output_collection = "nuclr-embeddings-steinmetz-single-10m"
    elif args.single_50k:
        if args.epochs or args.seeds not in (None, [42]):
            parser.error("--single-50k uses fixed epochs and seed 42")
        selected = json.loads(SINGLE_PLAN.read_text())["checkpoints"]
        check([(i["family"], i["seed"]) for i in selected] ==
              [("vb-only", 42), ("vc-only", 42), ("ibl-only", 42)], "Wrong single-dataset plan")
        output_collection = "nuclr-embeddings-steinmetz-single-10m"
    else:
        seeds, epochs = args.seeds or [42, 43, 44], args.epochs or [14, 41]
        selected = [i for i in plan["checkpoints"] if i["seed"] in seeds and i["epoch"] in epochs]
        check(len(selected) == len(seeds) * len(epochs), "Incomplete checkpoint grid")
        output_collection = "nuclr-embeddings-steinmetz-joint-10m"
    output = Path(os.environ["EDEN_OUTPUT_DIR"])
    registry_path = output / "registry.json"
    registry = make_registry(args.root.resolve(), registry_path)
    units, bounds, counts = verify_source(registry, plan["manifest_sha256"])
    print("VERIFIED", counts, flush=True)
    store = ArtifactStore(args.store)
    items = [checkpoint(store, item) for item in selected]
    key = digest([plan["manifest_sha256"], [item["checkpoint_id"] for item in items]])
    work = store.root / ".working/extraction" / f"steinmetz-{key[:16]}"
    config = {"registry": str(registry_path), "store": str(store.root), "work_directory": str(work),
              "output": "unit_mean", "step_seconds": 20.0, "checkpoints": items,
              "datasets": [{"dataset_id": DATASET, "sessions": "all", "split": "eval"}]}
    write_json(output / "extraction.json", config)
    from src.artifacts.multi_extract import extract_many

    results = extract_many(config, device="cuda", workers=4, batch_windows=32, max_batch_units=16000)
    receipts = []
    for item, result in zip(items, results, strict=True):
        check(item["label"] == result["label"], "Unexpected collection order")
        aid = result["collection_id"]
        verify_collection(store, aid, item["checkpoint_id"], units, bounds)
        receipt = {k: item[k] for k in ("seed", "epoch", "step")}
        name = item["label"] + ".json"
        write_json(output / name, {**result, **receipt, **counts, "checkpoint_id": item["checkpoint_id"],
                                   "manifest_sha256": plan["manifest_sha256"], "dimension": 256})
        receipts.append(dict(receipt, versionId=aid, kind="embeddings", path=name,
                             collectionId=output_collection))
        print(f"VERIFIED {item['label']} {aid}", flush=True)
    write_json(output / "summary.json", dict(counts, dimension=256, collections=results))
    inputs = [{"collectionId": "nuclr-artifact-steinmetz-2019-sorted-v2",
               "versionId": plan["manifest_sha256"]}]
    for item in items:
        if args.single_region_repeats:
            collection = REPEAT_SOURCES[item["family"]]
        elif item["seed"] == 42:
            collection = f"nuclr-checkpoints-{item['run_id']}"
        else:
            collection = "nuclr-checkpoints-joint-150k-triton-s43-s44"
        inputs.append({"collectionId": collection, "versionId": item["checkpoint_id"]})
    write_json(output / "eden-artifacts.json", {"inputs": inputs, "outputs": receipts})
    if args.single_region_repeats:
        from scripts.evaluate_steinmetz_single import evaluate_repeats

        metrics = evaluate_repeats(store, selected, receipts, args.root, output)
        write_json(output / "eden-artifacts.json", {"inputs": inputs, "outputs": receipts + metrics})
    print("COMPLETE", len(results), counts, flush=True)


if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
    # Keep worker sockets below the Unix-domain path length limit.
    with tempfile.TemporaryDirectory(prefix="stz-", dir="/tmp") as tmp:
        tempfile.tempdir = os.environ["TMPDIR"] = tmp
        main()
