"""Extract full-population IBL pretraining means for joint NuCLR transfer probes."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import h5py
import numpy as np

from scripts.extract_steinmetz import PLAN, check, checkpoint
from src.artifacts.store import ArtifactStore, digest, file_digest, write_json
from src.datasets.allen_sessions import AllenRegistry, windows


CONFIGS = PLAN.parents[1]
REGISTRY = CONFIGS / "registries/parcc_ibl_probe_qc.json"
SPLIT = CONFIGS / "splits/ibl_pretrain_neural_qc.json"
JOINT_SPLIT = CONFIGS / "splits/allen_ibl_inductive_pretrain_probe_qc.json"
DATASET = "ibl_brain_wide_bench_2026"
INPUTS = "nuclr-checkpoints-joint-150k-triton-s43-s44"
OUTPUTS = "nuclr-ibl-joint-triton-transfer-s43-s44"


def training_sessions():
    split = json.loads(SPLIT.read_text())["partitions"]
    joint = json.loads(JOINT_SPLIT.read_text())["partitions"]
    for name, size in (("pretrain", 391), ("eval", 29)):
        selected = [entry for entry in joint[name] if entry["dataset_id"] == DATASET]
        check(len(selected) == 1 and selected == split[name], f"Wrong IBL {name} split")
        ids = selected[0]["sessions"]
        check(len(ids) == len(set(ids)) == size, f"Incomplete IBL {name} split")
    sessions = sorted(split["pretrain"][0]["sessions"])
    check(set(sessions).isdisjoint(split["eval"][0]["sessions"]), "Held-out session leakage")
    return sessions


def source_metadata(sessions):
    registry = AllenRegistry(REGISTRY)
    spec = registry.spec(DATASET)
    check(spec["probe_qc"] == "exclude_fail" and "unit_regions" not in spec
          and spec["region_key"] == "region_allen", "Unexpected population policy")
    expected = {}
    units = probe_windows = 0
    for session in sessions:
        desc = registry.describe(DATASET, session)
        rows = desc["rows"]
        bounds = list(windows(desc["intervals"], 20.0, 20.0))
        check(len(rows) >= 2 and bounds, f"No valid input for {session}")
        check(all(r["qc_neural"] in ("PASS", "WARNING") for r in rows), f"Bad QC: {session}")
        units += len(rows)
        probe_windows += len({r["probe_id"] for r in rows}) * len(bounds)
        expected[session] = (len(rows), digest(rows), bounds)
    check((units, probe_windows) == (50639, 126550), "Unexpected IBL training coverage")
    return expected, dict(sessions=len(sessions), units=units, probe_windows=probe_windows)


def verify_collection(store, aid, item, expected):
    recipe = store.read("collections", aid, verify=True)["recipe"]
    check(recipe["checkpoint_id"] == item["checkpoint_id"], "Wrong encoder")
    check(recipe["output"] == "unit_mean" and recipe["representation"] == "encoder"
          and recipe["normalization"] == "none" and recipe["device"] == "cuda"
          and recipe["dtype"] == "bfloat16"
          and recipe["population"] == "all_source_units_grouped_by_probe_no_dropout",
          "Wrong extraction policy")
    root = store.path("collections", aid)
    index = json.loads((root / "index.json").read_text())
    check(index["dimension"] == 256, "Unexpected embedding dimension")
    check([s["session_id"] for s in index["sessions"]] == list(expected), "Wrong session coverage")
    for shard in index["sessions"]:
        sid = shard["session_id"]
        n, row_digest, bounds = expected[sid]
        check(shard["dataset_id"] == DATASET and shard["split"] == "pretrain"
              and shard["units"] == n and shard["windows"] == len(bounds), f"Bad index: {sid}")
        folder = root / shard["shard"]
        rows = json.loads((folder / "units.json").read_text())
        for row in rows:
            rate = row.pop("firing_rate_hz")
            check(row.pop("split") == "pretrain" and np.isfinite(rate) and rate >= 0,
                  f"Bad unit metadata: {sid}")
        check(digest(rows) == row_digest, f"Changed source unit identities or order: {sid}")
        times = json.loads((folder / "windows.json").read_text())
        check([(t["start"], t["end"]) for t in times] == bounds, f"Window mismatch: {sid}")
        with h5py.File(folder / "embeddings.h5", "r") as handle:
            values = handle["unit_mean"][:]
            counts = handle["observation_count"][:]
        check(values.shape == (n, 256) and np.isfinite(values).all(), f"Bad means: {sid}")
        check(counts.shape == (n,) and np.all(counts == len(bounds)), f"Missing observations: {sid}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    args = parser.parse_args()
    output = Path(os.environ["EDEN_OUTPUT_DIR"])
    store = ArtifactStore(args.store)
    items = []
    for spec in json.loads(PLAN.read_text())["checkpoints"]:
        if spec["seed"] in (43, 44):
            item = checkpoint(store, spec)
            item["label"] = f"ibl-pretrain-joint-s{item['seed']}-e{item['epoch']}"
            items.append(item)
    check(sorted((i["seed"], i["epoch"]) for i in items) == [(43, 14), (43, 41), (44, 14), (44, 41)],
          "Incomplete joint checkpoint grid")
    sessions = training_sessions()
    expected, counts = source_metadata(sessions)
    print("VERIFIED", counts, flush=True)
    provenance = dict(split_sha256=file_digest(SPLIT), registry_sha256=file_digest(REGISTRY))
    key = digest([provenance, [item["checkpoint_id"] for item in items]])
    work = store.root / ".working/extraction" / f"ibl-joint-transfer-{key[:16]}"
    config = dict(registry=str(REGISTRY), store=str(store.root), work_directory=str(work),
                  output="unit_mean", step_seconds=20.0, checkpoints=items,
                  datasets=[dict(dataset_id=DATASET, sessions=sessions, split="pretrain")])
    write_json(output / "extraction.json", config)
    from src.artifacts.multi_extract import extract_many

    results = extract_many(config, device="cuda", workers=4, batch_windows=64, max_batch_units=16000)
    receipts, collections = [], []
    for item, result in zip(items, results, strict=True):
        check(item["label"] == result["label"] and item["epoch"] == result["epoch"],
              "Unexpected collection order")
        aid = result["collection_id"]
        verify_collection(store, aid, item, expected)
        record = {**result, **{k: item[k] for k in ("seed", "run_id", "step", "checkpoint_id")}}
        collections.append(record)
        name = item["label"] + ".json"
        write_json(output / name, {**record, **counts, **provenance, "dimension": 256})
        receipts.append(dict(collectionId=OUTPUTS, versionId=aid, kind="embeddings", path=name,
                             seed=item["seed"], epoch=item["epoch"], step=item["step"]))
        print(f"VERIFIED {item['label']} {aid}", flush=True)
    write_json(output / "summary.json", dict(**counts, **provenance, dimension=256,
                                             collections=collections))
    inputs = [dict(collectionId=INPUTS, versionId=item["checkpoint_id"]) for item in items]
    write_json(output / "eden-artifacts.json", dict(inputs=inputs, outputs=receipts))
    print("COMPLETE", len(collections), counts, flush=True)


if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
    with tempfile.TemporaryDirectory(prefix="ibl-", dir="/tmp") as tmp:
        tempfile.tempdir = os.environ["TMPDIR"] = tmp
        main()
