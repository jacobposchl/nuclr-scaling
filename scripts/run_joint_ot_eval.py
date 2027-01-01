"""Evaluate two Joint E41 encoders on one matched inference pass."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import tempfile
import time

import numpy as np

from src.datasets.stimulus_pairs import VB, VC


ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs/registries/parcc_allen_ibl_probe_qc.json"
SPLIT = ROOT / "configs/splits/allen_ibl_inductive_pretrain_probe_qc.json"
IBL = "ibl_brain_wide_bench_2026"
STZ = "steinmetz_2019_probes"
CHECKPOINTS = {
    "joint": "88e7a9c82a48fdb929016689fae233722e454a43c964e7d0ae683b017ee73625",
    "ot": "f75507ea55163d010a2892140c518ab810c38a0e5fb48ab8a543d91425cf814f",
}
DATA_SHA = "c079f801eb5105f626b7d8a287e8d7ad8857aff178d0c1364681dd2a8226e297"
EXPECTED = {(VB, "pretrain"): 88, (VC, "pretrain"): 42, (IBL, "pretrain"): 391,
            (VB, "eval"): 15, (VC, "eval"): 16, (IBL, "eval"): 29, (STZ, "eval"): 92}
OPTIONS = dict(device="cuda", workers=12, batch_windows=64, max_batch_units=16000)
ORIGINAL_JOB = "e2a2c28194dc46709597f6ab71cfd5aa"
ORIGINAL_SOURCE = "ce85bf3aab5e1c0f7e1985974b630ba7b20a67e8cc8291656abda6814849e594"
ORIGINAL_DRIVER = "eaaa2eb0e3488322c13a9151c64eeae35648b7802b804729aa076bf3915d8099"


def require(condition, what):
    if not condition:
        raise ValueError(what)


class ExtraMeans:
    """Reduce the regular probe grid and overlapping mixing grid separately."""

    def __init__(self, bounds, standard, masks):
        self.bounds = list(bounds)
        primary = set(standard)
        self.keep = np.array([w in primary for w in bounds], dtype=bool)
        require([w for w, k in zip(bounds, self.keep) if k] == list(standard),
                "Probe grid is not nested in the mixing grid")
        require("full" in masks and masks["full"].all(), "Missing session mean")
        for name, mask in masks.items():
            require("/" not in name and mask.dtype == bool and mask.shape == self.keep.shape
                    and mask.any(), f"Invalid mask for {name}")
        self.masks = masks
        self.sums = {}
        self.seen = Counter()

    def add(self, key, offset, z, primary):
        require(offset == self.seen[key], "Wrong window order")
        if key not in self.sums:
            self.sums[key] = {name: np.zeros_like(primary) for name in self.masks}
        for i, values in enumerate(z, offset):
            if self.keep[i]:
                primary += values
            for name, mask in self.masks.items():
                if mask[i]:
                    self.sums[key][name] += values
        self.seen[key] += len(z)

    def save(self, key, handle):
        require(self.seen[key] == len(self.bounds), "Incomplete stimulus means")
        group = handle.create_group("mixing")
        for name, total in self.sums[key].items():
            count = int(self.masks[name].sum())
            item = group.create_dataset(name, data=total / count)
            item.attrs["windows"] = count


def groups(registry, dataset, sid, desc, standard):
    if dataset not in (VB, VC):
        return None
    from src.datasets.allen_sessions import windows
    from scripts.eval_ot_mixing import window_groups
    bounds = list(windows(desc["intervals"], 20., 10., cover_end=True))
    return ExtraMeans(bounds, standard, window_groups(registry, dataset, sid, desc, bounds))


def check_files(args):
    from src.artifacts.store import file_digest
    from scripts.prepare_joint_ot import REGISTRY_SHA, SPLIT_SHA
    files = {
        REGISTRY: REGISTRY_SHA, SPLIT: SPLIT_SHA, args.processed / "manifest.json": DATA_SHA,
        args.atlas: "63654b8d35c7c1b5665636b645da774776ee8263658192f5dca1e815095e9147",
        args.vc_labels: "b4f3b8e11ec03afb74a8d2013b2eb5cb8a7b19d7a07d79f008c2a1c7b8e6f163",
    }
    for path, digest in files.items():
        require(file_digest(path) == digest, f"Input checksum mismatch for {path.name}")
    return {p.name: h for p, h in files.items()}


def configure(args, store, out):
    from src.artifacts.collections import expand_selection
    from src.artifacts.store import file_digest, write_json
    from src.datasets.allen_sessions import AllenRegistry
    from src.datasets.allen_vc_optotagging import load_label_lookup
    from scripts import eval_ot_mixing

    require(len(load_label_lookup(args.vc_labels.parent)) > 0, "Missing VC label table")
    spec = json.loads(REGISTRY.read_text())
    spec["datasets"][STZ] = dict(directory=str(args.processed / STZ), release="steinmetz_2019",
                                 session_id_format="steinmetz_probe", subject_namespace="steinmetz",
                                 probe_key="probe_id", region_key="brain_area", domain="domain")
    path = out / "registry.json"
    write_json(path, spec)
    registry = AllenRegistry(path)
    require(file_digest(registry.path(VC, "816200189")) ==
            "ee5c2cd6d3fed168c624a14a0238b269a7ada1f1f38afafd6b920d043628ad09",
            "VC session 816200189 must use the corrected recording")
    parts = json.loads(SPLIT.read_text())["partitions"]
    datasets = [dict(d, split=key) for key in ("pretrain", "eval") for d in parts[key]]
    datasets.append(dict(dataset_id=STZ, sessions="all", split="eval"))
    selection = expand_selection(registry, datasets)
    require(Counter((s["dataset_id"], s["split"]) for s in selection) == EXPECTED, "Wrong session counts")
    models = []
    for label, cid in CHECKPOINTS.items():
        ckpt = store.checkpoint_path(cid, verify=True)
        models.append(dict(label=label, checkpoint_id=cid, epoch=41, path=str(ckpt), rate_separation=False))
    work = store.root / ".working" / "ot-e41-comparison" / os.environ["EDEN_JOB_ID"]
    return dict(checkpoints=models, registry=str(path), datasets=datasets, store=str(store.root),
                work_directory=str(work), output="unit_mean", step_seconds=20,
                extra_means_recipe=dict(datasets=[VB, VC], stride=10, cover_interval_end=True,
                                        method=file_digest(eval_ot_mixing.__file__), driver=file_digest(__file__)))


def paired_sessions(store, ids):
    import h5py
    folders = {k: store.path("collections", v) for k, v in ids.items()}
    indices = {k: json.loads((p / "index.json").read_text())["sessions"] for k, p in folders.items()}
    require(indices["ot"] == indices["joint"], "Unpaired session index")
    require(Counter((s["dataset_id"], s["split"]) for s in indices["ot"]) == EXPECTED, "Missing sessions")
    for s in indices["joint"]:
        dirs = {k: root / s["shard"] for k, root in folders.items()}
        for filename in ("windows.json", "units.json"):
            require((dirs["ot"] / filename).read_bytes() == (dirs["joint"] / filename).read_bytes(),
                    "Window or unit identities differ across encoders")
        if s["dataset_id"] not in (VB, VC):
            continue
        rows = json.loads((dirs["joint"] / "units.json").read_text())
        means = {}
        for k, folder in dirs.items():
            with h5py.File(folder / "embeddings.h5", "r") as handle:
                means[k] = {g: a[:] for g, a in handle["mixing"].items()}
        yield dict(dataset=s["dataset_id"], sid=s["session_id"], held_out=s["split"] == "eval",
                   rows=rows, means=means)


def run(args):
    from src.artifacts.store import ArtifactStore, file_digest
    from src.artifacts.lifecycle import atomic_json
    from src.artifacts.multi_extract import extract_many
    from scripts import eval_ot_mixing, eval_ot_steinmetz, eval_ot_transfer
    from threadpoolctl import threadpool_limits
    import torch

    started = time.monotonic()
    partition = "b200-mig45" if args.resume_paired else "dgx-b200"
    require(os.environ.get("SLURM_JOB_PARTITION") == partition and torch.cuda.device_count() == 1
            and re.fullmatch("[0-9a-f]{32}", os.environ["EDEN_JOB_ID"]), "Expected one designated Eden GPU")
    out = Path(os.environ["EDEN_OUTPUT_DIR"])
    store = ArtifactStore(args.store)
    files = check_files(args)
    config = configure(args, store, out)
    options = OPTIONS.copy()
    if args.resume_paired:
        options["workers"] = 5
        old = Path(config["work_directory"]).parent / ORIGINAL_JOB
        config["resume_paired"] = dict(root=str(old), source=ORIGINAL_SOURCE, driver=ORIGINAL_DRIVER)
    inputs = [dict(collectionId="nuclr-checkpoints-gy8rikh7", versionId=CHECKPOINTS["joint"]),
              dict(collectionId="nuclr-joint-ot-e41-s42-checkpoints", versionId=CHECKPOINTS["ot"]),
              dict(collectionId="nuclr-artifact-steinmetz-2019-sorted-v2", versionId=DATA_SHA)]
    print("OT_EVAL inputs verified, starting paired inference", flush=True)
    published = extract_many(config, **options, extra_means=groups)
    ids = {item["label"]: item["collection_id"] for item in published}
    require(ids.keys() == CHECKPOINTS.keys() and len(set(ids.values())) == 2, "Bad collections")
    payload = dict(checkpoints=CHECKPOINTS, input_hashes=files, collections=ids, options=options)
    if args.resume_paired:
        reused = json.loads((Path(config["work_directory"]) / "adopted.json").read_text())
        payload["resumed_from"] = dict(job=ORIGINAL_JOB, pairs=reused["pairs"])

    def save(stage):
        payload.update(stage=stage, seconds=time.monotonic()-started)
        json.dumps(payload, allow_nan=False)
        path = out / "summary.json"
        atomic_json(path, payload)
        version = file_digest(path)
        atomic_json(out / "eden-artifacts.json", dict(inputs=inputs, outputs=[
            dict(kind="metadata", versionId=version, path=path.name)]))
        print(f"OT_EVAL {stage} {version} seconds={payload['seconds']:.0f}", flush=True)

    save("inference")
    torch.cuda.empty_cache()
    payload["mixing"] = eval_ot_mixing.evaluate_mixing(list(paired_sessions(store, ids)), reference="joint")
    save("mixing")
    with threadpool_limits(limits=4):
        stz = payload["steinmetz"] = {}
        for key, cid in ids.items():
            stz[key] = eval_ot_steinmetz.evaluate(store, cid, cid, CHECKPOINTS[key], out / "steinmetz" / key)
            for scores in stz[key]["probes"].values():
                scores.pop("mouse_auroc_ovr")
        require(stz["joint"]["coverage"] == stz["ot"]["coverage"], "Steinmetz cohort mismatch")
        save("steinmetz")
        transfer = payload["transfer"] = {}
        for key, cid in ids.items():
            transfer[key] = eval_ot_transfer.evaluate(store, cid, Path(config["registry"]),
                                                      args.atlas, args.vc_labels, out / "transfer" / key,
                                                      options["workers"])
        for field in ("cohort_sha256", "vc_labels_sha256"):
            require(transfer["joint"].get(field) == transfer["ot"].get(field), "Transfer cohort mismatch")
        save("transfer")
        for key, record in transfer.items():
            require(record["checkpoint_id"] == CHECKPOINTS[key], "Wrong probe checkpoint")
            require(len(record["continuous"]) == 24 and len(record["classification"]) == 12,
                    f"Incomplete transfer analysis for {key}: {record['warnings']}")
    require(check_files(args) == files, "Input change during evaluation")
    save("complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-paired", action="store_true",
                        help="Verify paired sessions from the stopped B200 evaluation, then finish on MIG45.")
    for name in ("store", "processed", "atlas", "vc-labels"):
        parser.add_argument("--" + name, type=Path, required=True)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "TORCHINDUCTOR_COMPILE_THREADS"):
        os.environ[var] = "1"
    os.environ["NUCLR_INDEXED_WINDOWS"] = "1"
    with tempfile.TemporaryDirectory(prefix="oteval-", dir="/tmp") as tmp:
        tempfile.tempdir = os.environ["TMPDIR"] = tmp
        run(parser.parse_args())
