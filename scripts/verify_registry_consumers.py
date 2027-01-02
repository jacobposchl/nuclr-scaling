"""Check a selected encoder, its embeddings and a saved logistic decoder.

Unlike a standalone decoder checkpoint, this decoder lives inside an analysis.
Run the original CPU loader and replay its saved predictions without fitting a
model or deserializing weights. A repeat can require the same evidence after
the top-level catalog disappears. Only the Eden output directory is writable.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare_e10_visual_regions import read_dataset
from scripts.validate_registry_rollout import _publication_trial
from src.artifacts.inputs import KINDS, add_input_args, extraction_path, parse_handoff
from src.artifacts.lifecycle import checkpoint_receipt, epoch_payload, resolve_path
from src.artifacts.store import ArtifactStore, canonical, digest, file_digest


def require(ok, message):
    if not ok:
        raise ValueError(message)


def contained(path, root):
    require(path.is_relative_to(root) and ".." not in path.parts
            and path.resolve(strict=True) == path, "Noncanonical or linked input")
    return path


def selection(reader, root):
    items = reader.inputs
    by_kind = {row["kind"]: key for key, row in items.items()}
    require(len(items) == 3 and by_kind.keys() == KINDS.keys(),
            "Select one checkpoint, collection and analysis")
    manifests, files, size = {}, 0, 0
    for kind, version in by_kind.items():
        item = items[version]
        require("parentsSha256" in item, "Missing registered lineage")
        folder = contained(root / KINDS[kind] / version, root)
        target = folder / "checkpoint.pt" if kind == "checkpoint" else folder
        require(contained(Path(item["path"]), root) == target, "Unexpected selected location")
        manifest = contained(folder / "manifest.json", folder)
        require(manifest.is_file() and manifest.stat().st_size <= 8 << 20, "Oversize manifest")
        m = reader.read(KINDS[kind], version, verify=False)
        if kind == "checkpoint":
            require(m["files"].get("checkpoint.pt") == item["checkpointSha256"], "Unowned checkpoint")
        manifests[kind] = m
        for relative in m["files"]:
            require(not Path(relative).is_absolute(), "Absolute manifest entry")
            path = contained(folder / relative, folder)
            require(path.is_file(), "Non-file manifest entry")
            files += 1
            size += path.stat().st_size * (2 if path == target else 1)
            require(files <= 8192 and size <= 1 << 30, "Consumer check exceeds read budget")

    ck, co, an = (manifests[k] for k in ("checkpoint", "collection", "analysis"))
    for child, parent in ((co, ck), (an, co)):
        require(any(p["id"] == parent["id"] and p["kind"] == parent["kind"] for p in child["parents"]),
                "Unrelated handoff members")
    require(co["recipe"]["checkpoint_id"] == ck["id"] and "parent_collection" not in co["recipe"]
            and an["recipe"]["operation"] == "allen_inductive_logistic_trajectories",
            "Wrong encoder or analysis type")
    entries = [r for r in an["recipe"]["entries"] if r["collection_id"] == co["id"]]
    require(len(entries) == 1, "Ambiguous selected decoder")
    entry = entries[0]
    training = ck["recipe"]["training"]
    require(entry["dataset"] in ("VC", "VB") and type(entry["epoch"]) is int and entry["epoch"] > 0
            and entry["epoch"] == training.get("completed_epochs", training.get("epoch"))
            and entry["run_id"] == training["run_id"], "Wrong decoder epoch or run")
    reference = json.loads((root / "checkpoints" / ck["id"] / "reference.json").read_text())
    require(reference.get("relative") is True and reference["path"] == "checkpoint.pt",
            "Expected an internal reference")
    require(extraction_path(reader, {"checkpoint_id": ck["id"]}) == Path(items[ck["id"]]["path"]),
            "Wrong extraction checkpoint")
    for m in (co, an):
        require(reader.read(m["kind"], m["id"]) == m, "Selected artifact changed")
    return entry, co, an, dict(ids=by_kind, files=files, payload_hash_bytes=size, handoff_sha256=digest(items))


def replay(reader, entry, co, an, task):
    import h5py
    import numpy as np

    folder = reader.path("collections", co["id"])
    require("index.json" in co["files"], "Undeclared collection index")
    index = json.loads((folder / "index.json").read_text())
    dataset = {"VC": "allen_visual_coding", "VB": "allen_visual_behavior"}[entry["dataset"]]
    sessions, count = set(), 0
    width = index["dimension"]
    require(type(width) is int and 0 < width <= 4096, "Invalid feature size")
    for item in index["sessions"]:
        shard = item["shard"]
        require(re.fullmatch(r"session-[0-9]+", shard) and shard not in sessions
                and item["dataset_id"] == dataset and type(item["units"]) is int and item["units"] > 0,
                "Unexpected collection session")
        sessions.add(shard)
        count += item["units"]
        require(count <= 150000 and count * width <= 50_000_000, "Oversize analysis matrix")
        require(all(shard + "/" + file in co["files"] for file in ("embeddings.h5", "units.json", "windows.json")),
                "Undeclared session member")
        with h5py.File(folder / shard / "embeddings.h5", "r") as handle:
            for name, shape in (("unit_mean", (item["units"], width)), ("observation_count", (item["units"],))):
                require(isinstance(handle.get(name, getlink=True), h5py.HardLink), "Indirect HDF5 member")
                value = handle[name]
                require(isinstance(value, h5py.Dataset) and value.shape == shape and value.dtype.kind in "iuf"
                        and not value.is_virtual and not value.external, "Unexpected HDF5 data source")
    rows, x, _, _ = read_dataset(reader, dict(entry, recipe=co["recipe"]), dataset)
    require(x.shape == (count, width), "Incomplete embedding matrix")
    relative = f"{entry['dataset']}/E{entry['epoch']}/{task}/"
    decoder = reader.path("analyses", an["id"]) / relative
    for name in ("decoder.npz", "predictions.npz"):
        require(relative + name in an["files"], "Undeclared decoder member")
        with zipfile.ZipFile(decoder / name) as z:
            require(len(set(z.namelist())) == len(z.namelist()) <= 32
                    and sum(i.file_size for i in z.infolist()) <= 128 << 20, "Invalid decoder container")
    with np.load(decoder / "decoder.npz", allow_pickle=False) as model, \
            np.load(decoder / "predictions.npz", allow_pickle=False) as saved:
        classes, coef, bias = model["classes"], model["coef"], model["intercept"]
        uids = saved["unit_uid"].tolist()
        lookup = {row["unit_uid"]: i for i, row in enumerate(rows)}
        require(len(uids) == len(set(uids)) > 0 and all(uid in lookup for uid in uids), "Unknown evaluation units")
        idx = [lookup[uid] for uid in uids]
        require(all(rows[i]["split"] == "eval" for i in idx), "Prediction outside evaluation split")
        require(classes.ndim == 1 and 2 <= len(classes) <= 128 and len(set(classes)) == len(classes)
                and np.array_equal(saved["classes"], classes), "Decoder classes disagree")
        n = 1 if len(classes) == 2 else len(classes)
        require(coef.shape == (n, width) and bias.shape == (n,)
                and np.isfinite(coef).all() and np.isfinite(bias).all(), "Invalid decoder coefficients")
        logits = np.asarray(x[idx], dtype=np.float64) @ coef.T + bias
        if n == 1:
            logits = np.column_stack([np.zeros(len(idx)), logits[:, 0]])
        prob = np.exp(logits - logits.max(axis=1, keepdims=True))
        prob /= prob.sum(axis=1, keepdims=True)
        labels = classes[prob.argmax(axis=1)]
        reference = saved["probabilities"]
        require(np.array_equal(labels, saved["predicted"]) and np.isfinite(prob).all()
                and prob.shape == reference.shape and np.allclose(prob, reference, rtol=1e-8, atol=1e-10),
                "Archived decoder replay mismatch")
    return dict(sessions=len(sessions), units=count, dimension=width, task=task, epoch=entry["epoch"],
                evaluation_units=len(idx), predicted_sha256=digest(labels.tolist()),
                embedding_sha256=hashlib.sha256(x.tobytes()).hexdigest())


def epochs(root, directories, expected):
    require(0 < len(directories) <= 32 and len(set(directories)) == len(directories), "Invalid trainer list")
    paths = {}
    hashes = {}
    for directory in directories:
        require(not Path(directory).is_absolute() and not {"", ".", ".."}.intersection(directory.split("/")),
                "Invalid trainer path")
        original = root / ".working/pretraining" / directory
        receipt = contained(checkpoint_receipt(root, original), root)
        require(receipt.is_file() and receipt.stat().st_size <= 1 << 20, "Invalid epoch receipt")
        hashes[directory] = file_digest(receipt)
        before = len(paths)
        for row in json.loads(receipt.read_text())["checkpoints"].values():
            if row["role"] != "epoch":
                continue
            epoch = row["epoch"]
            logical = original / f"epoch_{epoch}.pt"
            require(type(epoch) is int and epoch >= 0 and len(paths) < 1024
                    and str(logical) not in paths and not os.path.lexists(logical), "Invalid retired epoch")
            target = epoch_payload(root, receipt, epoch)
            require(target is not None and resolve_path(logical, root) == target, "Epoch lookup mismatch")
            paths[str(logical)] = str(contained(target, root / "checkpoints"))
        require(len(paths) > before and file_digest(receipt) == hashes[directory], "Empty or changing receipt")
    require(digest(paths) == expected, "Epoch inventory mismatch")
    return dict(retained_epochs=len(paths), epoch_digest=expected, receipt_sha256=digest(hashes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_args(parser, require_host=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--task", required=True, choices=("visual_region", "cell_type"))
    parser.add_argument("--epoch-dir", action="append", required=True)
    parser.add_argument("--epochs-sha256", required=True)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--require-absent", action="store_true")
    args = parser.parse_args()
    root = args.store
    output = Path(os.environ["EDEN_OUTPUT_DIR"])
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("WANDB_MODE") == "disabled",
            "Use a CPU-only validation job with tracking disabled")
    require(root.is_dir() and output.is_dir() and root.resolve() == root and output.resolve() == output
            and not output.is_relative_to(root) and not root.is_relative_to(output),
            "Use separate, direct store and output paths")
    catalog = root / "catalog"
    require(not args.require_absent or (args.expected_sha256 and not os.path.lexists(catalog)),
            "Require a pre-cutover evidence digest and an absent catalog")

    def reject_catalog(event, values):
        if event in {"open", "os.listdir", "os.scandir"} and isinstance(values[0], (str, bytes)):
            if Path(os.path.abspath(os.fsdecode(values[0]))).is_relative_to(catalog):
                raise RuntimeError("Unexpected legacy catalog access")

    sys.addaudithook(reject_catalog)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        folder = Path(temp)
        reader = ArtifactStore(folder / "empty", inputs=parse_handoff(args.eden_inputs, args.host))
        entry, co, an, proof = selection(reader, root)
        proof.update(replay(reader, entry, co, an, args.task))
        proof.update(epochs(root, args.epoch_dir, args.epochs_sha256))
        _publication_trial(folder)
        require(not reader.root.exists(), "Unexpected selected-store write")
    require(not args.require_absent or not os.path.lexists(catalog), "Catalog reappeared")
    pin = digest(proof)
    require(args.expected_sha256 is None or pin == args.expected_sha256, "Different consumer evidence")
    report = dict(proof, state="passed", host=args.host, require_absent=args.require_absent,
                  evidence_sha256=pin, job_id=os.environ["EDEN_JOB_ID"])
    with (output / "consumers.json").open("x") as stream:
        stream.write(canonical(report) + "\n")
    print(canonical(report))


if __name__ == "__main__":
    main()
