"""CPU smoke test of a selected decoder, its inputs and optionally retained epochs.

Run as a single Eden module. The job's fresh temporary store has no catalog.
Real versions are read-only. Only the validation result survives in job output.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

from src.artifacts.inputs import KINDS, add_input_args, parse_handoff, registration
from src.artifacts.lifecycle import atomic_json, checkpoint_receipt, epoch_payload, resolve_path
from src.artifacts.store import ArtifactStore, digest


def _contained(path, root):
    if not path.is_relative_to(root) or path.resolve(strict=True) != path:
        raise ValueError("Expected a direct path within the approved store")
    return path


def _check_selected(store, root, selection, host):
    """Check identity and lineage, then verify every selected file within a fixed budget."""
    if not 4 <= len(selection) <= 8:
        raise ValueError("Select four to eight versions for one decoder")
    parents = {}
    files = size = 0
    for version, row in selection.items():
        if "parentsSha256" not in row:
            raise ValueError("The smoke check requires verified lineage for every version")
        kind = KINDS[row["kind"]]
        target = _contained(Path(row["path"]), root)
        folder = _contained(store.path(kind, version), root)
        if (folder.name != version or folder.parent.name != kind
                or (kind == "checkpoints" and target.parent != folder)):
            raise ValueError("Select a self-contained version or package copy")
        if (folder / "manifest.json").stat().st_size > 8 * 1024**2:
            raise ValueError("Manifest exceeds smoke check limit")
        manifest = store.read(kind, version, verify=False)
        parents[version] = {(p["kind"], p["id"]) for p in manifest["parents"]}
        if kind == "checkpoints" and manifest["files"].get(target.name) != row["checkpointSha256"]:
            raise ValueError("Expected an owned checkpoint")
        for relative in manifest["files"]:
            path = _contained(folder / relative, folder)
            if not path.is_file():
                raise ValueError("Expected a regular artifact file")
            files += 1
            size += path.stat().st_size * (2 if path == target else 1)
            if files > 8192 or size > 1024**3:
                raise ValueError("Selected payload exceeds smoke check budget")

    by_kind = {kind: [v for v, r in selection.items() if r["kind"] == kind] for kind in KINDS}
    chains = [(decoder, collection, analysis, encoder)
              for decoder in by_kind["checkpoint"] for collection in by_kind["collection"]
              for analysis in by_kind["analysis"] for encoder in by_kind["checkpoint"]
              if decoder != encoder and ("collections", collection) in parents[decoder]
              and ("analyses", analysis) in parents[decoder]
              and ("checkpoints", encoder) in parents[collection]]
    if {version for chain in chains for version in chain} != set(selection):
        raise ValueError("Expected a connected decoder, embedding, analysis and encoder selection")
    for kind, versions in by_kind.items():
        for verified in registration(store, host, kind, versions, copy=True):
            target = selection[verified["versionId"]]["path"]
            if verified["locations"] != [{"host": host, "path": target}]:
                raise ValueError("Verified location differs from selection")
    return {"chains": chains, "files": files, "payload_hash_bytes": size}


def _epochs(root, directories, expected):
    """Use the original trainer receipts directly. No relocation map is consulted."""
    if bool(directories) != bool(expected) or len(directories) > 8:
        raise ValueError("Supply bounded epoch directories together with their expected digest")
    paths = {}
    for directory in directories:
        base = root / ".working/pretraining"
        original = base / directory / "checkpoint_artifacts.json"
        if not original.is_relative_to(base) or ".." in original.parts:
            raise ValueError("Invalid trainer directory")
        receipt = _contained(checkpoint_receipt(root, original.parent), root)
        if not receipt.is_file() or receipt.stat().st_size > 1024**2:
            raise ValueError("Invalid trainer receipt")
        for row in json.loads(receipt.read_text())["checkpoints"].values():
            if row["role"] != "epoch":
                continue
            epoch = row["epoch"]
            logical = original.parent / f"epoch_{epoch}.pt"
            if type(epoch) is not int or str(logical) in paths or len(paths) >= 256 or os.path.lexists(logical):
                raise ValueError("Expected distinct retired epochs")
            payload = epoch_payload(root, receipt, epoch)
            if resolve_path(logical, root) != payload:
                raise ValueError("Trainer receipt disagrees with epoch lookup")
            paths[str(logical)] = str(_contained(payload, root / "checkpoints"))
    if directories and (not paths or digest(paths) != expected):
        raise ValueError("Trainer receipt location digest mismatch")
    return {"retained_epochs": len(paths), "epoch_digest": digest(paths) if paths else None}


def _publication_trial(folder):
    store = ArtifactStore(folder / "artifacts")
    working = folder / "epoch_1.pt"
    working.write_bytes(b"synthetic")
    version = store.publish_checkpoint(working, {"run_id": "trial", "completed_epochs": 1})
    payload = store.checkpoint_path(version)
    pointer = folder / "checkpoint_artifacts.json"
    row = {"role": "epoch", "epoch": 1, "artifact_id": version, "path": str(payload)}
    record = {"schema_version": 1, "run_id": "trial", "checkpoints": {"epoch:1": row}}
    atomic_json(pointer, record)
    if epoch_payload(store.root, pointer, 1) != payload or (store.root / "catalog").exists():
        raise RuntimeError("Synthetic publication did not resolve independently")
    # Preserve the portable package's internal metadata. Its recipient must
    # independently resolve inherited epochs without any top-level redirects.
    from src.artifacts.packages import build_package, import_package, plan_package
    package = build_package(store, plan_package(store, ["trial"]), "trial", copy=True)
    other = ArtifactStore(folder / "recipient" / "artifacts")
    import_package(other, package["path"], receipt_output=folder / "receipts")
    imported = other.checkpoint_path(version)
    resumed = other.root / ".working/pretraining/resumed"
    inherited = dict(row, path=str(imported), inherited_from=str(working), source_run_id="trial")
    atomic_json(resumed / "checkpoint_artifacts.json", {
        "schema_version": 1, "run_id": "resumed", "checkpoints": {"epoch:1": inherited}})
    if (resolve_path(resumed / "epoch_1.pt", other.root) != imported
            or not imported.is_relative_to(other.root / "checkpoints")
            or any(os.path.lexists(root / "catalog") for root in (other.root, store.root))):
        raise RuntimeError("Imported epoch did not resolve independently")
    row["path"] = str(working)
    atomic_json(pointer, record)
    try:
        epoch_payload(store.root, pointer, 1)
    except ValueError as exc:
        if "receipt payload mismatch" in str(exc):
            return
        raise
    raise RuntimeError("Unexpected acceptance of conflicting trainer receipt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_args(parser, require_host=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--epoch-dir", action="append", default=[])
    parser.add_argument("--epochs-sha256")
    parser.add_argument("--require-absent", action="store_true")
    args = parser.parse_args()
    root = args.store
    output = Path(os.environ["EDEN_OUTPUT_DIR"])
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("WANDB_MODE") != "disabled":
        parser.error("Requires a CPU-only validation job with tracking disabled")
    if (not root.is_dir() or root.resolve() != root or output.resolve(strict=True) != output
            or output.is_relative_to(root) or root.is_relative_to(output)):
        parser.error("Use independent absolute store and job output directories")
    catalog = root / "catalog"
    if args.require_absent and os.path.lexists(catalog):
        parser.error("Top-level catalog still present")

    def reject_catalog(event, arguments):
        if event in {"open", "os.listdir", "os.scandir"} and isinstance(arguments[0], (str, bytes)):
            if Path(os.path.abspath(os.fsdecode(arguments[0]))).is_relative_to(catalog):
                raise RuntimeError("Unexpected live catalog access")

    sys.addaudithook(reject_catalog)
    selection = parse_handoff(args.eden_inputs, args.host)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        folder = Path(tmp)
        reader = ArtifactStore(folder / "empty", inputs=selection)
        report = _check_selected(reader, root, selection, args.host)
        report.update(_epochs(root, args.epoch_dir, args.epochs_sha256))
        _publication_trial(folder)
        if reader.root.exists():
            raise RuntimeError("Selected reads unexpectedly changed the empty store")
    if args.require_absent and os.path.lexists(catalog):
        raise RuntimeError("Top-level catalog appeared during validation")
    result = dict(report, state="passed", host=args.host, rejected_bad_receipt=True,
                  require_absent=args.require_absent, job_id=os.environ.get("EDEN_JOB_ID"))
    with (output / "validation.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
