"""Build a metadata-only product inventory; upload only with explicit --upload.

No tensor payloads are walked, hashed, or uploaded. The W&B inventory contains
the exact JSON snapshot, a searchable Table, and one opaque cluster location per
product. Those locations are not remote backups. Refresh this dated snapshot
explicitly after publication with --rebuild, then --upload when desired.
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.artifacts.lifecycle import atomic_json, catalog_lock, location_snapshot
from src.artifacts.store import ArtifactStore
from src.artifacts.tracking import _now, _settings, _workspace, destination, read_receipt

RUN_ID = "artifact-inventory"
PURPOSE = "artifact_inventory"
TABLE_NAME = "inventory"
TABLE_FILE = TABLE_NAME + ".table.json"
ARCHIVE_OPERATIONS = {"legacy_execution_archive", "legacy_output_archive", "legacy_input_archive",
                      "legacy_validation_archive", "legacy_support_archive"}
EXACT_VERSION = re.compile(r"^[^/]+/[^/]+/[^/]+:v[0-9]+$")
COLUMNS = ["artifact_id", "kind", "operation", "label", "purpose", "parents",
           "path", "payload_path", "manifest_sha256", "local_available", "availability_scope",
           "receipt_status", "remote_product_url", "remote_qualified_name",
           "remote_payload_complete", "remote_coverage", "recorded_file_count"]


def checksum(contents):
    return hashlib.sha256(contents).hexdigest()


def cluster_uri(path):
    # Unknown schemes use W&B's tracking handler: no directory enumeration or IO.
    return "cluster://betty" + quote(str(Path(path).absolute()), safe="/")


def purpose(manifest):
    recipe = manifest["recipe"]
    recorded = recipe.get("purpose") or recipe.get("training", {}).get("purpose")
    if recorded in {"validation", "synthetic_validation", "test", "smoke_test"}:
        return "validation", recorded, "explicit recipe/training purpose"
    if recipe.get("operation") in ARCHIVE_OPERATIONS:
        return "archive", recorded, "archive operation"
    if "/.validation-output/" in (recipe.get("training", {}).get("original_path") or ""):
        return "validation", recorded, "historical checkpoint original_path under .validation-output"
    return "scientific", recorded, "scientific product operation"


def rebuild_inventory(store):
    """Read bounded manifest/receipt metadata; never enumerate product payloads."""
    with catalog_lock(store.root, "artifact-inventory"):
        rows, problems = [], []
        resolve_location = location_snapshot(store.root)
        for manifest in store.list():
            kind, identity = manifest["kind"], manifest["id"]
            folder = store.path(kind, identity)
            manifest_path = folder / "manifest.json"
            receipt = read_receipt(store, kind, identity) or {}
            state = receipt.get("state", "not_registered")
            qualified = receipt.get("qualified_name")
            exact = bool(qualified and EXACT_VERSION.fullmatch(qualified))
            registered = state == "synced" and exact and bool(receipt.get("url"))
            if state == "synced" and not registered:
                problems.append({"kind": kind, "artifact_id": identity,
                                 "error": "Synced receipt lacks an exact committed version or URL"})
            category, recorded, purpose_basis = purpose(manifest)
            payload = (store.checkpoint_path(identity, verify=False, resolve_location=resolve_location)
                       if kind == "checkpoints" else folder)
            available = payload.is_file() if kind == "checkpoints" else folder.is_dir()
            complete = registered and receipt.get("remote_payload_complete") is True
            rows.append({"artifact_id": identity, "kind": kind,
                "operation": manifest["recipe"].get("operation", "checkpoint_registration" if kind == "checkpoints" else "unspecified"),
                "label": manifest.get("label", ""), "created_at": manifest.get("created_at"),
                "purpose": category, "recorded_purpose": recorded, "purpose_basis": purpose_basis,
                "parents": manifest.get("parents", []), "path": str(folder),
                "payload_path": str(payload), "manifest": str(manifest_path),
                "manifest_sha256": checksum(manifest_path.read_bytes()),
                "recorded_file_count": len(manifest.get("files", {})),
                "local_available": available,
                "availability_scope": "checkpoint_file_exists" if kind == "checkpoints" else "manifest_and_directory_exist",
                "payload_integrity_verified": False,
                "receipt_status": state, "remote_product_url": receipt.get("url") if registered else None,
                "remote_qualified_name": qualified if registered else None,
                "remote_payload_complete": bool(complete),
                "remote_coverage": "payload_backup" if complete else "product_reference" if registered else "catalog_only",
                "remote_payload_policy": receipt.get("payload_policy"),
                "receipt_synchronized_at": receipt.get("synchronized_at"),
                "producer_run_id": receipt.get("producer_run_id"),
                "destination": list(destination(kind, manifest)),
                "catalog_reference_uri": cluster_uri(folder)})
        rows.sort(key=lambda row: (row["kind"], row["artifact_id"]))
        known = {(row["kind"], row["artifact_id"]) for row in rows}
        for row in rows:
            for parent in row["parents"]:
                if (parent["kind"], parent["id"]) not in known:
                    problems.append({"kind": row["kind"], "artifact_id": row["artifact_id"],
                                     "error": "Parent is absent from local inventory", "parent": parent})
        result = {"schema_version": 1, "purpose": PURPOSE, "generated_at": _now(),
            "artifact_root": str(store.root), "host": "betty",
            "refresh_policy": "Dated snapshot; explicitly rebuild after product or receipt changes.",
            "payload_verification": "Metadata only: manifests, receipts, and checkpoint/file-directory existence. No payload walk, hash, or upload.",
            "remote_payload_complete": False,
            "reference_policy": "Opaque cluster locations identify Betty storage; they are not downloadable backups.",
            "summary": {"products": len(rows), "by_kind": dict(Counter(row["kind"] for row in rows)),
                "by_purpose": dict(Counter(row["purpose"] for row in rows)),
                "by_receipt_status": dict(Counter(row["receipt_status"] for row in rows)),
                "by_remote_coverage": dict(Counter(row["remote_coverage"] for row in rows)),
                "local_available": sum(row["local_available"] for row in rows)},
            "problems": problems, "artifacts": rows}
        output = store.root / "catalog/artifacts.json"
        atomic_json(output, result)
        return output


def table_rows(catalog):
    return [[json.dumps(row[column], sort_keys=True, separators=(",", ":"))
             if column == "parents" else row[column] for column in COLUMNS]
            for row in catalog["artifacts"]]


def validate_catalog(store, contents, expected_count=None):
    catalog = json.loads(contents)
    if catalog.get("purpose") != PURPOSE or catalog.get("artifact_root") != str(store.root):
        raise ValueError("Inventory belongs to a different purpose or artifact root")
    if catalog.get("problems"):
        raise ValueError("Inventory has unresolved metadata problems; inspect catalog/artifacts.json")
    rows = catalog["artifacts"]
    keys = {(row["kind"], row["artifact_id"]) for row in rows}
    if len(keys) != len(rows) or catalog["summary"]["products"] != len(rows):
        raise ValueError("Inventory contains duplicate products or an incorrect count")
    if expected_count is not None and len(rows) != expected_count:
        raise ValueError(f"Expected {expected_count} products, found {len(rows)}")
    return catalog


def existing_artifact(api, sdk, qualified):
    try:
        return api.artifact(qualified)
    except sdk.errors.CommError as error:
        message = str(error).lower()
        if ("does not contain artifact" in message or "artifact not found" in message
                or ("artifact membership " in message and " not found in " in message)):
            return None
        raise


def guard_run(api, entity, project, store):
    existing = list(api.runs(f"{entity}/{project}", filters={"name": RUN_ID}))
    for run in existing:
        if (run.config.get("purpose") != PURPOSE
                or run.config.get("artifact_root") != str(store.root)):
            raise ValueError("Refusing to resume an unrelated artifact-inventory run")


def make_artifact(sdk, catalog, snapshot, metadata):
    rows = table_rows(catalog)
    if len(rows) > sdk.Table.MAX_ARTIFACT_ROWS:
        raise ValueError("Inventory exceeds W&B's Table row limit; refusing truncation")
    table = sdk.Table(columns=COLUMNS, data=rows)
    artifact = sdk.Artifact(RUN_ID, type=RUN_ID, metadata=metadata,
        description="Searchable Betty product inventory. Exact product links and backup status are recorded per row; cluster directory references are not backups.")
    artifact.add_file(str(snapshot), name="artifacts.json")
    artifact.add(table, name=TABLE_NAME)
    for row in catalog["artifacts"]:
        artifact.add_reference(row["catalog_reference_uri"],
            name="locations/" + row["kind"] + "/" + row["artifact_id"], checksum=False)
    return artifact


def verify_remote(remote, catalog, contents, working):
    """Verify only the small index/Table and reference entries, never payloads."""
    expected_refs = {"locations/" + row["kind"] + "/" + row["artifact_id"]:
                     row["catalog_reference_uri"] for row in catalog["artifacts"]}
    entries = remote.manifest.entries
    if set(entries) != {"artifacts.json", TABLE_FILE, *expected_refs}:
        raise ValueError("Remote inventory entry set differs")
    if any(entries[name].ref != uri for name, uri in expected_refs.items()):
        raise ValueError("Remote inventory directory references differ")
    if entries["artifacts.json"].ref or entries[TABLE_FILE].ref:
        raise ValueError("Inventory JSON and Table must be directly uploaded")
    fetched = remote.get_entry("artifacts.json").download(root=str(working / "verified"))
    if checksum(Path(fetched).read_bytes()) != checksum(contents):
        raise ValueError("Remote inventory JSON SHA256 differs")
    table_path = remote.get_entry(TABLE_FILE).download(root=str(working / "verified"))
    table = json.loads(Path(table_path).read_text())
    expected_rows = table_rows(catalog)
    if (table.get("columns") != COLUMNS or table.get("data") != expected_rows
            or table.get("nrows") != len(expected_rows) or table.get("ncols") != len(COLUMNS)):
        raise ValueError("Remote searchable Table rows or columns differ")
    return {"verified_json_sha256": checksum(contents), "verified_table_rows": len(expected_rows),
            "verified_directory_references": len(expected_refs)}


def upload_inventory(store, contents, catalog, *, sdk=None, api=None):
    if sdk is None:
        import wandb as sdk
    api = api or sdk.Api(timeout=60)
    entity = os.environ.get("WANDB_ENTITY", "nuclr-scaling")
    project = os.environ.get("NUCLR_WANDB_ANALYSIS_PROJECT", "analysis")
    working = _workspace(store, RUN_ID)
    metadata = dict(catalog["summary"], purpose=PURPOSE, artifact_root=str(store.root),
                    generated_at=catalog["generated_at"], catalog_sha256=checksum(contents),
                    remote_payload_complete=False, payload_policy="inventory_metadata_and_directory_references")
    guard_run(api, entity, project, store)
    previous = existing_artifact(api, sdk, f"{entity}/{project}/{RUN_ID}:latest")
    if previous is not None and (previous.type != RUN_ID or previous.metadata.get("purpose") != PURPOSE
                                 or previous.metadata.get("artifact_root") != str(store.root)):
        raise ValueError("Refusing to replace an unrelated artifact-inventory collection")
    snapshot = working / "artifacts.json"
    snapshot.write_bytes(contents)
    receipt_path = store.root / "catalog/wandb/artifact-inventory.json"
    receipt = dict(metadata, state="pending", attempted_at=_now(), entity=entity, project=project)
    atomic_json(receipt_path, receipt)
    run = None
    try:
        artifact = make_artifact(sdk, catalog, snapshot, metadata)
        run = sdk.init(entity=entity, project=project, id=RUN_ID, resume="allow", reinit="create_new",
            name="Artifact inventory", job_type=PURPOSE,
            config={"purpose": PURPOSE, "artifact_root": str(store.root), "scientific_execution": False,
                    "remote_payload_complete": False}, dir=str(working), mode="online", settings=_settings(sdk))
        committed = run.log_artifact(artifact, aliases=["latest", "snapshot-" + checksum(contents)[:16]])
        committed.wait(timeout=600)
        if not re.fullmatch(r"v[0-9]+", committed.version):
            raise ValueError("Committed inventory lacks an immutable version")
        qualified = f"{entity}/{project}/{RUN_ID}:{committed.version}"
        remote = api.artifact(qualified)
        if remote.id != committed.id or remote.metadata != metadata:
            raise ValueError("Inventory remote identity or metadata differs")
        verified = verify_remote(remote, catalog, contents, working)
        run.summary.update(metadata)
        run_url = run.url
        run.finish()
        run = None
        receipt.update(verified, state="synced", synchronized_at=_now(), qualified_name=qualified,
            remote_artifact_id=remote.id, url=remote.url, producer_run_id=RUN_ID, producer_run_url=run_url)
        atomic_json(receipt_path, receipt)
        return receipt
    except BaseException as error:
        receipt.update(state="failed", error_type=type(error).__name__, error=str(error)[:1000])
        atomic_json(receipt_path, receipt)
        raise
    finally:
        if run is not None:
            run.finish(exit_code=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(ROOT / "artifacts"))
    parser.add_argument("--rebuild", action="store_true", help="Refresh local manifest and receipt metadata; implied without --upload")
    parser.add_argument("--upload", action="store_true", help="Upload the frozen index, Table, and opaque locations only")
    parser.add_argument("--expected-count", type=int, help="Optional inventory count guard")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Run on an authorized existing allocation, not the Betty login node")
    store = ArtifactStore(args.root)
    source = rebuild_inventory(store) if args.rebuild or not args.upload else store.root / "catalog/artifacts.json"
    contents = source.read_bytes()
    catalog = validate_catalog(store, contents, args.expected_count)
    print(json.dumps(dict(catalog["summary"], catalog_sha256=checksum(contents),
        remote_payload_complete=False, uploaded=False), indent=2), flush=True)
    if args.upload:
        with catalog_lock(store.root, "artifact-inventory-upload"):
            receipt = upload_inventory(store, contents, catalog)
        print(json.dumps({"state": receipt["state"], "url": receipt["url"],
                          "qualified_name": receipt["qualified_name"]}), flush=True)


if __name__ == "__main__":
    main()
