"""Build and verify a local product inventory, including any historical receipts."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.artifacts.lifecycle import atomic_json, catalog_lock, location_snapshot
from src.artifacts.store import ArtifactStore
from src.artifacts.tracking import _now, read_receipt

PURPOSE = "artifact_inventory"
ARCHIVE_OPERATIONS = {"legacy_execution_archive", "legacy_output_archive", "legacy_input_archive",
                      "legacy_validation_archive", "legacy_support_archive"}
EXACT_VERSION = re.compile(r"^[^/]+/[^/]+/[^/]+:v[0-9]+$")


def checksum(contents):
    return hashlib.sha256(contents).hexdigest()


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
            state = receipt.get("state", "local_only")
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
                "host": socket.gethostname()})
        rows.sort(key=lambda row: (row["kind"], row["artifact_id"]))
        known = {(row["kind"], row["artifact_id"]) for row in rows}
        for row in rows:
            for parent in row["parents"]:
                if (parent["kind"], parent["id"]) not in known:
                    problems.append({"kind": row["kind"], "artifact_id": row["artifact_id"],
                                     "error": "Parent is absent from local inventory", "parent": parent})
        result = {"schema_version": 1, "purpose": PURPOSE, "generated_at": _now(),
            "artifact_root": str(store.root), "host": socket.gethostname(),
            "refresh_policy": "Dated snapshot; explicitly rebuild after product or receipt changes.",
            "payload_verification": "Metadata only: manifests, receipts, and checkpoint/file-directory existence. No payload walk, hash, or upload.",
            "remote_payload_complete": False,
            "summary": {"products": len(rows), "by_kind": dict(Counter(row["kind"] for row in rows)),
                "by_purpose": dict(Counter(row["purpose"] for row in rows)),
                "by_receipt_status": dict(Counter(row["receipt_status"] for row in rows)),
                "by_remote_coverage": dict(Counter(row["remote_coverage"] for row in rows)),
                "local_available": sum(row["local_available"] for row in rows)},
            "problems": problems, "artifacts": rows}
        output = store.root / "catalog/artifacts.json"
        atomic_json(output, result)
        return output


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(ROOT / "artifacts"))
    parser.add_argument("--rebuild", action="store_true", help="Refresh local inventory (default)")
    parser.add_argument("--expected-count", type=int, help="Optional inventory count guard")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Run on an authorized existing allocation, not the Betty login node")
    store = ArtifactStore(args.root)
    source = rebuild_inventory(store)
    contents = source.read_bytes()
    catalog = validate_catalog(store, contents, args.expected_count)
    print(json.dumps(dict(catalog["summary"], catalog_sha256=checksum(contents),
        path=str(source)), indent=2), flush=True)


if __name__ == "__main__":
    main()
