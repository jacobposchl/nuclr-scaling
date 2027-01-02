"""Rebuild or inspect the checkpoint inventory on the compute host."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.artifacts.catalog import checkpoint_inventory, export_report
from src.artifacts.store import ArtifactStore


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--root", default=str(ROOT / "artifacts"))
    parser.add_argument("--rebuild", action="store_true", help="Refresh from local manifests and current location mappings")
    parser.add_argument("--output", type=Path, help="New JSON file outside the store")
    args = parser.parse_args()
    store = ArtifactStore(args.root)
    report = checkpoint_inventory(store)
    contents = json.dumps(report, sort_keys=True, allow_nan=False).encode()
    rows = report["checkpoints"]
    plan = {"checkpoints": len(rows), "available_local_payloads": sum(bool(r["available"]) for r in rows),
            "report_sha256": hashlib.sha256(contents).hexdigest()}
    if args.output:
        plan["path"] = str(export_report(store, contents, args.output))
    print(json.dumps(plan, indent=2), flush=True)


if __name__ == "__main__":
    main()
