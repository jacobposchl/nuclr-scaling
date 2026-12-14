"""Rebuild or inspect the checkpoint inventory on the compute host."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.artifacts.catalog import rebuild_checkpoint_catalog
from src.artifacts.store import ArtifactStore


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--root", default=str(ROOT / "artifacts"))
    parser.add_argument("--rebuild", action="store_true", help="Refresh from local manifests and current location mappings")
    args = parser.parse_args()
    store = ArtifactStore(args.root)
    source = rebuild_checkpoint_catalog(store) if args.rebuild else store.root / "catalog/checkpoints.json"
    contents = source.read_bytes()
    catalog = json.loads(contents)
    rows = catalog["checkpoints"]
    plan = {"checkpoints": len(rows), "available_local_payloads": sum(bool(r["available"]) for r in rows),
        "catalog_sha256": hashlib.sha256(contents).hexdigest(), "path": str(source)}
    print(json.dumps(plan, indent=2), flush=True)


if __name__ == "__main__":
    main()
