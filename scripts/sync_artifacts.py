"""Inspect historical W&B receipts locally. New artifacts are local only."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts.store import ArtifactStore
from src.artifacts.tracking import read_receipt


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--root", default="artifacts")
    parser.add_argument("--kind", choices=["checkpoints", "collections", "analyses"])
    parser.add_argument("--id", action="append", dest="ids", help="Repeat for selected full local IDs")
    args = parser.parse_args()
    store = ArtifactStore(args.root)
    selected = set(args.ids or [])
    rows = [m for m in store.list(args.kind) if not selected or m["id"] in selected]
    missing = selected - {m["id"] for m in rows}
    if missing:
        parser.error("Unknown selected artifacts: " + ", ".join(sorted(missing)))
    states = Counter()
    for manifest in rows:
        kind, identity = manifest["kind"], manifest["id"]
        receipt = read_receipt(store, kind, identity)
        states[receipt["state"] if receipt else "no_local_receipt"] += 1
    print(json.dumps({"selected": len(rows), "states": states}, indent=2))


if __name__ == "__main__":
    main()
