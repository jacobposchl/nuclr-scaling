"""Retry W&B product publication without recomputing the scientific result.

Defaults to a local metadata plan. --upload hashes/uploads payloads and belongs
on an authorized compute allocation, not the Betty login node.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts.store import ArtifactStore
from src.artifacts.tracking import publish_artifact, read_receipt, retry_input_edges


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--root", default="artifacts")
    parser.add_argument("--kind", choices=["checkpoints", "collections", "analyses"])
    parser.add_argument("--id", action="append", dest="ids", help="Repeat for selected full local IDs")
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--force", action="store_true", help="Republish already synchronized products")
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
        receipt = (publish_artifact(store, kind, identity, force=args.force) if args.upload
                   else read_receipt(store, kind, identity)) or {"state": "not_registered"}
        states[receipt["state"]] += 1
        if args.upload:
            print(json.dumps({"kind": kind, "id": identity, "state": receipt["state"],
                "remote_payload_complete": receipt.get("remote_payload_complete", False)}), flush=True)
    edges = retry_input_edges(store, selected={(m["kind"], m["id"]) for m in rows}) if args.upload else []
    print(json.dumps({"selected": len(rows), "states": states, "uploaded": args.upload,
        "retried_input_edges": dict(Counter(r["state"] for r in edges))}, indent=2))
    if args.upload and (any(key != "synced" for key in states) or any(r["state"] != "synced" for r in edges)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
