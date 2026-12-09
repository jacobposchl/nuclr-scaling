"""Publish the checkpoint inventory and local payload references, never tensors.

The default prints a metadata-only plan. --upload publishes a searchable W&B
table plus the exact inventory snapshot and external references. These entries
make historical epochs findable; they do not claim the payloads are backed up.
Run the upload on an authorized allocation.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.artifacts.catalog import rebuild_checkpoint_catalog
from src.artifacts.store import ArtifactStore
from src.artifacts.tracking import _write, _workspace, _settings, _now


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--root", default=str(ROOT / "artifacts"))
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--rebuild", action="store_true", help="Refresh from local manifests and current location mappings")
    args = parser.parse_args()
    store = ArtifactStore(args.root)
    source = rebuild_checkpoint_catalog(store) if args.rebuild else store.root / "catalog/checkpoints.json"
    contents = source.read_bytes()
    catalog = json.loads(contents)
    rows = catalog["checkpoints"]
    plan = {"checkpoints": len(rows), "available_local_payloads": sum(bool(r["available"]) for r in rows),
        "catalog_sha256": hashlib.sha256(contents).hexdigest(), "payload_policy": "external_references_only",
        "remote_payload_complete": False}
    print(json.dumps(plan, indent=2), flush=True)
    if not args.upload:
        return
    working = _workspace(store, "checkpoint-inventory")
    import wandb
    entity = os.environ.get("WANDB_ENTITY", "nuclr-scaling")
    project = os.environ.get("NUCLR_WANDB_PRETRAINING_PROJECT", "pretraining")
    api = wandb.Api(timeout=60)
    existing = [r for r in api.runs(f"{entity}/{project}", filters={"name": "checkpoint-inventory"})]
    if existing and existing[0].config.get("purpose") != "checkpoint_inventory":
        raise ValueError("Refusing to overwrite an unrelated checkpoint-inventory run")
    snapshot = working / "checkpoints.json"
    snapshot.write_bytes(contents)
    run = wandb.init(entity=entity, project=project, id="checkpoint-inventory", resume="allow",
        reinit="create_new", name="Checkpoint inventory", job_type="checkpoint_inventory",
        config={"purpose": "checkpoint_inventory", "remote_payload_complete": False},
        dir=str(working), mode="online", settings=_settings(wandb))
    try:
        artifact = wandb.Artifact("checkpoint-inventory", type="checkpoint-inventory", metadata=plan,
            description="All registered epochs with durable Betty paths and current W&B producer links. External references are not payload backups.")
        artifact.add_file(str(snapshot), name="checkpoints.json")
        expected = {}
        table = wandb.Table(columns=["artifact_id", "label", "epoch", "model", "run_id", "path", "size_bytes",
            "available", "storage", "producer_url", "remote_payload_complete"])
        for row in rows:
            if row["available"]:
                path = Path(row["path"])
                if not path.is_file():
                    raise FileNotFoundError(path)
                name = "checkpoints/" + row["artifact_id"] + "/weights.pt"
                uri = path.resolve().as_uri()
                artifact.add_reference(uri, name=name, checksum=False)
                expected[name] = uri
            current = row.get("wandb_current") or {}
            table.add_data(row["artifact_id"], row.get("label"), row.get("epoch"),
                str(row.get("model") or row.get("family") or "unknown"), row.get("run_id"), row["path"],
                row.get("size_bytes"), row["available"], row["storage"], current.get("url"), False)
        run.log({"checkpoint_inventory": table})
        committed = run.log_artifact(artifact, aliases=["latest"])
        committed.wait(timeout=600)
        actual = committed.manifest.entries
        if set(actual) != {"checkpoints.json", *expected} or any(actual[k].ref != uri for k, uri in expected.items()):
            raise ValueError("Inventory reference verification failed")
        qualified = f"{entity}/{project}/{committed.name}"
        downloaded = api.artifact(qualified).get_entry("checkpoints.json").download(root=str(working / "verified"))
        if hashlib.sha256(Path(downloaded).read_bytes()).hexdigest() != plan["catalog_sha256"]:
            raise ValueError("Remote inventory snapshot differs")
        run.summary.update(plan)
        run.finish()
        _write(store.root / "catalog/wandb/checkpoint-inventory.json", dict(plan, state="synced",
            qualified_name=qualified, url=committed.url, producer_run_url=run.url, synchronized_at=_now()))
        print(committed.url, flush=True)
    except BaseException:
        run.finish(exit_code=1)
        raise


if __name__ == "__main__":
    main()
