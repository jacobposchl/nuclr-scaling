"""Validate one job's selected Eden inputs or emit reviewed registration evidence.

Nothing here opens the Eden database, edits a manifest or downloads a payload.
"""

import argparse
import json
from pathlib import Path
import re

from .store import ArtifactStore, digest, file_digest


KINDS = {"checkpoint": "checkpoints", "collection": "collections", "analysis": "analyses"}
HOSTS = ("workstation", "betty")


def add_input_args(parser, *, require_host=False):
    parser.add_argument("--host", choices=HOSTS, required=require_host)
    parser.add_argument("--eden-inputs", help="Selected Eden registry handoff as a JSON argument")


def _unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate handoff key")
    return dict(pairs)


def _sha(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Expected a full lowercase SHA256")
    return value


def parse_handoff(text, host):
    """Bind explicit immutable IDs to one location each on the requested host."""
    if text is None:
        return {}
    data = json.loads(text, object_pairs_hook=_unique)
    if (host not in HOSTS or not isinstance(data, dict)
            or set(data) != {"schema_version", "project", "host", "versions"}
            or type(data["schema_version"]) is not int or data["schema_version"] != 1
            or data["project"] != "nuclr-scaling" or data["host"] != host
            or not isinstance(data["versions"], list) or not data["versions"]):
        raise ValueError("Expected selected NuCLR versions for the explicit target host")
    selection = {}
    for row in data["versions"]:
        if not isinstance(row, dict) or row.get("kind") not in KINDS:
            raise ValueError("Unknown artifact kind")
        fields = {"kind", "versionId", "filesSha256", "path"}
        if row["kind"] == "checkpoint":
            fields.add("checkpointSha256")
            _sha(row.get("checkpointSha256"))
        if "parentsSha256" in row:
            _sha(row["parentsSha256"])
            fields.add("parentsSha256")
        if set(row) != fields:
            raise ValueError("Unexpected handoff fields")
        _sha(row["filesSha256"])
        version = _sha(row["versionId"])
        raw = row["path"]
        if (not isinstance(raw, str) or not raw.startswith("/")
                or any(part in {"", ".", ".."} for part in raw.split("/")[1:])
                or re.search(r"[\x00-\x1f\x7f\\]", raw)):
            raise ValueError("Use an absolute canonical host path")
        if version in selection:
            raise ValueError("Select one location per version")
        selection[version] = row
    return selection


def store_from_args(args):
    return ArtifactStore(args.store, inputs=parse_handoff(args.eden_inputs, args.host))


def selected_folder(root, kind, version, row):
    """Published and portable roots use identical layouts, including legacy payloads."""
    if KINDS[row["kind"]] != kind:
        raise ValueError("Selected ID belongs to a different artifact kind")
    path = Path(row["path"])
    if path.resolve(strict=True) != path:
        raise ValueError("Unexpected link in selected artifact path")
    if kind != "checkpoints":
        if not path.is_dir():
            raise ValueError("Expected a selected artifact folder")
        return path
    if not path.is_file():
        raise ValueError("Expected a selected checkpoint file")
    if path.parent.name == version and path.parent.parent.name == "checkpoints":
        return path.parent
    if (path.parent.name == row["checkpointSha256"] and path.parent.parent.name == "payloads"
            and path.parents[2].name == "checkpoints"):
        return path.parents[2] / version
    # A transferred standalone file needs the original ID's manifest in this store.
    return root / kind / version


def extraction_path(store, item):
    """Bind an input before deserialization. A supplied path must agree with its ID."""
    version = item.get("checkpoint_id")
    path = store.resolve_path(item["path"]) if item.get("path") else None
    if version:
        confirmed = store.checkpoint_path(version)
        if path is not None and path != confirmed:
            raise ValueError("Checkpoint artifact does not match requested path")
        return confirmed
    if path is None or store.inputs:
        raise ValueError("Use explicit checkpoint IDs with selected inputs")
    return path


def registration(store, host, kind, versions, *, copy=False):
    """Verify every declared file and any external weights before emitting any rows."""
    if host not in HOSTS or not versions or len(set(versions)) != len(versions):
        raise ValueError("Choose a host and distinct explicit IDs")
    rows = []
    for version in versions:
        folder = store.path(KINDS[kind], version)
        manifest_path = folder / "manifest.json"
        before = file_digest(manifest_path)
        if kind == "checkpoint":
            location = store.checkpoint_path(version)
            manifest = store.read("checkpoints", version, verify=False)
        else:
            location = folder
            manifest = store.read(KINDS[kind], version)
        if (not manifest["files"] or manifest_path.is_symlink()
                or location.resolve(strict=True) != location or file_digest(manifest_path) != before):
            raise ValueError("Empty, linked or changed artifact during verification")
        facts = {"project": "nuclr-scaling", "kind": kind, "filesSha256": digest(manifest["files"])}
        if kind == "checkpoint":
            facts["checkpointSha256"] = manifest["recipe"]["checkpoint_sha256"]
        facts["parents"] = manifest["parents"]
        if not copy:
            training = manifest["recipe"].get("training", {})
            if kind == "checkpoint":
                for key, value in (("runId", training.get("run_id")),
                                   ("family", training.get("family")),
                                   ("checkpointRole", training.get("checkpoint_role"))):
                    if isinstance(value, str) and value and len(value) <= 160 and "/" not in value and "\\" not in value:
                        facts[key] = value
                for key, value in (("epoch", training.get("completed_epochs", training.get("epoch"))),
                                   ("step", training.get("train_step")),
                                   ("seed", (training.get("config") or {}).get("seed"))):
                    if type(value) is int and value >= 0:
                        facts[key] = value
            facts.update(manifestSha256=before, declaredFileCount=len(manifest["files"]),
                         label=manifest["label"],
                         createdAt=manifest["created_at"], manifestSchemaVersion=1)
        rows.append({"versionId": version, "metadata": facts,
                     "locations": [{"host": host, "path": str(location)}]})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_args(parser, require_host=True)
    parser.add_argument("--store", default="artifacts")
    parser.add_argument("--kind", choices=KINDS, required=True)
    parser.add_argument("--id", action="append", required=True)
    parser.add_argument("--copy", action="store_true",
                        help="Existing versions only. Keep the original manifest metadata.")
    args = parser.parse_args()
    rows = registration(store_from_args(args), args.host, args.kind, args.id, copy=args.copy)
    print(json.dumps(rows, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
