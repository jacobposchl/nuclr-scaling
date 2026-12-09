"""Discover checkpoint names without requiring retained weights in working storage."""

import json
from pathlib import Path
import re

from .lifecycle import resolve_path


def checkpoint_records(directory, root="artifacts", epochs_only=False):
    """Combine working files, publication pointers, and explicit historical aliases.

    Logical names retain epoch/run identity; ``path`` is the current payload.
    This reads metadata only. Loading a selected checkpoint verifies its contents.
    """
    root = Path(root).expanduser().resolve()
    original = Path(directory).expanduser()
    if not original.is_absolute():
        original = root.parent / original
    original = original.absolute()
    current = resolve_path(original, root)
    records = {}

    def add(logical, *, path=None, epoch=None, role=None, artifact_id=None):
        logical = Path(logical)
        match = re.fullmatch(r"epoch_(\d+)\.pt", logical.name)
        epoch = int(match[1]) if match else epoch
        role = role or ("epoch" if match else logical.stem)
        if epochs_only and role != "epoch":
            return
        payload = resolve_path(path if path is not None else logical, root)
        if not payload.is_file():
            return
        key = (role, epoch, str(payload))
        records[key] = {"logical_path": str(logical), "path": str(payload),
                        "epoch": epoch, "role": role, "artifact_id": artifact_id}

    for path in sorted(current.glob("*.pt")):
        add(original / path.name)
    locations = root / "catalog" / "locations.json"
    if locations.is_file():
        for old in json.loads(locations.read_text())["locations"]:
            candidate = Path(old).expanduser()
            if not candidate.is_absolute():
                candidate = root.parent / candidate
            if (candidate.suffix == ".pt" and
                    (candidate.parent == original or resolve_path(candidate.parent, root) == current)):
                add(candidate)
    pointer = current / "checkpoint_artifacts.json"
    if pointer.is_file():
        for record in json.loads(pointer.read_text())["checkpoints"].values():
            role, epoch = record["role"], int(record["epoch"])
            name = f"epoch_{epoch}.pt" if role == "epoch" else f"{role}.pt"
            add(original / name, path=record["path"], epoch=epoch, role=role,
                artifact_id=record.get("artifact_id"))
    return sorted(records.values(), key=lambda record: (
        record["epoch"] or 0, record["role"] != "epoch", record["logical_path"], record["path"]))
