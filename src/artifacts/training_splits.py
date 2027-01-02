"""Trace inductive evaluation inputs back to the exact encoder training splits."""

import hashlib
import json
from pathlib import Path

from .catalog import checkpoint_origin
from .store import digest, file_digest


def _training_evidence(store, manifest, run):
    training = manifest["recipe"]["training"]
    config = training.get("config")
    if isinstance(config, dict):
        source = "manifest.recipe.training.config"
        config_sha = digest(config)
    else:
        # The diagnostic inventory may search ancestors for descriptive metadata.
        # Evaluation accepts only the named run's own configuration.
        directory = training.get("run_directory")
        if not directory:
            raise ValueError(f"Missing encoder training configuration for {manifest['id']}")
        candidates = ("resolved_config.yaml", "config.yaml", ".hydra/config.yaml",
                      f"results/{run}/config.yaml")
        paths = (store.resolve_path(Path(directory) / rel) for rel in candidates)
        path = next((p for p in paths if p.is_file()), None)
        if path is None or path.stat().st_size > 8 * 1024 * 1024:
            raise ValueError(f"Missing encoder training configuration for {manifest['id']}")
        import yaml
        raw = path.read_bytes()
        source = str(path)
        config = yaml.safe_load(raw)
        config_sha = hashlib.sha256(raw).hexdigest()
    if not isinstance(config, dict) or not config:
        raise ValueError("Missing training configuration")
    for record in (config, config.get("wandb") or {}, training.get("wandb") or {}):
        if record.get("run_id") and record["run_id"] != run:
            raise ValueError("Mismatched training configuration run ID")

    # Prefer the frozen split, cross-check a surviving original when available.
    frozen = (config.get("data_provenance") or {}).get("split_manifest")
    sources = {dataset["split_manifest"] for dataset in (training.get("dataset"), config.get("dataset"))
               if isinstance(dataset, dict) and dataset.get("split_manifest")}
    if len(sources) > 1:
        raise ValueError("Ambiguous encoder training split paths")
    original = store.resolve_path(next(iter(sources))) if sources else None
    if original and original.is_file():
        raw = original.read_bytes()
        split = json.loads(raw)
        if frozen is not None and frozen != split:
            raise ValueError("Frozen and original training splits disagree")
        split_path, checksum = str(original), hashlib.sha256(raw).hexdigest()
    elif isinstance(frozen, dict):
        split = frozen
        split_path, checksum = source + "#data_provenance.split_manifest", digest(split)
    else:
        raise ValueError(f"Missing encoder training split for {manifest['id']}")
    return dict(split_path=split_path, split_sha256=checksum, split=split,
                configuration_source=source, configuration_sha256=config_sha)


def _validated_training_sessions(split):
    partitions = split.get("partitions")
    if (split.get("schema_version") != 1 or not isinstance(partitions, dict)
            or set(partitions) != {"pretrain", "eval"} or not partitions["pretrain"]):
        raise ValueError("Incomplete encoder split partitions")
    sessions = set()
    trained = set()
    for role, groups in partitions.items():
        if not isinstance(groups, list):
            raise ValueError("Invalid training split groups")
        for group in groups:
            dataset, values = group.get("dataset_id"), group.get("sessions")
            if (not isinstance(dataset, str) or not dataset.strip()
                    or not isinstance(values, list) or not values):
                raise ValueError("Missing encoder training sessions")
            for value in values:
                key = dataset, str(value)
                if type(value) not in (str, int) or not key[1].strip() or key in sessions:
                    raise ValueError("Invalid, duplicate or overlapping training split session")
                sessions.add(key)
                if role == "pretrain":
                    trained.add(key)
    return trained


def encoder_training_splits(store, entries, heldout):
    """Validate every selected epoch, including its collection edge and run identity."""
    by_run = {}
    if not entries or not heldout:
        raise ValueError("Empty encoder inventory or held-out cohort")
    for entry in entries:
        cid, run, epoch = entry["collection_id"], entry["run_id"], entry["epoch"]
        collection = store.read("collections", cid, verify=False)
        version = collection["recipe"]["checkpoint_id"]
        if (entry.get("checkpoint_id", version) != version
                or {"kind": "checkpoints", "id": version} not in collection["parents"]):
            raise ValueError(f"Collection lineage mismatch for {cid}")
        checkpoint = store.read("checkpoints", version, verify=False)
        reference = store.path("checkpoints", version) / "reference.json"
        if file_digest(reference) != checkpoint["files"]["reference.json"]:
            raise ValueError(f"Changed checkpoint reference for {version}")
        training = checkpoint["recipe"]["training"]
        _, actual_run = checkpoint_origin(store, checkpoint)
        if (not run or actual_run != run or type(epoch) is not int or epoch < 1
                or training.get("completed_epochs", training.get("epoch")) != epoch):
            raise ValueError(f"Incorrect encoder run or epoch for {cid}")
        evidence = _training_evidence(store, checkpoint, run)
        trained = _validated_training_sessions(evidence["split"])
        if trained & heldout:
            raise ValueError(f"Encoder saw eval sessions: {run}")
        row = by_run.setdefault(run, dict(evidence, run_id=run, eval_session_overlap=[], checkpoints=[]))
        if row["split"] != evidence["split"]:
            raise ValueError(f"Conflicting encoder splits across epochs for {run}")
        row["checkpoints"].append(dict(checkpoint_id=version, collection_id=cid, epoch=epoch,
                                       **{k: v for k, v in evidence.items() if k != "split"}))
    return list(by_run.values())
