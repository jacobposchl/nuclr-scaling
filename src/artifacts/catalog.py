"""Read-only checkpoint provenance and one-off metadata reports."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re

from .lifecycle import location_snapshot


def _migrated_wandb_runs(store):
    path = store.root / "catalog/migration/wandb-projects/ledger.json"
    if not path.is_file():
        return []
    ledger = json.loads(path.read_text())
    runs = []
    for source, destination in ledger.get("runs", {}).items():
        parts = source.split("/")
        if (len(parts) == 3 and destination.get("verified") is True
                and destination.get("url") and destination.get("project")):
            runs.append((parts, source, destination))
    return runs


def _current_wandb_producer(row, migrations):
    """Attach verified current locations without changing original provenance."""
    original = row.get("wandb") or row.get("source_wandb_configuration") or {}
    run_id = row.get("run_id") or original.get("run_id") or original.get("id")
    if not run_id:
        return
    matches = []
    for (entity, project, source_id), source, destination in migrations:
        if run_id not in {source_id, destination.get("id")}:
            continue
        if original.get("entity") and original["entity"] != entity:
            continue
        if original.get("project") and original["project"] not in {project, destination["project"]}:
            continue
        matches.append((entity, source, destination))
    if len(matches) == 1:
        entity, source, destination = matches[0]
        row["wandb_current"] = {
            "entity": entity, "project": destination["project"],
            "run_id": destination.get("id", source.rsplit("/", 1)[1]),
            "url": destination["url"], "migration_source": source,
            "verification": "verified migration ledger entry",
        }
        row.setdefault("metadata_sources", {})["wandb_current"] = (
            "catalog/migration/wandb-projects/ledger.json runs[" + source + "]")


def checkpoint_origin(store, manifest):
    """Return the original checkpoint path and run ID before location remapping."""
    training = manifest["recipe"].get("training", {})
    folder = store.path("checkpoints", manifest["id"])
    reference = json.loads((folder / "reference.json").read_text())
    original = training.get("original_path") or (None if reference.get("relative") else reference["path"])
    run = training.get("run_id")
    if original and not run:
        match = re.search(r"(?:^|/)checkpoints/([a-z0-9]{8})/(?:epoch_\d+|best|last)\.pt$", original)
        if match:
            run = match.group(1)
    return original, run


def _legacy_metadata(store, manifest, config_cache, resolve_location):
    """Read bounded, small provenance files; never deserialize checkpoint tensors."""
    training = manifest["recipe"].get("training", {})
    original, run = checkpoint_origin(store, manifest)
    result = {"metadata_sources": {}}
    if original:
        result["original_path"] = original
        if run and not training.get("run_id"):
            result["run_id"] = run
            result["metadata_sources"]["run_id"] = "inferred from checkpoint directory: " + original
    config = training.get("config")
    config_source = "manifest.recipe.training.config" if isinstance(config, dict) else None
    candidates = []
    if not isinstance(config, dict):
        directories = []
        if training.get("run_directory"):
            directories.append(Path(training["run_directory"]))
        if original:
            directories.extend(list(Path(original).parents)[:6])
        run_id = training.get("run_id") or result.get("run_id")
        for directory in directories:
            candidates.extend(directory / name for name in ("resolved_config.yaml", "config.yaml", ".hydra/config.yaml"))
            if run_id:
                candidates.append(directory / "results" / run_id / "config.yaml")
        seen = set()
        for candidate in candidates:
            path = resolve_location(candidate)
            if path in seen:
                continue
            seen.add(path)
            if path not in config_cache:
                parsed = None
                if path.is_file() and path.stat().st_size <= 8 * 1024 * 1024:
                    try:
                        import yaml
                    except ImportError:
                        pass
                    else:
                        try:
                            parsed = yaml.safe_load(path.read_text())
                        except (OSError, ValueError, yaml.YAMLError):
                            pass
                config_cache[path] = parsed if isinstance(parsed, dict) else None
            if config_cache[path] is not None:
                config, config_source = config_cache[path], str(path)
                break
    if isinstance(config, dict):
        result["configuration_source"] = config_source
        result["model_config"] = config.get("model", config.get("decoder"))
        result["metadata_sources"]["model_config"] = config_source
        if not training.get("dataset") and not training.get("datasets"):
            result["dataset"] = config.get("dataset")
            result["metadata_sources"]["dataset"] = config_source
        data_provenance = config.get("data_provenance") or {}
        recorded = data_provenance.get("split_manifest", {}) if isinstance(data_provenance, dict) else {}
        partitions = recorded.get("partitions", {}) if isinstance(recorded, dict) else {}
        if partitions:
            result["dataset_partitions"] = {
                partition: [{"dataset_id": item.get("dataset_id"),
                             "session_count": len(item.get("sessions") or [])}
                            for item in items if isinstance(item, dict)]
                for partition, items in partitions.items() if isinstance(items, list)}
            result["metadata_sources"]["dataset_partitions"] = config_source
        if isinstance(config.get("wandb"), dict):
            result["source_wandb_configuration"] = {
                key: config["wandb"].get(key) for key in ("entity", "project", "mode", "name")}
            result["metadata_sources"]["source_wandb_configuration"] = config_source
        if config.get("task"):
            result["task"] = config["task"]
        unit_encoder = config.get("unit_encoder") or {}
        if isinstance(unit_encoder, dict) and unit_encoder.get("collection_id"):
            result["input_collection_id"] = unit_encoder["collection_id"]
    return result


def checkpoint_inventory(store):
    """Build an in-memory report from current manifests without modifying the store."""
    checkpoints = []
    config_cache = {}
    resolve_location = location_snapshot(store.root)
    migrated_runs = _migrated_wandb_runs(store)
    for manifest in store.list("checkpoints"):
        training = manifest["recipe"].get("training", {})
        payload = store.checkpoint_path(manifest["id"], verify=False, resolve_location=resolve_location)
        available = payload.is_file()
        row = {
            "artifact_id": manifest["id"], "label": manifest["label"],
            "checkpoint_sha256": manifest["recipe"]["checkpoint_sha256"],
            "run_id": training.get("run_id"),
            "model": training.get("model", training.get("family", training.get("model_family"))),
            "family": training.get("family", training.get("model_family")),
            "run_directory": training.get("run_directory"),
            "original_path": training.get("original_path"),
            "epoch": training.get("completed_epochs", training.get("epoch")),
            "train_step": training.get("train_step"),
            "checkpoint_role": training.get("checkpoint_role", "retained"),
            "dataset": training.get("dataset", training.get("datasets")),
            "wandb": training.get("wandb"),
            "path": str(payload),
            "size_bytes": payload.stat().st_size if available else None,
            "available": available,
            "storage": ("owned" if payload.is_relative_to(store.root / "checkpoints") else "reference"),
            "manifest": str(store.path("checkpoints", manifest["id"]) / "manifest.json"),
            "training": training,
        }
        metadata = _legacy_metadata(store, manifest, config_cache, resolve_location)
        for key, value in metadata.items():
            if row.get(key) is None or key not in row:
                row[key] = value
        _current_wandb_producer(row, migrated_runs)
        checkpoints.append(row)
    result = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": "checkpoint manifests and local references",
        "payload_verification": "Metadata only; checkpoint use verifies SHA256.",
        "checkpoints": checkpoints,
    }
    return result


def export_report(store, contents, output):
    """Write only at an explicit new destination outside the artifact store."""
    path = Path(output).expanduser().absolute()
    if path.resolve().is_relative_to(store.root):
        raise ValueError("Choose a report path outside the artifact store")
    with path.open("xb") as stream:
        stream.write(contents)
    return path


def main():
    import argparse
    from .inputs import add_input_args, store_from_args
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", default="artifacts")
    parser.add_argument("--output", type=Path)
    add_input_args(parser)
    args = parser.parse_args()
    store = store_from_args(args)
    report = json.dumps(checkpoint_inventory(store), indent=2, allow_nan=False)
    print(export_report(store, report.encode(), args.output) if args.output else report)


if __name__ == "__main__":
    main()
