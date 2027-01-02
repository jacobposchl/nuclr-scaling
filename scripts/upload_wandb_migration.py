"""Inspect historical migration selections locally without uploading anything."""

import argparse
import copy
from collections import Counter
import json
import math
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "artifacts/.working/wandb-migration/wandb"
LEGACY = ROOT / "artifacts/catalog/migration/wandb"
SMALL_LIMIT = 5 * 1024 * 1024
ACTIVE = {"running", "training", "queued", "pending", "starting"}
SUPPORT = ("smoke", "validation", "preflight", "calibration", "diagnostic", "multigpu")


def migration_directory(*, with_ledger=False):
    """Use a single snapshot for the inventory, ledger and upload metadata."""
    for directory in (REPORTS, LEGACY):
        if ((directory / "inventory.json").is_file()
                and (not with_ledger or (directory / "upload_ledger.json").is_file())):
            return directory
    raise FileNotFoundError("No complete W&B migration snapshot found")


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def clean(value):
    """Preserve missing values and remove credentials if present in saved config."""
    if isinstance(value, dict):
        return {str(k): ("[REDACTED]" if re.search(r"api.?key|password|secret|access.?token|auth.?token", str(k), re.I)
                         else clean(v)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def scalar_fields(value, prefix=""):
    out = {}
    for key, item in value.items():
        name = prefix + str(key)
        if isinstance(item, dict):
            out.update(scalar_fields(item, name + "/"))
        elif isinstance(item, (int, float)) and not isinstance(item, bool) and math.isfinite(item):
            out[name] = item
    return out


def histories(root, record):
    if record["kind"] == "nuclr_pretrain":
        for field, prefix in (("step_history", "train/"), ("epoch_history", "epoch/")):
            path = record.get(field, {}).get("path")
            if not path:
                continue
            with (root / path).open() as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except ValueError:
                        # Only a concurrently written final line can be incomplete.
                        if stream.read().strip():
                            raise
                        break
                    metrics = scalar_fields(row, prefix)
                    if "train_step" in row:
                        metrics["optimizer_step"] = row["train_step"]
                    if "epoch" in row:
                        metrics["training_epoch"] = row["epoch"]
                    yield metrics
    else:
        result = root / record["results_directory"]
        rows = {}
        for split in ("val", "test"):
            for path in sorted(result.glob(split + "_epoch_*.json")):
                data = read(path)
                epoch = data.get("epoch", int(path.stem.rsplit("_", 1)[1]))
                row = rows.setdefault(epoch, {"training_epoch": epoch})
                row.update(scalar_fields(data.get("means", {}), split + "/avg_"))
                row.update(scalar_fields(data.get("medians", {}), split + "/median_"))
        for epoch in sorted(rows):
            yield rows[epoch]


def freeze_histories(root, record, cache):
    """Keep replay order stable if a source trainer appends logs during a retry."""
    frozen = copy.deepcopy(record)
    if record["kind"] != "nuclr_pretrain":
        return frozen
    cache.mkdir(parents=True, exist_ok=True)
    for key in ("step_history", "epoch_history"):
        source = record.get(key, {}).get("path")
        if not source:
            continue
        target = cache / (key + ".jsonl")
        if not target.exists():
            tmp = target.with_suffix(".tmp")
            tmp.write_bytes((root / source).read_bytes())
            tmp.replace(target)
        frozen[key]["path"] = str(target.resolve())
    return frozen


def select_inventory(data, pilot=False):
    if not pilot:
        return data["runs"], data["artifacts"]
    runs = [r for r in data["runs"] if r["id"] in data["pilot"]["run_ids"]]
    selected = set(data["pilot"]["artifact_ids"])
    selected.update(r[k] for r in runs for k in ("embedding_collection_id", "coordinate_artifact_id") if r.get(k))
    byid = {a["id"]: a for a in data["artifacts"]}
    pending = list(selected)
    while pending:
        identity = pending.pop()
        for parent in byid[identity]["parents"]:
            if parent["id"] not in selected:
                selected.add(parent["id"])
                pending.append(parent["id"])
    return runs, [a for a in data["artifacts"] if a["id"] in selected]


def should_upload(relative, size):
    path = Path(relative)
    # Per-neuron tables and arrays remain in the referenced collection directory.
    return len(path.parts) == 1 and size <= SMALL_LIMIT and path.suffix.lower() in {
        ".json", ".csv", ".png", ".pdf", ".svg", ".md", ".yaml", ".txt"}


def artifact_projects(data):
    if data["target"].get("pretraining_project"):
        return {a["id"]: (data["target"]["pretraining_project"] if a.get("kind") == "checkpoints"
            else data["target"].get("analysis_project", data["target"]["project"])) for a in data["artifacts"]}
    runs = {r["source"]: r for r in data["runs"]}
    project = data["target"]["project"]
    sandbox = data["target"].get("sandbox_project", project)
    support_outputs = {identity for workflow in data.get("workflows", [])
        if any(word in workflow["source"].lower() for word in SUPPORT)
        for identity in workflow.get("recorded_output_ids", []) + workflow.get("planned_artifact_ids", [])}
    result = {}
    for a in data["artifacts"]:
        owner = runs.get(a.get("training_run"))
        support = a["id"] in support_outputs or any(w in (a.get("label") or "").lower() for w in SUPPORT)
        result[a["id"]] = owner["target_project"] if owner else sandbox if support else project
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    data = read(migration_directory() / "inventory.json")
    runs, artifacts = select_inventory(data, args.pilot)
    plan = {"entity": data["target"]["entity"], "projects": dict(Counter(r["target_project"] for r in runs)),
        "runs": len(runs), "registered_artifacts": len(artifacts),
        "active_offline_deferred": [r["id"] for r in runs if r["offline_recordings"] and r["recorded_state"] in ACTIVE],
        "max_uploaded_file_bytes": SMALL_LIMIT, "large_payloads": "cluster references only"}
    write(REPORTS / ("pilot_upload_plan.json" if args.pilot else "upload_plan.json"), plan)
    print(json.dumps(plan), flush=True)


if __name__ == "__main__":
    main()
