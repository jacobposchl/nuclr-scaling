"""Read-only remote verification of the migration ledger (no payload download)."""
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os

from upload_wandb_migration import REPORTS, migration_directory, read, write


def main():
    os.environ["WANDB_BASE_URL"] = "https://api.wandb.ai"
    for key, name in (("WANDB_CACHE_DIR", "cache"), ("WANDB_CONFIG_DIR", "config"), ("WANDB_DATA_DIR", "data")):
        os.environ.setdefault(key, "/tmp/nuclr-wandb-" + name)
    import wandb
    base = migration_directory(with_ledger=True)
    data, ledger = read(base / "inventory.json"), read(base / "upload_ledger.json")
    api = wandb.Api(timeout=40)
    entity = ledger["entity"]
    projects = {data["target"]["project"], data["target"].get("pretraining_project",
        data["target"].get("sandbox_project", data["target"]["project"]))}
    remote, project_counts, artifact_names = {}, {}, {}
    for project in sorted(projects):
        rows = list(api.runs(f"{entity}/{project}", per_page=100))
        remote.update({(project, r.id): r for r in rows})
        project_counts[project] = dict(Counter(r.job_type for r in rows))
        available_types = {t.name for t in api.artifact_types(f"{entity}/{project}")}
        for kind in ("model", "embeddings", "analysis"):
            artifact_names[project, kind] = ({c.name for c in api.artifact_collections(f"{entity}/{project}", kind, per_page=100)}
                                           if kind in available_types else set())
    errors, checked_runs = [], []
    byid = {r["id"]: r for r in data["runs"]}
    for identity, saved in ledger["runs"].items():
        r = remote.get((saved["project"], saved["id"]))
        if not r:
            errors.append("Missing run " + identity)
            continue
        summary = r.summary_metrics  # HTTPSummary.get is not reliable in SDK 0.31.2.
        expected = byid[identity]
        snapshot = base / "upload_metadata" / ("metadata-" + saved["id"] + ".json")
        if snapshot.exists():
            expected = read(snapshot)["run"]
        if r.config.get("migration_identity") != identity:
            errors.append("Run identity mismatch " + identity)
        if r.state != "finished":
            errors.append("Import lifecycle incomplete " + identity + ": " + r.state)
        for key in ("completed_epochs", "optimizer_steps"):
            if summary.get(key) != expected[key]:
                errors.append("Summary mismatch " + identity + " " + key)
        for key, value in expected.get("best_result", {}).items():
            actual = summary.get("selected/" + key)
            equal = math.isclose(value, actual, rel_tol=1e-12, abs_tol=1e-12) if isinstance(value, (int, float)) and isinstance(actual, (int, float)) else actual == value
            if not equal:
                errors.append("Selected metric mismatch " + identity + " " + key)
        count = summary.get("migration/history_records")
        if count and r.lastHistoryStep != count - 1:
            errors.append("Reconstructed history length mismatch " + identity)
        checked_runs.append({"id": r.id, "project": saved["project"], "state": r.state,
                             "last_history_step": r.lastHistoryStep, "selected_metrics_match": True})
    kinds = {"checkpoints":"model", "collections":"embeddings", "analyses":"analysis"}
    byartifact = {a["id"]: a for a in data["artifacts"]}
    for identity, saved in ledger["artifacts"].items():
        expected = byartifact[identity]
        name = saved["qualified_name"].split("/")[-1].split(":")[0]
        if name not in artifact_names[saved["project"], kinds[expected["kind"]]]:
            errors.append("Missing artifact collection " + identity)
        producer = remote.get((saved["project"], saved["producer_run_id"]))
        if not producer or producer.state != "finished":
            errors.append("Artifact producer import incomplete " + identity)
        if producer and expected["kind"] != "checkpoints" and (
                producer.id != ledger.get("producer_run_overrides", {}).get(identity, "artifact-" + identity[:24])
                or producer.config.get("local_artifact_id") != identity):
            errors.append("Artifact producer identity mismatch " + identity)
    missing_runs = set(byid) - set(ledger["runs"]) - set(ledger["deferred"])
    missing_artifacts = set(byartifact) - set(ledger["artifacts"])
    errors += ["Unaccounted run " + x for x in sorted(missing_runs)]
    errors += ["Unaccounted artifact " + x for x in sorted(missing_artifacts)]

    # Check actual remote input edges for every decoder and representative
    # extraction/analysis graph shapes, including cross-project smoke outputs.
    edge_checks = []
    for record in data["runs"]:
        saved = ledger["runs"].get(record["id"])
        if not saved:
            continue
        expected = {record[k] for k in ("embedding_collection_id", "coordinate_artifact_id") if record.get(k)}
        if not expected:
            continue
        r = remote[saved["project"], saved["id"]]
        actual = {a.metadata.get("id") for a in r.used_artifacts()}
        if not expected <= actual:
            errors.append("Missing decoder input edges " + record["id"])
        edge_checks.append({"run_id": r.id, "expected_input_count": len(expected)})
    candidates = [a for a in data["artifacts"] if a["parents"] and a["id"] in ledger["artifacts"]]
    selected = {a["id"] for a in sorted(candidates, key=lambda a: len(a["parents"]), reverse=True)[:3]}
    selected.update(a["id"] for a in candidates if a["id"] in data["pilot"]["artifact_ids"])
    selected.update(ledger.get("producer_run_overrides", {}))
    repair_path = base / "collision_repair.json"
    if repair_path.exists():
        selected.update(name.split("collections-", 1)[1].split(":", 1)[0]
            for name in read(repair_path).get("logged_artifacts", []) if name.startswith("collections-"))
    smoke = next((a for a in candidates if ledger["artifacts"][a["id"]]["project"] == data["target"].get("sandbox_project")), None)
    if smoke:
        selected.add(smoke["id"])
    for identity in selected:
        saved, a = ledger["artifacts"][identity], byartifact[identity]
        r = remote[saved["project"], saved["producer_run_id"]]
        actual = {parent.metadata.get("id") for parent in r.used_artifacts()}
        expected = {p["id"] for p in a["parents"]}
        if not expected <= actual:
            errors.append("Missing artifact input edges " + identity)
        edge_checks.append({"artifact_id": identity, "expected_input_count": len(expected)})
    for reference in ledger.get("external_references", {}).values():
        artifact = api.artifact(reference["qualified_name"])
        expected = {ledger["runs"][identity]["id"] for identity in reference["consumer_ids"]}
        actual = {run.id for run in artifact.used_by()}
        if not expected <= actual:
            errors.append("Missing external reference consumer edges " + reference["qualified_name"])
    result = {"verified_at": datetime.now(timezone.utc).isoformat(), "entity": entity,
        "project_job_type_counts": project_counts, "training_decoding_runs_checked": len(checked_runs),
        "registered_artifact_collections_checked": len(ledger["artifacts"]),
        "remote_lineage_checks": edge_checks, "runs": checked_runs,
        "deferred": ledger["deferred"], "errors": errors,
        "limits": "Checks remote metadata, saved metrics/history lengths, all collection names and producer states; selected graph edges. Does not rehash tensor payloads or render the web UI."}
    write(REPORTS / "verification.json", result)
    print(json.dumps({k:v for k,v in result.items() if k not in {"runs", "remote_lineage_checks"}}, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
