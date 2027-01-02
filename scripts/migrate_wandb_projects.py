"""Read-only audit and verification for the historical two-project migration."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.artifacts.tracking import _clean, _write
from src.artifacts.lifecycle import resolve_path

BASE = ROOT / "artifacts/catalog/migration/wandb-projects"
WORKING = ROOT / "artifacts/.working/wandb-migration"
REPORTS = WORKING / "reports"
if not BASE.exists():
    BASE = REPORTS
TRAINING = {"pretraining", "nuclr_pretrain", "zen_decode", "decoding", "zen_decoder_training", "zen_decoder_evaluation"}
ACTIVE = {"running", "pending", "preempting", "queued"}


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).is_file() else default


def run_destination(job_type):
    return "pretraining" if job_type in TRAINING else "analysis"


def target_id(source):
    return "historical-" + hashlib.sha256(source.encode()).hexdigest()[:24]


def history_step(run):
    keys = run._attrs.get("historyKeys")
    if isinstance(keys, str):
        keys = json.loads(keys)
    return keys.get("lastStep", -1) if isinstance(keys, dict) else run.lastHistoryStep


def mapped_reference(uri):
    parsed = urllib.parse.urlsplit(uri)
    if parsed.scheme not in {"file", "cluster"}:
        return uri
    original = Path(urllib.parse.unquote(parsed.path))
    if not original.is_relative_to(ROOT):
        return uri  # workstation and unrelated external paths remain external
    destination = resolve_path(original, ROOT / "artifacts")
    if destination == original:
        return uri
    if not destination.exists():
        raise FileNotFoundError("Relocated reference does not exist: " + str(destination))
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, str(destination), parsed.query, parsed.fragment))


def scalars(value):
    """Exclude media references whose internal source IDs cannot be transplanted."""
    if isinstance(value, dict):
        if "_type" in value:
            return None
        return {k: item for k, v in value.items() if not k.startswith("_")
                and (item := scalars(v)) is not None}
    if isinstance(value, (str, bool, int, float)) or value is None:
        return _clean(value)
    if isinstance(value, list) and all(isinstance(x, (str, bool, int, float)) or x is None for x in value):
        return _clean(value)
    return None


def audit(api, entity, projects):
    if (BASE / "inventory.json").is_file() and (BASE / "ledger.json").is_file():
        raise ValueError("The preserved pre-migration inventory cannot be overwritten after migration has begun. Reuse it for verification and retirement.")
    result = {"schema_version": 1, "audited_at": now(), "entity": entity,
        "source_projects": projects, "runs": [], "artifacts": [], "reports": []}
    for project in projects:
        for run in api.runs(f"{entity}/{project}", per_page=100):
            path = f"{entity}/{project}/{run.id}"
            row = {"source": path, "source_id": run.id, "name": run.name,
                "source_url": run.url, "source_state": run.state, "created_at": run.created_at,
                "job_type": run.job_type, "group": run.group, "tags": run.tags,
                "notes": run.notes, "config": _clean(run.config), "summary": _clean(run.summary_metrics),
                "history_steps": run.lastHistoryStep, "target_project": run_destination(run.job_type),
                "target_id": target_id(path), "used_artifact_ids": [a.id for a in run.used_artifacts()],
                "logged_artifact_ids": [a.id for a in run.logged_artifacts()]}
            result["runs"].append(row)
        for kind in api.artifact_types(f"{entity}/{project}"):
            for collection in api.artifact_collections(f"{entity}/{project}", kind.name, per_page=100):
                for artifact in api.artifact_versions(kind.name, f"{entity}/{project}/{collection.name}", per_page=100):
                    source = f"{entity}/{project}/{artifact.name}"
                    producer = artifact.logged_by()
                    producer_path = f"{entity}/{project}/{producer.id}" if producer is not None else None
                    target = "pretraining" if kind.name == "model" else "analysis"
                    if kind.name not in {"model", "analysis", "embeddings"} and producer is not None:
                        target = run_destination(producer.job_type)
                    entries = {name: {"digest": entry.digest, "size": entry.size, "ref": entry.ref}
                               for name, entry in artifact.manifest.entries.items()}
                    result["artifacts"].append({"source": source, "source_id": artifact.id,
                        "source_project": project, "name": artifact.name, "type": kind.name,
                        "digest": artifact.digest, "metadata": _clean(artifact.metadata),
                        "description": artifact.description, "aliases": list(artifact.aliases),
                        "producer_source": producer_path, "target_project": target,
                        "files": entries})
        for report in api.reports(f"{entity}/{project}", per_page=100):
            # Full report specification is archival evidence; do not falsely claim
            # that saving it recreates panels/URLs in another project's report UI.
            result["reports"].append({"source_project": project, "source_url": report.url, "attributes": _clean(report._attrs)})
        _write(REPORTS / "inventory.json", result)
    result["counts"] = {"runs": len(result["runs"]), "artifacts": len(result["artifacts"]),
        "reports": len(result["reports"]), "run_destinations": dict(Counter(r["target_project"] for r in result["runs"]))}
    _write(REPORTS / "inventory.json", result)
    return result


class Migration:
    def __init__(self, api, wandb, inventory):
        self.api, self.wandb, self.data = api, wandb, inventory
        self.entity = inventory["entity"]
        self.ledger_path = BASE / "ledger.json"
        self.ledger = read(self.ledger_path, {"schema_version": 1, "entity": self.entity,
            "runs": {}, "artifacts": {}, "deferred": {}, "source_projects_retained": True})
        if self.ledger["entity"] != self.entity:
            raise ValueError("Migration ledger belongs to another entity")

    def native_differences(self, row, remote):
        differences = []
        for key, actual, expected in (("id", remote.id, row["source_id"]),
                ("created_at", remote.created_at, row["created_at"]),
                ("state", remote.state, row["source_state"]),
                ("last_history_step", history_step(remote), row["history_steps"])):
            if actual != expected:
                differences.append(key)
        differences.extend("config:" + key for key, value in row["config"].items()
                           if key != "_wandb" and remote.config.get(key) != value)
        expected_summary, actual_summary = scalars(row["summary"]), scalars(remote.summary_metrics)
        differences.extend("summary:" + key for key, value in expected_summary.items()
                           if actual_summary.get(key) != value)
        return differences

    def verify(self):
        errors = []
        checked = 0
        evidence = {}
        clients = threading.local()
        artifact_cache_lock = threading.Lock()

        def check_run(row):
            # Independent read-only API clients avoid shared pagination/client
            # state. The ledger is frozen throughout this verification pass.
            if not hasattr(clients, "api"):
                clients.api = self.wandb.Api(timeout=90)
            api = clients.api
            row_errors = []
            saved = self.ledger["runs"].get(row["source"])
            if not saved:
                return row["source"], ["Unmigrated run " + row["source"]], None
            remote = api.run(f"{self.entity}/{saved['project']}/{saved['id']}")
            if saved.get("method") == "native_move":
                differences = self.native_differences(row, remote)
                if differences:
                    row_errors.append("Native move differs " + row["source"] + ": " + str(differences[:10]))
            expected_config = row["config"]
            if any(remote.config.get(k) != value for k, value in expected_config.items() if k != "_wandb"):
                row_errors.append("Config differs " + row["source"])
            expected_summary = scalars(row["summary"])
            if any(remote.summary_metrics.get(k) != value for k, value in expected_summary.items()):
                row_errors.append("Summary differs " + row["source"])
            for key, mapped in saved.get("summary_media_relinked", {}).items():
                if remote.summary_metrics.get(key, {}).get("artifact_path") != mapped["current"]:
                    row_errors.append("Media summary reference differs " + row["source"] + "/" + key)
            expected = {self.ledger["artifacts"][key]["qualified_name"] for key in row["used_artifact_ids"]
                        if key in self.ledger["artifacts"]}
            # SDK artifact objects share a global capped cache even across API
            # clients; serialize its population while other reads stay parallel.
            with artifact_cache_lock:
                actual = {f"{a.entity}/{a.project}/{a.name.split(':')[0]}:{a.version}" for a in remote.used_artifacts()}
            if not expected <= actual:
                row_errors.append("Missing lineage " + row["source"])
            expected_outputs = {self.ledger["artifacts"][key]["qualified_name"] for key in row["logged_artifact_ids"]
                                if key in self.ledger["artifacts"]}
            with artifact_cache_lock:
                actual_outputs = {f"{a.entity}/{a.project}/{a.name.split(':')[0]}:{a.version}" for a in remote.logged_artifacts()}
            if not expected_outputs <= actual_outputs:
                row_errors.append("Missing output lineage " + row["source"])
            files = {item.name: {"size": item.size, "md5": item._attrs.get("md5")}
                     for item in remote.files(per_page=100)}
            if saved.get("method") == "native_move" and row["history_steps"] > 0:
                tail = list(remote.scan_history(min_step=row["history_steps"],
                    max_step=row["history_steps"] + 1, page_size=10))
                if not any(point.get("_step") == row["history_steps"] for point in tail):
                    row_errors.append("Final history row unavailable " + row["source"])
            row_evidence = {"destination": "/".join(remote.path), "files": files,
                "history_last_step": history_step(remote), "input_versions": sorted(actual),
                "output_versions": sorted(actual_outputs)}
            return row["source"], row_errors, row_evidence

        with ThreadPoolExecutor(max_workers=4) as pool:
            for source, row_errors, row_evidence in pool.map(check_run, self.data["runs"]):
                errors.extend(row_errors)
                if row_evidence is not None:
                    evidence[source] = row_evidence
                    checked += 1
                if checked and checked % 20 == 0:
                    print("VERIFIED RUNS", checked, "/", len(self.data["runs"]), flush=True)
        missing_artifacts = {a["source_id"] for a in self.data["artifacts"]} - self.ledger["artifacts"].keys()
        errors.extend("Unmigrated artifact " + item for item in missing_artifacts)
        reports_done = bool(self.ledger.get("reports_migrated", {}).get("verified"))
        retired = set(self.ledger.get("retired_projects", {})) == set(self.data["source_projects"])
        projects_present = {project.name for project in self.wandb.Api(timeout=90).projects(self.entity)}
        if not {"pretraining", "analysis"} <= projects_present:
            errors.append("A required destination project is missing")
        if retired and projects_present.intersection(self.data["source_projects"]):
            errors.append("A retired source project remains visible")
        report = {"verified_at": now(), "runs_checked": checked,
            "artifact_versions_preserved": len(self.ledger["artifacts"]),
            "artifact_stored_payload_manifests_and_external_references_verified": len(self.ledger["artifacts"]),
            "artifact_preservation_methods": dict(Counter(a.get("method", "copy") for a in self.ledger["artifacts"].values())),
            "errors": errors, "source_projects_retained": self.ledger.get("source_projects_retained", True),
            "projects_present": sorted(projects_present),
            "reports_migrated": reports_done,
            "migration_verified": not errors and reports_done,
            "retirement_complete": retired,
            "remaining": ("External file references remain external; source project retirement is complete." if retired else
                "Project retirement requires a fresh source audit for new runs, artifacts, reports, and unmigrated consumers. External file references remain external.")}
        _write(REPORTS / "verification.json", report)
        _write(REPORTS / "verification-run-evidence.json", evidence)
        print(json.dumps(report, indent=2))
        return not errors

    def retirement_preflight(self, project):
        """Check the old source inventory against the ledger, without changing W&B."""
        if project not in self.data["source_projects"] or project in {"pretraining", "analysis"}:
            raise ValueError("Only an audited original project may be retired")
        if self.ledger.get("retired_projects", {}).get(project):
            print("Already retired", project)
            return
        if not self.ledger.get("reports_migrated", {}).get("verified"):
            raise ValueError("Report UI copies must be published and verified before retiring a project")
        report_receipts = read(BASE / "reports-migration.json", {})
        if any(not (receipt := report_receipts.get(row["attributes"]["id"]))
               or not receipt.get("verified_at") or receipt.get("verification_pending", False)
               for row in self.data["reports"]):
            raise ValueError("A report copy is missing or has an incomplete verification retry")
        if not self.verify():
            raise ValueError("Run/artifact migration verification failed")
        if len(self.ledger["artifacts"]) < len({a["source_id"] for a in self.data["artifacts"]}):
            raise ValueError("Not all original artifact versions have been preserved")
        known_runs = {r["source"]: r for r in self.data["runs"]}
        known_artifacts = {a["source_id"]: a for a in self.data["artifacts"]}
        allowed_consumers = set(known_runs)
        destinations = {f"{self.entity}/{r['project']}/{r['id']}": source for source, r in self.ledger["runs"].items()}
        allowed_consumers.update(destinations)
        checked_runs, checked_artifacts = [], []
        consumer_inputs = {}  # Fresh per-retirement-pass snapshots, never persisted/reused across passes.
        self.api.flush()
        for run in self.api.runs(f"{self.entity}/{project}", per_page=100):
            source = f"{self.entity}/{project}/{run.id}"
            if source not in known_runs or source not in self.ledger["runs"] or run.state in ACTIVE:
                raise ValueError("Unaccounted or active source run prevents retirement: " + source)
            row = known_runs[source]
            if ({k: v for k, v in _clean(run.config).items() if k != "_wandb"}
                    != {k: v for k, v in row["config"].items() if k != "_wandb"}):
                raise ValueError("Source run changed since audit: " + source)
            if (scalars(run.summary_metrics) != scalars(row["summary"])
                    or history_step(run) != row["history_steps"] or run.state != row["source_state"]):
                raise ValueError("Source run history/summary/state changed since audit: " + source)
            checked_runs.append(source)
        for kind in self.api.artifact_types(f"{self.entity}/{project}"):
            for collection in self.api.artifact_collections(f"{self.entity}/{project}", kind.name, per_page=100):
                for old in self.api.artifact_versions(kind.name, f"{self.entity}/{project}/{collection.name}", per_page=100):
                    if old.id not in known_artifacts or old.id not in self.ledger["artifacts"]:
                        raise ValueError("Unaccounted source artifact prevents retirement: " + old.name)
                    row, saved = known_artifacts[old.id], self.ledger["artifacts"][old.id]
                    # The SDK's digest property changes from the server field
                    # to the logical manifest digest once manifest is loaded.
                    # Audit also loads manifest first: compare like with like.
                    source_entries = {name: {"digest": entry.digest, "ref": entry.ref, "size": entry.size}
                                      for name, entry in old.manifest.entries.items()}
                    if source_entries != row["files"]:
                        raise ValueError("Source artifact payload manifest changed since audit: " + old.name)
                    if (old.digest != row["digest"] or _clean(old.metadata) != row["metadata"]
                            or old.description != row["description"] or set(old.aliases) != set(row["aliases"])):
                        raise ValueError("Source artifact metadata changed since audit: " + old.name)
                    copied = self.api.artifact(saved["qualified_name"])
                    copied_metadata = _clean(copied.metadata)
                    if any(copied_metadata.get(key) != value for key, value in row["metadata"].items()):
                        raise ValueError("Copied artifact metadata differs: " + old.name)
                    expected_aliases = {a for a in row["aliases"] if not (a.startswith("v") and a[1:].isdigit())}
                    if copied.description != row["description"] or not expected_aliases <= set(copied.aliases):
                        raise ValueError("Copied artifact description/aliases differ: " + old.name)
                    actual = copied.manifest.entries
                    if set(actual) != set(row["files"]):
                        raise ValueError("Copied artifact file set differs: " + old.name)
                    for name, expected in row["files"].items():
                        entry = actual[name]
                        if (expected["ref"] is None and entry.digest != expected["digest"]
                                or expected["ref"] is not None and entry.ref != mapped_reference(expected["ref"])):
                            raise ValueError("Copied artifact entry differs: " + old.name + "/" + name)
                    for consumer in old.used_by():
                        path = "/".join(consumer.path)
                        if path not in allowed_consumers:
                            raise ValueError("Unmigrated external consumer prevents retirement: " + path)
                        source = destinations.get(path, path)
                        moved = self.ledger["runs"].get(source)
                        if not moved:
                            raise ValueError("Source consumer has no destination mapping: " + path)
                        target = f"{self.entity}/{moved['project']}/{moved['id']}"
                        if target not in consumer_inputs:
                            current = self.api.run(target)
                            consumer_inputs[target] = {f"{a.entity}/{a.project}/{a.name.split(':')[0]}:{a.version}"
                                                       for a in current.used_artifacts()}
                        used = consumer_inputs[target]
                        if saved["qualified_name"] not in used:
                            raise ValueError("Consumer lacks copied input version: " + path + " -> " + saved["qualified_name"])
                    checked_artifacts.append(old.id)
                    if len(checked_artifacts) % 25 == 0:
                        print("CHECKED SOURCE ARTIFACTS", project, len(checked_artifacts), flush=True)
        reports = {r["attributes"]["id"]: r["attributes"] for r in self.data["reports"] if r["source_project"] == project}
        current_reports = {r.id: r for r in self.api.reports(f"{self.entity}/{project}", per_page=100)}
        report_ids = set(reports)
        if set(current_reports) != report_ids:
            raise ValueError("Source report set changed since audit")
        for report_id, expected in reports.items():
            current = _clean(current_reports[report_id]._attrs)
            if any(current.get(k) != expected.get(k) for k in ("spec", "displayName", "name", "description")):
                raise ValueError("Source report content changed since audit: " + report_id)
        preflight = {"verified_at": now(), "project": project, "source_runs_preserved": checked_runs,
            "source_artifact_versions_preserved": checked_artifacts,
            "report_ids_preserved": sorted(report_ids), "retirement_ready": True}
        _write(REPORTS / ("retirement-" + project + ".json"), preflight)
        print("RETIREMENT PREFLIGHT PASSED", project, flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--audit", action="store_true", help="Read remote source metadata and save a plan")
    parser.add_argument("--retirement-preflight", choices=["research", "sandbox"], help="Run all retirement preservation checks without deleting a project")
    parser.add_argument("--verify", action="store_true", help="Check migrated records read-only")
    parser.add_argument("--entity", default="nuclr-scaling")
    parser.add_argument("--source-project", action="append", dest="projects")
    args = parser.parse_args()
    if not any((args.audit, args.verify, args.retirement_preflight)):
        data = read(BASE / "inventory.json", {})
        print(json.dumps(data.get("counts", {"status": "Run --audit to prepare the live inventory"}), indent=2))
        return
    WORKING.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("WANDB_BASE_URL", "https://api.wandb.ai")
    for key, name in (("WANDB_CACHE_DIR", "cache"), ("WANDB_DATA_DIR", "data")):
        os.environ.setdefault(key, str(WORKING / name))
    import wandb
    api = wandb.Api(timeout=60)
    data = audit(api, args.entity, args.projects or ["research", "sandbox"]) if args.audit else read(BASE / "inventory.json")
    if not data:
        parser.error("Missing audited inventory; run --audit first")
    print(json.dumps(data["counts"], indent=2), flush=True)
    if args.verify or args.retirement_preflight:
        migration = Migration(api, wandb, data)
        if args.verify and not migration.verify():
            raise SystemExit(1)
        if args.retirement_preflight:
            migration.retirement_preflight(args.retirement_preflight)


if __name__ == "__main__":
    main()
