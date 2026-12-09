"""Migrate historical evidence into the two-project workflow with verification.

The exposed moveRuns service operation preserves original IDs, history, state,
and creation time. Use --move-runs after --audit. --upload --artifacts-only copies
artifact versions and reconnects moved producers/consumers. --upload alone is
the explicit reconstruction fallback. --retire-project is a separate, guarded
final operation after preservation and a fresh source audit have passed.
Run on an authorized allocation. Recreate report UI layouts separately with
migrate_wandb_reports.py after all source runs have verified target mappings.
"""

import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import netrc
import os
from pathlib import Path
import sys
import threading
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.artifacts.tracking import _clean, _write
from src.artifacts.store import ArtifactStore
from src.artifacts.tracking import receipt_path
from src.artifacts.lifecycle import resolve_path

BASE = ROOT / "artifacts/catalog/migration/wandb-projects"
WORKING = ROOT / "artifacts/.working/wandb-migration"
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


def graphql(query, variables):
    """Authenticated exposed service API; never print credentials."""
    endpoint = os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai").rstrip("/")
    key = os.environ.get("WANDB_API_KEY") or netrc.netrc().authenticators(urllib.parse.urlparse(endpoint).hostname)[2]
    request = urllib.request.Request(endpoint + "/graphql", data=json.dumps({"query": query,
        "variables": variables}).encode(), headers={"Content-Type": "application/json",
        "Authorization": "Basic " + base64.b64encode(("api:" + key).encode()).decode()})
    result = json.load(urllib.request.urlopen(request, timeout=60))
    if result.get("errors"):
        raise RuntimeError(result["errors"])
    return result["data"]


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
        _write(BASE / "inventory.json", result)
    result["counts"] = {"runs": len(result["runs"]), "artifacts": len(result["artifacts"]),
        "reports": len(result["reports"]), "run_destinations": dict(Counter(r["target_project"] for r in result["runs"]))}
    _write(BASE / "inventory.json", result)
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
        self.settings = wandb.Settings(init_timeout=90, x_service_wait=60, x_disable_stats=True,
            x_disable_meta=True, disable_git=True, disable_code=True, quiet=True, console="off")
        available = {project.name for project in api.projects(self.entity)}
        self.existing = {(project, run.id): run for project in ("pretraining", "analysis")
            if project in available for run in api.runs(f"{self.entity}/{project}", per_page=100)}
        self.uploaders = {}

    def artifact_uploader(self, project):
        if project not in self.uploaders:
            source = "artifact-migration:" + self.entity + "/" + project
            self.uploaders[project] = self.start({"source": source,
                "source_url": "https://wandb.ai/" + self.entity, "source_state": "published",
                "created_at": self.data["audited_at"], "config": {"purpose": "organization_migration"},
                "target_id": "historical-artifact-migration" + ("-analysis" if project == "analysis" else ""), "target_project": project,
                "name": "Historical artifact migration", "job_type": "artifact_migration"})
        return self.uploaders[project]

    def finish_uploaders(self, exit_code=0):
        for run in self.uploaders.values():
            run.finish(exit_code=exit_code)
        self.uploaders.clear()

    def save(self):
        self.ledger["updated_at"] = now()
        _write(self.ledger_path, self.ledger)

    def _record_native(self, row, remote, task, repaired=False):
        self.ledger["runs"][row["source"]] = {"id": remote.id, "project": row["target_project"],
            "url": remote.url, "method": "native_move", "created_at": remote.created_at,
            "source_state": remote.state, "last_history_step": history_step(remote),
            "move_task": task, "metadata_restored_from_snapshot": repaired, "verified": True}
        self.save()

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

    def repair_native(self, row):
        """Restore audited metadata if native move indexing lost config/summary.

        Never repair a different run or changed history/state. This operation
        does not initialize/resume training or append metric history.
        """
        task_file = BASE / "move-tasks" / (target_id(row["source"]) + ".json")
        task = read(task_file)
        if not task or task["source"] != row["source"]:
            raise ValueError("No recorded native move task for this source")
        self.api.flush()
        remote = self.api.run(f"{self.entity}/{row['target_project']}/{row['source_id']}")
        differences = self.native_differences(row, remote)
        if any(not d.startswith(("config:", "summary:")) for d in differences):
            raise ValueError("Cannot repair changed identity/history/state: " + str(differences[:10]))
        conflicting = ["config:" + key for key, value in row["config"].items()
                       if key != "_wandb" and key in remote.config and remote.config[key] != value]
        # Native moves can blank indexed config fields while the original
        # uploaded config.yaml remains intact. Restore such fields only when
        # that independent uploaded evidence matches the pre-move snapshot.
        blank = [item.split(":", 1)[1] for item in conflicting
                 if remote.config[item.split(":", 1)[1]] == ""]
        if blank:
            import yaml
            evidence = remote.file("config.yaml").download(
                root=str(WORKING / "native-config-evidence" / remote.id), replace=True)
            uploaded = yaml.safe_load(Path(evidence.name).read_text())
            proven = {key for key in blank if isinstance(uploaded.get(key), dict)
                      and uploaded[key].get("value") == row["config"][key]}
            conflicting = [item for item in conflicting if item.split(":", 1)[1] not in proven]
        current_summary = scalars(remote.summary_metrics)
        conflicting.extend("summary:" + key for key, value in scalars(row["summary"]).items()
                           if key in current_summary and current_summary[key] != value)
        if conflicting:
            raise ValueError("Refusing to overwrite nonempty conflicting moved metadata: " + str(conflicting[:20]))
        if any(d.startswith("config:") for d in differences):
            remote.config.update(row["config"])
            remote.update()
        if any(d.startswith("summary:") for d in differences):
            remote.summary.update(row["summary"])
        remaining = []
        for _ in range(36):
            self.api.flush()
            remote = self.api.run(f"{self.entity}/{row['target_project']}/{row['source_id']}")
            remaining = self.native_differences(row, remote)
            if not remaining:
                break
            time.sleep(5)
        if remaining:
            raise ValueError("Native move metadata repair not verified: " + str(remaining[:20]))
        self._record_native(row, remote, task["task"], repaired=bool(differences))
        print("VERIFIED NATIVE", row["source"], "restored_metadata_fields", len(differences), flush=True)

    def move_runs(self, rows):
        """Native same-team moves retain the run ID, history, creation time and state.

        This uses the exposed moveRuns service operation (also used by the app),
        not a Python SDK run-copy operation. The one colliding inventory ID is
        retained via the explicit reconstruction fallback.
        """
        available = {project.name for project in self.api.projects(self.entity)}
        for project in ("pretraining", "analysis"):
            if project not in available:
                self.api.create_project(project, self.entity)
        used = set(self.existing)
        groups, pending = {}, {}
        for row in rows:
            source = row["source"]
            if source in self.ledger["runs"]:
                continue
            if row["source_state"] in ACTIVE:
                self.ledger["deferred"][source] = "Source still active"
                self.save()
                continue
            key = row["target_project"], row["source_id"]
            if key in used:
                task_file = BASE / "move-tasks" / (target_id(source) + ".json")
                if task_file.is_file():
                    pending[source] = (row, read(task_file)["task"])
                    continue
                self.copy_run(row)
                continue
            source_project = source.split("/")[1]
            groups.setdefault((source_project, row["target_project"]), []).append(row)
            used.add(key)
        tasks = []
        for (source_project, destination), selected in groups.items():
            query = "mutation($input:MoveRunsInput!){moveRuns(input:$input){task{id state progress result}}}"
            payload = {"sourceEntityName": self.entity, "sourceProjectName": source_project,
                "destinationEntityName": self.entity, "destinationProjectName": destination,
                "filters": json.dumps({"name": {"$in": [row["source_id"] for row in selected]}})}
            task = graphql(query, {"input": payload})["moveRuns"]["task"]
            for row in selected:
                _write(BASE / "move-tasks" / (target_id(row["source"]) + ".json"),
                       {"source": row["source"], "input": payload, "task": task})
                pending[row["source"]] = (row, task)
            tasks.append(task)
            print("MOVE GROUP", source_project, destination, len(selected), task["id"], flush=True)
        for task in tasks:
            started = time.monotonic()
            while task["state"] in {"PENDING", "RUNNING"}:
                if time.monotonic() - started > 300:
                    raise TimeoutError("Move task still running: " + task["id"])
                time.sleep(1)
                task = graphql("query($id:ID!){task(id:$id){id state progress result}}", {"id": task["id"]})["task"]
            if task["state"] != "FINISHED":
                raise RuntimeError("Run move failed: " + str(task))
            for source, (row, original_task) in list(pending.items()):
                if original_task["id"] == task["id"]:
                    pending[source] = (row, task)
        # Metadata indexes can lag the completed move task. Re-read all pending
        # destinations in pages, allowing one collective settling window rather
        # than waiting minutes separately for every run.
        deadline = time.monotonic() + 180
        while pending:
            self.api.flush()
            current = {(project, run.id): run for project in {r[0]["target_project"] for r in pending.values()}
                for run in self.api.runs(f"{self.entity}/{project}", per_page=100)}
            for source, (row, task) in list(pending.items()):
                remote = current.get((row["target_project"], row["source_id"]))
                if remote is not None and not self.native_differences(row, remote):
                    self._record_native(row, remote, task)
                    del pending[source]
            print("NATIVE METADATA PENDING", len(pending), flush=True)
            if not pending:
                break
            if time.monotonic() >= deadline:
                for row, task in pending.values():
                    self.repair_native(row)
                break
            time.sleep(5)

    def start(self, row):
        existing = self.existing.get((row["target_project"], row["target_id"]))
        if existing and existing.config.get("organization_migration", {}).get("source_run") != row["source"]:
            raise ValueError("Refusing to overwrite an unrelated existing target run")
        working = WORKING / row["target_id"]
        working.mkdir(parents=True, exist_ok=True)
        # Preserve the original config exactly in the snapshot; the additional
        # field distinguishes this reconstruction from the original computation.
        config = dict(row["config"], organization_migration={"source_run": row["source"],
            "source_url": row["source_url"], "source_state": row["source_state"],
            "original_created_at": row["created_at"], "method": "historical reconstruction"})
        run = self.wandb.init(entity=self.entity, project=row["target_project"], id=row["target_id"],
            resume="allow", reinit="create_new", name=row["name"], job_type=row["job_type"],
            group=row.get("group") or row["job_type"], tags=list(dict.fromkeys([*(row.get("tags") or []), "historical-reconstruction"])),
            notes=(row.get("notes") or "") + "\n\nHistorical reconstruction from " + row["source_url"]
                + ". The import's lifecycle is separate from the original computation state.",
            config=config, allow_val_change=True, dir=str(working), mode="online", settings=self.settings.model_copy(deep=True))
        if run.config.get("organization_migration", {}).get("source_run") != row["source"]:
            run.finish(exit_code=1)
            raise ValueError("Existing target run has unrelated source identity")
        return run

    def copy_run(self, row):
        source = row["source"]
        if source in self.ledger["runs"]:
            return
        if row["source_state"] in ACTIVE:
            self.ledger["deferred"][source] = "Source still active; preserve it until computation ends"
            self.save()
            return
        original = self.api.run(source)
        working = WORKING / row["target_id"]
        working.mkdir(parents=True, exist_ok=True)
        history = working / "original_history.jsonl"
        if not history.exists():
            temp = history.with_suffix(".tmp")
            with temp.open("w") as stream:
                for entry in original.scan_history(page_size=1000):
                    stream.write(json.dumps(_clean(entry), allow_nan=False) + "\n")
            temp.replace(history)
        _write(working / "source_record.json", row)
        run = self.start(row)
        try:
            count = 0
            next_step = run.step
            with history.open() as stream:
                for count, line in enumerate(stream, 1):
                    entry = json.loads(line)
                    step = int(entry.pop("_step", count - 1))
                    # Preserve scalar scientific history; full original rows,
                    # including media objects, remain in the uploaded source file.
                    values = scalars(entry)
                    if step >= next_step:
                        run.log(values, step=step)
            metadata = self.wandb.Artifact("source-record-" + row["target_id"], type="historical-run-evidence",
                metadata={"source_run": source, "original_state": row["source_state"]})
            metadata.add_file(str(history), name="original_history.jsonl")
            metadata.add_file(str(working / "source_record.json"), name="source_record.json")
            # Preserve every uploaded run file, including original media. Names
            # stay within the evidence artifact to avoid overwriting SDK files.
            for source_file in original.files(per_page=100):
                local = source_file.download(root=str(working / "original_files"), replace=True)
                metadata.add_file(local.name, name="run_files/" + source_file.name)
            logged = run.log_artifact(metadata)
            logged.wait(timeout=600)
            run.summary.update(scalars(row["summary"]))
            run.summary.update({"organization/source_run": source, "organization/source_state": row["source_state"],
                "organization/history_rows": count, "organization/source_created_at": row["created_at"]})
            url = run.url
            run.finish()
            self.ledger["runs"][source] = {"id": row["target_id"], "project": row["target_project"],
                "url": url, "history_rows": count, "evidence_artifact": f"{self.entity}/{row['target_project']}/{logged.name}"}
            self.save()
        except BaseException:
            run.finish(exit_code=1)
            raise

    def copy_artifact(self, row):
        prepared = self.prepare_artifact(row)
        if prepared is not None:
            self.finish_artifact(prepared)

    def prepare_artifact(self, row):
        source_id = row["source_id"]
        if source_id in self.ledger["artifacts"]:
            return
        run = self.artifact_uploader(row["target_project"])
        try:
            # Prefix the original source project: identical sequence names in
            # research and sandbox must not collide after consolidation.
            collection = row["source_project"] + "--" + row["name"].split(":")[0]
            remapped_refs = {name: {"original": entry["ref"], "current": mapped_reference(entry["ref"])}
                for name, entry in row["files"].items() if entry["ref"] and mapped_reference(entry["ref"]) != entry["ref"]}
            recovery_name = f"{self.entity}/{row['target_project']}/{collection}:source-" + row["name"].split(":")[-1]
            if self.api.artifact_exists(recovery_name):
                committed = self.api.artifact(recovery_name)
                if committed.metadata.get("organization_migration", {}).get("source_id") != source_id:
                    raise ValueError("Existing destination alias belongs to another source: " + recovery_name)
                return row, run, committed, remapped_refs
            try:
                original = self.api.artifact(row["source"])
            except self.wandb.errors.CommError:
                # Native run moves also relocate some system history artifacts.
                # Resolve their immutable audited identity without changing the
                # preserved source path or guessing a replacement version.
                original = self.api._artifact_from_id(source_id)
            if (original is None or original.id != source_id
                    or _clean(original.metadata) != row["metadata"]
                    or original.description != row["description"]):
                raise ValueError("Source artifact identity/content differs from audit: " + row["source"])
            source_entries = {name: {"digest": entry.digest, "ref": entry.ref, "size": entry.size}
                              for name, entry in original.manifest.entries.items()}
            if source_entries != row["files"]:
                raise ValueError("Source artifact payload manifest differs from audit: " + row["source"])
            if original.digest != row["digest"]:
                raise ValueError("Source artifact digest differs from audit: " + row["source"])
            reserved_type = row["type"] in {"wandb-history", "wandb-events"}
            if reserved_type and original.project == row["target_project"]:
                native_producer = self.ledger["runs"].get(row["producer_source"])
                if not native_producer or native_producer.get("method") != "native_move":
                    raise ValueError("Moved system artifact has no verified native producer: " + row["source"])
                self.ledger["artifacts"][source_id] = {"source": row["source"],
                    "qualified_name": f"{original.entity}/{original.project}/{original.name}",
                    "url": original.url, "files_verified": len(source_entries),
                    "external_references": 0, "method": "native_move",
                    "scientific_producer_run_id": native_producer["id"],
                    "source_digest": row["digest"], "current_digest": original.digest,
                    "audited_payload_manifest_verified": True}
                self.save()
                return
            # The one reconstructed colliding support run retains its raw
            # history as a byte-identical archival product; SDK system types
            # are reserved and cannot be created by user code.
            copied_type = "historical-" + row["type"] if reserved_type else row["type"]
            copy = self.wandb.Artifact(collection, type=copied_type, description=row["description"],
                metadata=dict(row["metadata"], organization_migration={"source": row["source"],
                    "source_id": source_id, "source_type": row["type"], "source_digest": row["digest"], "relocated_references": remapped_refs}))
            downloaded = WORKING / "artifact-files" / hashlib.sha256(source_id.encode()).hexdigest()
            for name, entry in original.manifest.entries.items():
                if entry.ref:
                    # Preserve external references without fetching remote-host
                    # cluster paths. These remain references, not new backups.
                    copy.add_reference(mapped_reference(entry.ref), name=name, checksum=False)
                else:
                    # Manifest entries are unbound descriptions in current SDKs;
                    # get_entry binds the remote artifact needed for download.
                    local = original.get_entry(name).download(root=str(downloaded))
                    copy.add_file(str(local), name=name)
            aliases = ["source-" + row["name"].split(":")[-1],
                       *[a for a in row["aliases"] if not (a.startswith("v") and a[1:].isdigit())]]
            committed = run.log_artifact(copy, aliases=list(dict.fromkeys(aliases)))
            return row, run, committed, remapped_refs
        except BaseException:
            self.finish_uploaders(exit_code=1)
            raise

    def finish_artifact(self, prepared):
        row, run, committed, remapped_refs = prepared
        source_id = row["source_id"]
        try:
            committed.wait(timeout=600)
            differences = []
            actual = committed.manifest.entries
            for name, expected in row["files"].items():
                entry = actual.get(name)
                if (entry is None or (expected["ref"] is None and entry.digest != expected["digest"])
                        or (expected["ref"] is not None and entry.ref != mapped_reference(expected["ref"]))):
                    differences.append(name)
            if differences or set(actual) != set(row["files"]):
                raise ValueError("Copied artifact payload mismatch: " + str(differences[:10]))
            qualified = f"{self.entity}/{row['target_project']}/{committed.name.split(':')[0]}:{committed.version}"
            self.ledger["artifacts"][source_id] = {"source": row["source"], "qualified_name": qualified,
                "url": committed.url, "files_verified": len(actual),
                "external_references": sum(bool(e["ref"]) for e in row["files"].values()),
                "producer_run_id": run.id, "relocated_references": remapped_refs}
            native_producer = self.ledger["runs"].get(row["producer_source"])
            if native_producer and native_producer["project"] == row["target_project"]:
                remote_producer = self.api.run(f"{self.entity}/{native_producer['project']}/{native_producer['id']}")
                remote_producer.log_artifact(committed)
                self.ledger["artifacts"][source_id]["scientific_producer_run_id"] = native_producer["id"]
            local_id = row["metadata"].get("local_artifact_id") or row["metadata"].get("id")
            local_kind = {"model": "checkpoints", "embeddings": "collections", "analysis": "analyses"}.get(row["type"])
            if local_kind and isinstance(local_id, str) and len(local_id) == 64:
                store = ArtifactStore(ROOT / "artifacts")
                if (store.path(local_kind, local_id) / "manifest.json").is_file():
                    external = any(entry["ref"] for entry in row["files"].values())
                    _write(receipt_path(store, local_kind, local_id), {
                        "schema_version": 1, "artifact_id": local_id, "kind": local_kind,
                        "entity": self.entity, "project": row["target_project"], "historical": True,
                        "state": "synced", "qualified_name": qualified, "url": committed.url,
                        "payload_policy": "reference" if external else "upload",
                        "remote_payload_complete": not external, "synchronized_at": now(),
                        "source_remote_artifact": row["source"], "producer_run_id": run.id,
                        "note": "Original remote references preserved; this does not upload additional local tensor payloads."})
            self.save()
        except BaseException:
            self.finish_uploaders(exit_code=1)
            raise

    def link_inputs(self):
        for row in self.data["runs"]:
            saved = self.ledger["runs"].get(row["source"])
            if not saved or saved.get("inputs_linked"):
                continue
            missing = set(row["used_artifact_ids"]) - self.ledger["artifacts"].keys()
            if missing:
                self.ledger["deferred"][row["source"] + ":inputs"] = sorted(missing)
                self.save()
                continue
            remote = self.api.run(f"{self.entity}/{saved['project']}/{saved['id']}")
            for source_id in row["used_artifact_ids"]:
                remote.use_artifact(self.api.artifact(self.ledger["artifacts"][source_id]["qualified_name"]))
            saved["inputs_linked"] = True
            self.ledger["deferred"].pop(row["source"] + ":inputs", None)
            self.save()

    def canonicalize_receipts(self):
        """Resolve recovery aliases once and retain immutable version names."""
        for source_id, saved in self.ledger["artifacts"].items():
            previous = saved["qualified_name"]
            if previous.rsplit(":", 1)[-1].startswith("v"):
                continue
            remote = self.api.artifact(previous)
            if remote.metadata.get("organization_migration", {}).get("source_id") != source_id:
                raise ValueError("Recovery alias identifies another source artifact: " + previous)
            current = f"{remote.entity}/{remote.project}/{remote.name.split(':')[0]}:{remote.version}"
            saved["qualified_name"] = current
            saved["remote_artifact_id"] = remote.id
            for receipt in (ROOT / "artifacts/catalog/wandb").glob("*/*/*.json"):
                record = read(receipt)
                if record.get("qualified_name") == previous:
                    record["qualified_name"] = current
                    _write(receipt, record)
            self.save()

    def link_outputs(self):
        """Preserve every original producer edge, including shared code files."""
        for row in self.data["runs"]:
            saved = self.ledger["runs"].get(row["source"])
            if not saved or saved.get("outputs_linked"):
                continue
            remote = self.api.run(f"{self.entity}/{saved['project']}/{saved['id']}")
            existing = {f"{a.entity}/{a.project}/{a.name.split(':')[0]}:{a.version}" for a in remote.logged_artifacts()}
            for source_id in row["logged_artifact_ids"]:
                copied = self.ledger["artifacts"].get(source_id)
                if copied is None:
                    raise ValueError("Producer output has not been preserved: " + source_id)
                if copied["qualified_name"] not in existing:
                    remote.log_artifact(self.api.artifact(copied["qualified_name"]))
            saved["outputs_linked"] = True
            self.save()

    def link_summary_media(self):
        """Redirect historical table summaries to copied versions before retirement.

        Scalar histories and source summaries stay preserved in the inventory;
        only references in the current summary are remapped. The two original
        inventory tables otherwise point into the soon-retired projects.
        """
        for row in self.data["runs"]:
            saved = self.ledger["runs"].get(row["source"])
            if not saved:
                continue
            updates, mappings = {}, {}
            for key, value in row["summary"].items():
                if not isinstance(value, dict) or not value.get("artifact_path"):
                    continue
                entry_name = urllib.parse.urlsplit(value["artifact_path"]).path.lstrip("/")
                matches = [a for a in self.data["artifacts"] if a["producer_source"] == row["source"]
                           and entry_name in a["files"]]
                if len(matches) != 1:
                    raise ValueError("Cannot unambiguously preserve media summary: " + row["source"] + "/" + key)
                if matches[0]["source_id"] not in self.ledger["artifacts"]:
                    self.ledger["deferred"][row["source"] + ":media:" + key] = "Required artifact copy is pending"
                    self.save()
                    continue
                copied = self.api.artifact(self.ledger["artifacts"][matches[0]["source_id"]]["qualified_name"])
                ref = copied.get_entry(entry_name).ref_url()
                updates[key] = dict(value, artifact_path=ref, _latest_artifact_path=ref)
                mappings[key] = {"original": value["artifact_path"], "current": ref}
                self.ledger["deferred"].pop(row["source"] + ":media:" + key, None)
            if updates:
                remote = self.api.run(f"{self.entity}/{saved['project']}/{saved['id']}")
                remote.summary.update(updates)
                saved["summary_media_relinked"] = mappings
                self.save()

    def preserve_reports(self):
        row = {"source": "report-archive:" + self.entity, "source_url": "https://wandb.ai/" + self.entity,
            "source_state": "archived", "created_at": self.data["audited_at"], "config": {},
            "target_id": "historical-report-archive", "target_project": "analysis",
            "name": "Historical reports and organization map", "job_type": "organization_migration"}
        _write(BASE / "reports.json", self.data["reports"])
        run = self.start(row)
        try:
            artifact = self.wandb.Artifact("historical-reports-and-project-map", type="migration-evidence")
            for filename in ("reports.json", "inventory.json", "ledger.json", "verification.json",
                             "verification-run-evidence.json", "reports-migration.json",
                             "reports-content-verification.json", "retirement-sandbox.json", "retirement-research.json"):
                if (BASE / filename).is_file():
                    artifact.add_file(str(BASE / filename), name=filename)
            expected = {name: entry.digest for name, entry in artifact.manifest.entries.items()}
            logged = run.log_artifact(artifact)
            logged.wait(timeout=600)
            qualified = f"{self.entity}/analysis/historical-reports-and-project-map:{logged.version}"
            remote = self.api.artifact(qualified)
            if {name: entry.digest for name, entry in remote.manifest.entries.items()} != expected:
                raise ValueError("Migration evidence archive manifest did not verify")
            self.ledger["reports_archived"] = {"count": len(self.data["reports"]), "url": logged.url,
                "qualified_name": qualified, "files_verified": len(expected),
                "report_ui_migrated": bool(self.ledger.get("reports_migrated", {}).get("verified")),
                "original_projects_required": self.ledger.get("source_projects_retained", True)}
            run.finish()
            self.save()
        except BaseException:
            run.finish(exit_code=1)
            raise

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
        _write(BASE / "verification.json", report)
        _write(BASE / "verification-run-evidence.json", evidence)
        print(json.dumps(report, indent=2))
        return not errors

    def retire_project(self, project, *, check_only=False):
        """Delete only a fully accounted original project after fresh checks.

        This explicit final operation is never implied by --upload or --verify.
        The authenticated service exposes deleteModel for deleting a project.
        """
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
        _write(BASE / ("retirement-" + project + ".json"), preflight)
        if check_only:
            print("RETIREMENT PREFLIGHT PASSED", project, flush=True)
            return
        record = graphql("query($entity:String!,$project:String!){project(name:$project,entityName:$entity){id name}}",
                         {"entity": self.entity, "project": project})["project"]
        if not record or record["name"] != project:
            raise ValueError("Source project identity changed")
        result = graphql("mutation($input:DeleteModelInput!){deleteModel(input:$input){success}}", {"input": {"id": record["id"]}})
        if result["deleteModel"]["success"] is not True:
            raise RuntimeError("Project retirement did not succeed")
        self.ledger.setdefault("retired_projects", {})[project] = {"retired_at": now(), "project_id": record["id"],
            "verification": str(BASE / ("retirement-" + project + ".json"))}
        self.ledger["source_projects_retained"] = set(self.ledger["retired_projects"]) != set(self.data["source_projects"])
        if "reports_archived" in self.ledger:
            self.ledger["reports_archived"]["original_projects_required"] = self.ledger["source_projects_retained"]
        self.save()
        print("RETIRED", project, flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--audit", action="store_true", help="Read remote source metadata and save a plan")
    parser.add_argument("--upload", action="store_true", help="Reconstruct records in target projects")
    parser.add_argument("--move-runs", action="store_true", help="Move original runs natively; retain original history/state/IDs")
    parser.add_argument("--repair-native", metavar="SOURCE_RUN", help="Restore metadata for one completed native move from its audited snapshot")
    parser.add_argument("--retire-project", choices=["research", "sandbox"], help="Explicit final deletion only after full migration and a fresh preservation audit")
    parser.add_argument("--retirement-preflight", choices=["research", "sandbox"], help="Run all retirement preservation checks without deleting a project")
    parser.add_argument("--artifacts-only", action="store_true", help="Copy artifacts and lineage after native moves")
    parser.add_argument("--verify", action="store_true", help="Check migrated records read-only")
    parser.add_argument("--entity", default="nuclr-scaling")
    parser.add_argument("--source-project", action="append", dest="projects")
    parser.add_argument("--limit", type=int, help="Pilot: at most this many runs and artifact versions")
    parser.add_argument("--pipeline", type=int, default=4, choices=range(1, 9), help="Bounded in-flight uploads; verification and ledger writes stay serial")
    args = parser.parse_args()
    if not any((args.audit, args.upload, args.verify, args.move_runs, args.repair_native, args.retire_project, args.retirement_preflight)):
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
    if args.upload or args.verify or args.move_runs or args.repair_native or args.retire_project or args.retirement_preflight:
        migration = Migration(api, wandb, data)
        if args.repair_native:
            row = next((r for r in data["runs"] if r["source"] == args.repair_native), None)
            if row is None:
                parser.error("Unknown source run")
            migration.repair_native(row)
        if args.move_runs:
            migration.move_runs(data["runs"][:args.limit])
        if args.upload:
            if not args.artifacts_only:
                for row in data["runs"][:args.limit]:
                    print("COPY RUN", row["source"], row["target_project"], flush=True)
                    migration.copy_run(row)
            try:
                pending = []
                for row in data["artifacts"][:args.limit]:
                    print("COPY ARTIFACT", row["source"], row["target_project"], flush=True)
                    prepared = migration.prepare_artifact(row)
                    if prepared is not None:
                        pending.append(prepared)
                    if len(pending) >= args.pipeline:
                        migration.finish_artifact(pending.pop(0))
                for prepared in pending:
                    migration.finish_artifact(prepared)
            finally:
                migration.finish_uploaders()
            migration.canonicalize_receipts()
            migration.link_inputs()
            migration.link_outputs()
            migration.link_summary_media()
            migration.preserve_reports()
        if args.verify and not migration.verify():
            raise SystemExit(1)
        if args.retire_project:
            migration.retire_project(args.retire_project)
        if args.retirement_preflight:
            migration.retire_project(args.retirement_preflight, check_only=True)


if __name__ == "__main__":
    main()
