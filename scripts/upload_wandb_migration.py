"""Import the reviewed local inventory into W&B, without training or loading tensors.

Defaults to a local plan. Use --upload to perform the authorized migration.
Large data stay on the cluster. Only explicitly inventoried metadata/figures are
uploaded; automatic code and system monitoring are disabled for historical runs.
An atomic ledger and remote identity checks make interrupted imports restartable.
"""

import argparse
import copy
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading

import yaml

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/catalog/migration/wandb"
SMALL_LIMIT = 5 * 1024 * 1024
ACTIVE = {"running", "training", "queued", "pending", "starting"}
SUPPORT = ("smoke", "validation", "preflight", "calibration", "diagnostic", "multigpu")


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


class Importer:
    def __init__(self, data, pilot=False):
        import wandb
        self.wandb = wandb
        self.lock = threading.RLock()
        self.data = data
        self.root = Path(data["source_root"])
        self.entity = data["target"]["entity"]
        self.runs, self.artifacts = select_inventory(data, pilot)
        self.projects = artifact_projects(data)
        self.ledger_path = BASE / "upload_ledger.json"
        self.ledger = read(self.ledger_path) if self.ledger_path.exists() else {
            "schema_version": 1, "entity": self.entity, "runs": {}, "artifacts": {}, "deferred": {}, "overviews": {}}
        if self.ledger["entity"] != self.entity:
            raise ValueError("Ledger entity differs from configured target")
        self.api = wandb.Api(timeout=40)
        available = {p.name for p in self.api.projects(self.entity)}
        self.remote = {}
        for project in {r["target_project"] for r in self.runs} | set(self.projects.values()):
            if project in available:
                self.remote.update({(project, r.id): r for r in self.api.runs(f"{self.entity}/{project}", per_page=100)})
        self.settings = wandb.Settings(x_disable_stats=True, x_disable_meta=True,
            disable_git=True, disable_code=True, console="off", quiet=True,
            init_timeout=90, x_service_wait=60)
        self.cache = {}
        self.generated = BASE / "upload_metadata"
        self.generated.mkdir(parents=True, exist_ok=True)

    def save(self):
        with self.lock:
            self.ledger["updated_at"] = datetime.now(timezone.utc).isoformat()
            write(self.ledger_path, self.ledger)

    def start(self, project, rid, identity, name, kind, config, tags=(), notes=""):
        remote = self.remote.get((project, rid))
        if remote and remote.config.get("migration_identity") != identity:
            raise ValueError(f"Refusing unrelated existing run {project}/{rid}")
        run = self.wandb.init(entity=self.entity, project=project, id=rid,
            reinit="create_new",
            resume="must" if remote else "never", name=name, job_type=kind,
            group=config.get("experiment_family", kind),
            tags=list(dict.fromkeys(["historical-import", *tags])),
            config=clean(dict(config, migration_identity=identity)),
            notes=notes, dir=str(BASE), mode="online", settings=self.settings.model_copy(deep=True), allow_val_change=True)
        if (run.id, run.project, run.config.get("migration_identity")) != (rid, project, identity):
            run.finish(exit_code=1)
            raise RuntimeError("W&B returned a different run identity; refusing to attach files")
        return run

    def path(self, relative):
        path = Path(relative)
        return path if path.is_absolute() else self.root / path

    def metadata_artifact(self, name, files, record, kind="run-metadata"):
        art = self.wandb.Artifact(name, type=kind, metadata={"historical_import": True})
        generated = self.generated / (name + ".json")
        write(generated, clean(record))
        art.add_file(str(generated), name="inventory_record.json")
        seen = set()
        for relative in files:
            path = self.path(relative)
            if relative in seen or not path.is_file() or path.stat().st_size > SMALL_LIMIT:
                continue
            seen.add(relative)
            # Sanitize structured configuration instead of forwarding credentials.
            if path.suffix in {".yaml", ".yml"}:
                value = yaml.load(path.read_text(), Loader=yaml.CSafeLoader)
                sanitized = self.generated / (name + "-" + hashlib.sha256(str(relative).encode()).hexdigest()[:10] + ".json")
                write(sanitized, clean(value))
                art.add_file(str(sanitized), name=str(relative) + ".json")
            else:
                art.add_file(str(path), name=str(relative).lstrip("/"))
        return art

    def artifact_name(self, a):
        # Full local content IDs prevent unrelated outputs from sharing a version series.
        return a["kind"] + "-" + a["id"]

    def resolve(self, identity):
        if identity not in self.cache:
            row = self.ledger["artifacts"][identity]
            self.cache[identity] = self.api.artifact(row["qualified_name"])
        return self.cache[identity]

    def publish(self, run, a):
        if a["id"] in self.ledger["artifacts"]:
            return
        if run.project != self.projects[a["id"]]:
            raise ValueError("Artifact destination does not match producer project")
        if a["kind"] != "checkpoints" and run.config.get("local_artifact_id") != a["id"]:
            raise ValueError("Artifact identity does not match producer configuration")
        path = self.path(a["manifest"])
        manifest = read(path)
        art = self.wandb.Artifact(self.artifact_name(a),
            type={"checkpoints": "model", "collections": "embeddings", "analyses": "analysis"}[a["kind"]],
            description=a.get("label") or a["kind"],
            metadata=clean(dict(a, reference_policy="cluster paths; payload checksums not reverified during import")))
        art.add_file(str(path), name="manifest.json")
        # A single directory reference avoids reading/hashing thousands of payloads.
        # Use the tracking scheme: this is provenance, not a portable data backup.
        art.add_reference("cluster://parcc" + str(path.parent), name="cluster_directory", checksum=False)
        uploaded = []
        for relative in manifest.get("files", {}):
            if len(Path(relative).parts) != 1:
                continue
            item = path.parent / relative
            if item.is_file() and should_upload(relative, item.stat().st_size):
                art.add_file(str(item), name=relative)
                uploaded.append(relative)
        if a.get("reference_path"):
            art.add_reference("cluster://parcc" + str(self.path(a["reference_path"])),
                              name="checkpoint_payload", checksum=False)
        logged = run.log_artifact(art, aliases=["imported", "latest"])
        logged.wait(timeout=180)
        qualified = f"{self.entity}/{self.projects[a['id']]}/{logged.name}"
        with self.lock:
            self.ledger["artifacts"][a["id"]] = {"qualified_name": qualified,
                "url": logged.url, "project": self.projects[a["id"]],
                "uploaded_files": uploaded, "producer_run_id": run.id}
            self.cache[a["id"]] = logged
            self.save()

    def import_run(self, record):
        identity = record["id"]
        if identity in self.ledger["runs"]:
            return
        rid, project = record["proposed_wandb_run_id"], record["target_project"]
        native = bool(record["offline_recordings"])
        if native and record["recorded_state"] in ACTIVE:
            self.ledger["deferred"][identity] = {"reason": "active offline writer; sync after it finishes", "run_id": rid}
            self.save()
            return
        print("IMPORT RUN", project, rid, record["label"], flush=True)
        config = yaml.load(self.path(record["config_path"]).read_text(), Loader=yaml.CSafeLoader)
        config = dict(config, migration_identity=identity, migration_source=record["source"],
            original_wandb=record["original_wandb"], snapshot_recorded_state=record["recorded_state"],
            ccf_enabled=record.get("ccf_enabled", False),
            pretraining_checkpoint_epochs=record.get("checkpoint_epochs", []),
            embedding_epochs=record.get("embedding_epochs", []),
            migration_inventory_created_at=self.data["created_at"])
        notes = (f"Historical import from `{record['source']}`. "
            f"Recorded source state: {record['recorded_state']}. "
            "For reconstructed records, the W&B lifecycle describes the import, not the training process. "
            "Original configurations, histories, and checkpoint listings are retained. "
            "Missing values are unknown. Cluster references require the original filesystem.\n\n"
            + ("Annotations: " + ", ".join(record["provenance_tags"]) if record["provenance_tags"] else ""))
        summary = {"migration/source": record["source"], "migration/recorded_state": record["recorded_state"],
            "migration/snapshot_at": self.data["created_at"], "completed_epochs": record["completed_epochs"],
            "optimizer_steps": record["optimizer_steps"], "checkpoint_epochs": record["checkpoint_epochs"],
            "embedding_epochs": record.get("embedding_epochs", []), "ccf_enabled": record.get("ccf_enabled", False)}
        summary.update({"selected/" + k: v for k, v in record.get("best_result", {}).items()})
        if native:
            remote = self.remote.get((project, rid))
            if remote:
                if remote.config.get("migration_identity") not in (None, identity):
                    raise ValueError("Conflicting native run identity")
                if remote.config.get("task") != config.get("task") or remote.config.get("output_dir") != config.get("output_dir"):
                    raise ValueError("Existing native run configuration does not match saved recording")
            # A previous attempt may have created a remote run before finishing
            # its upload. Re-sync its original ID instead of treating existence
            # alone as proof that the recording is complete.
            for recording in record["offline_recordings"]:
                subprocess.run([str(Path(sys.executable).with_name("wandb")), "sync", "--entity", self.entity,
                    "--project", project, "--job-type", record["kind"], "--include-synced", "-n", "1",
                    str(self.path(recording["directory"]))], check=True)
            self.api.flush()
            remote = self.api.run(f"{self.entity}/{project}/{rid}")
            remote.config.update(clean({k: v for k, v in config.items() if k.startswith("migration_") or k in {
                "ccf_enabled", "snapshot_recorded_state", "pretraining_checkpoint_epochs", "embedding_epochs", "original_wandb"}}))
            remote.notes = notes
            remote.tags = sorted(set(remote.tags or []) | {"historical-import", "offline-synced", *record["provenance_tags"]})
            remote.job_type = record["kind"]
            remote.update()
            remote.summary.update(clean(summary))
            url = remote.url
        else:
            frozen = freeze_histories(self.root, record, self.generated / (rid + "-history"))
            run = self.start(project, rid, identity, record["label"], record["kind"], config,
                             record["provenance_tags"], notes)
            try:
                run.define_metric("optimizer_step")
                run.define_metric("training_epoch")
                run.define_metric("train/*", step_metric="optimizer_step")
                for prefix in ("epoch/*", "val/*", "test/*"):
                    run.define_metric(prefix, step_metric="training_epoch")
                # Exact replay order makes a partially uploaded history restartable.
                count = 0
                skip = run.step
                for index, row in enumerate(histories(self.root, frozen)):
                    count += 1
                    if index >= skip:
                        run.log(row, step=index)
                summary["migration/history_records"] = count
                run.summary.update(clean(summary))
                checkpoint_rows = [c for c in self.data["checkpoint_files"] if c["run_id"] == identity]
                evidence = list(record["evidence"])
                for field in ("epoch_history", "step_history", "split"):
                    if record.get(field, {}).get("path"):
                        evidence.append(record[field]["path"])
                art = self.metadata_artifact("metadata-" + rid, evidence,
                    {"run": record, "retained_checkpoints": checkpoint_rows})
                for n, cp in enumerate(checkpoint_rows):
                    art.add_reference("cluster://parcc" + str(self.path(cp["path"])),
                                      name=f"retained_checkpoints/{n:03d}", checksum=False)
                run.log_artifact(art).wait(timeout=180)
                for a in self.artifacts:
                    if a.get("training_run") == record["source"] and self.projects[a["id"]] == project:
                        self.publish(run, a)
                url = run.url
                run.finish()
            except BaseException:
                run.finish(exit_code=1)
                raise
        self.ledger["runs"][identity] = {"id": rid, "project": project, "url": url,
            "source": record["source"], "native_offline": native, "recorded_state": record["recorded_state"]}
        self.ledger["deferred"].pop(identity, None)
        self.save()

    def import_artifacts(self):
        # Recover an interruption after artifact commit but before run.finish().
        for identity, row in self.ledger["artifacts"].items():
            remote = self.remote.get((row["project"], row["producer_run_id"]))
            if remote and remote.state != "finished" and remote.config.get("migration_identity") == "artifact:" + identity:
                resumed = self.start(row["project"], remote.id, "artifact:" + identity,
                    remote.name, remote.job_type, remote.config)
                resumed.finish()
        pending = {a["id"]: a for a in self.artifacts if a["id"] not in self.ledger["artifacts"]}
        while pending:
            ready = [a for a in pending.values() if all(p["id"] in self.ledger["artifacts"] for p in a["parents"])]
            if not ready:
                raise ValueError("Unresolved or cyclic artifact parents: " + ",".join(pending))
            prepared = []
            # W&B initialization changes SDK session state: serialize it and
            # provide a fresh Settings object for every run.
            for a in ready[:3]:
                identity, project = a["id"], self.projects[a["id"]]
                print("IMPORT ARTIFACT", a["kind"], identity[:12], a["label"], flush=True)
                manifest = read(self.path(a["manifest"]))
                kind = {"checkpoints": "checkpoint_registration", "collections": "embedding_extraction", "analyses": "analysis"}[a["kind"]]
                rid = self.ledger.get("producer_run_overrides", {}).get(identity, "artifact-" + identity[:24])
                run = self.start(project, rid, "artifact:" + identity,
                    a.get("label") or identity[:12], kind,
                    {"local_artifact_id": identity, "original_created_at": a.get("created_at"),
                     "recipe": manifest.get("recipe", {}), "operation": a.get("operation"),
                     "experiment_family": a.get("operation") or kind},
                    notes="Historical operation reconstructed from its published local manifest. Import timestamps are not original execution times.")
                prepared.append((a, run))
            def import_one(item):
                a, run = item
                identity = a["id"]
                try:
                    for parent in a["parents"]:
                        run.use_artifact(self.resolve(parent["id"]))
                    run.summary.update(clean({k: a[k] for k in ("sessions", "units", "dimension", "checkpoint_epoch", "coverage") if k in a}))
                    self.publish(run, a)
                    run.finish()
                except BaseException:
                    run.finish(exit_code=1)
                    raise
                return identity
            # These operations have all parents committed. Only metadata/network
            # I/O is concurrent; no training, scientific computation or tensors.
            with ThreadPoolExecutor(max_workers=3) as pool:
                for identity in pool.map(import_one, prepared):
                    del pending[identity]

    def link_decoders(self):
        for record in self.runs:
            row = self.ledger["runs"].get(record["id"])
            if not row or row.get("inputs_linked"):
                continue
            inputs = [record[k] for k in ("embedding_collection_id", "coordinate_artifact_id") if record.get(k)]
            if inputs:
                remote = self.api.run(f"{self.entity}/{row['project']}/{row['id']}")
                for identity in inputs:
                    remote.use_artifact(self.resolve(identity))
            row["inputs_linked"] = True
            self.save()

    def external_references(self):
        records = [r for r in self.runs if r.get("external_embedding_cache") and not r.get("embedding_collection_id")]
        self.ledger.setdefault("external_references", {})
        for record in records:
            path = record["external_embedding_cache"]
            key = hashlib.sha256(path.encode()).hexdigest()[:24]
            saved = self.ledger["external_references"].get(key)
            if not saved:
                project = self.data["target"]["project"]
                run = self.start(project, "external-" + key, "external:" + key, "Original ZEN reference embedding cache",
                    "reference_registration", {"cluster_path": path, "pretraining_split_verified": False},
                    notes="External baseline supplied by another checkout. The precise pretraining cohort remains unresolved; do not assume the decoding evaluation sessions were excluded.")
                try:
                    art = self.wandb.Artifact("external-embeddings-" + key, type="embeddings",
                        metadata={"cluster_path": path, "pretraining_split_verified": False,
                                  "payload_checksums_reverified": False})
                    art.add_reference("cluster://parcc" + path, name="embedding_cache", checksum=False)
                    audit = self.root / "artifacts/figures/zen-reward-four-variants-20261130/exposure_audit.json"
                    if audit.is_file() and audit.stat().st_size <= SMALL_LIMIT:
                        art.add_file(str(audit), name="exposure_audit.json")
                    logged = run.log_artifact(art)
                    logged.wait(timeout=180)
                    saved = {"qualified_name": f"{self.entity}/{project}/{logged.name}", "url": logged.url,
                             "consumer_ids": []}
                    run.finish()
                    self.ledger["external_references"][key] = saved
                    self.save()
                except BaseException:
                    run.finish(exit_code=1)
                    raise
            row = self.ledger["runs"].get(record["id"])
            if row and record["id"] not in saved["consumer_ids"]:
                remote = self.api.run(f"{self.entity}/{row['project']}/{row['id']}")
                remote.use_artifact(self.api.artifact(saved["qualified_name"]))
                saved["consumer_ids"].append(record["id"])
                self.save()

    def overview(self, project):
        snapshot = hashlib.sha256(json.dumps({"inventory": self.data["created_at"],
            "runs": sorted(self.ledger["runs"]), "artifacts": sorted(self.ledger["artifacts"]),
            "deferred": self.ledger["deferred"]}, sort_keys=True).encode()).hexdigest()
        self.ledger.setdefault("overview_snapshots", {})
        if self.ledger["overview_snapshots"].get(project) == snapshot:
            return
        run = self.start(project, "migration-inventory-v1", "migration-inventory-v1", "Migration inventory and research notes",
            "migration", {"source_root": str(self.root), "snapshot_at": self.data["created_at"]},
            notes="Entry point for imported runs, retained checkpoint/embedding references, analyses, source notes and provenance limitations. Scientific run status is recorded separately from import status.")
        try:
            paths = [str(p.relative_to(self.root)) for p in BASE.glob("*.csv")]
            paths += [str((BASE / n).relative_to(self.root)) for n in ("inventory.json", "inventory.html", "upload_ledger.json")]
            if project == self.data["target"]["project"]:
                paths += [n["path"] for n in self.data["notes"]]
                paths += [p for w in self.data["workflows"] for p in w["evidence"]]
            for supplement in self.data["supplemental_results"]:
                support = any(word in supplement["path"].lower() for word in SUPPORT)
                if support == (project == self.data["target"].get("sandbox_project")):
                    paths += supplement.get("metadata", []) + supplement.get("figures", [])
            art = self.metadata_artifact("migration-evidence-v1", paths,
                {"snapshot_at": self.data["created_at"], "counts": self.data["counts"],
                 "issues": self.data["issues"], "large_file_policy": "cluster references; no tensor payload uploads"}, "migration-evidence")
            run.log_artifact(art).wait(timeout=180)
            columns = ["name", "kind", "state_at_snapshot", "epochs", "optimizer_steps", "ccf", "source", "url"]
            table = [[r["label"], r["kind"], r["recorded_state"], r["completed_epochs"], r["optimizer_steps"],
                r.get("ccf_enabled"), r["source"], self.ledger["runs"].get(r["id"], {}).get("url")]
                for r in self.data["runs"] if r["target_project"] == project]
            run.log({"inventory/runs": self.wandb.Table(columns=columns, data=table)})
            run.summary.update({"imported_runs": sum(r["project"] == project for r in self.ledger["runs"].values()),
                "registered_artifacts": sum(r["project"] == project for r in self.ledger["artifacts"].values())})
            url = run.url
            run.finish()
            self.ledger["overviews"][project] = url
            self.ledger["overview_snapshots"][project] = snapshot
            self.save()
        except BaseException:
            run.finish(exit_code=1)
            raise

    def execute(self, pilot=False):
        for record in self.runs:
            self.import_run(record)
        self.import_artifacts()
        self.link_decoders()
        self.external_references()
        if not pilot:
            for project in {r["target_project"] for r in self.runs}:
                self.overview(project)
        print(json.dumps({"runs": len(self.ledger["runs"]), "artifacts": len(self.ledger["artifacts"]),
                          "deferred": self.ledger["deferred"], "overviews": self.ledger["overviews"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    data = read(BASE / "inventory.json")
    runs, artifacts = select_inventory(data, args.pilot)
    plan = {"entity": data["target"]["entity"], "projects": dict(Counter(r["target_project"] for r in runs)),
        "runs": len(runs), "registered_artifacts": len(artifacts),
        "active_offline_deferred": [r["id"] for r in runs if r["offline_recordings"] and r["recorded_state"] in ACTIVE],
        "max_uploaded_file_bytes": SMALL_LIMIT, "large_payloads": "cluster references only"}
    write(BASE / ("pilot_upload_plan.json" if args.pilot else "upload_plan.json"), plan)
    print(json.dumps(plan), flush=True)
    if args.upload:
        os.environ["WANDB_BASE_URL"] = "https://api.wandb.ai"
        for key, name in (("WANDB_CACHE_DIR", "cache"), ("WANDB_CONFIG_DIR", "config"), ("WANDB_DATA_DIR", "data")):
            os.environ.setdefault(key, "/tmp/nuclr-wandb-" + name)
        Importer(data, args.pilot).execute(args.pilot)


if __name__ == "__main__":
    main()
