"""Prepare a local W&B migration inventory; never initialize W&B or upload files.

Usage: python scripts/prepare_wandb_migration.py
Reads small metadata, directory entries, and bounded log samples. Does not load
model/embedding payloads, import torch/wandb, query Slurm, or open allocations.
PyYAML is the only non-standard-library dependency.
"""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import re

import yaml


SCHEMA_VERSION = 1
HASH_ID = re.compile(r"^[0-9a-f]{64}$")
PRUNE = {"runtime", "source", "wandb", "checkpoints", "metadata", "__pycache__", ".git"}
SUPPORT_WORDS = ("validation", "preflight", "smoke", "calibration", "multigpu", "pilot")


def stable_id(kind, identity):
    return kind + ":" + hashlib.sha256(identity.encode()).hexdigest()[:24]


def json_text(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


class Inventory:
    def __init__(self, root, target):
        self.root = Path(root).resolve()
        self.target = target
        self.issues = []
        self.runs = []
        self.artifacts = []
        self.checkpoints = []
        self.workflows = []
        self.notes = []
        self.supplements = []
        self.edges = []
        self.sources = {}
        self.unclassified_checkpoint_owners = []
        self._json_cache = {}

    def path(self, value):
        path = Path(value)
        return path if path.is_absolute() else self.root / path

    def relative(self, value):
        path = Path(value)
        try:
            return str(path.relative_to(self.root))
        except ValueError:
            return str(path)

    def issue(self, code, path, detail):
        row = dict(code=code, path=self.relative(path), detail=detail)
        if row not in self.issues:
            self.issues.append(row)

    def evidence(self, path):
        path = Path(path)
        key = self.relative(path)
        if key in self.sources:
            return key
        try:
            stat = path.stat()
        except OSError:
            return None
        self.sources[key] = dict(path=key, bytes=stat.st_size,
                                 mtime_utc=datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat())
        return key

    def read(self, path, default=None):
        path = Path(path)
        key = str(path)
        if key in self._json_cache:
            return self._json_cache[key]
        if not path.is_file():
            return {} if default is None else default
        self.evidence(path)
        try:
            raw = path.read_bytes()
            value = json.loads(raw)
            self.sources[self.relative(path)]["sha256"] = hashlib.sha256(raw).hexdigest()
        except (OSError, ValueError) as exc:
            self.issue("unreadable_metadata", path, str(exc))
            return {} if default is None else default
        self._json_cache[key] = value
        return value

    def config(self, path):
        self.evidence(path)
        try:
            raw = Path(path).read_bytes()
            value = yaml.load(raw, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
            self.sources[self.relative(path)]["sha256"] = hashlib.sha256(raw).hexdigest()
            return value if isinstance(value, dict) else {}
        except (OSError, yaml.YAMLError) as exc:
            self.issue("unreadable_config", path, str(exc))
            return {}

    def epoch_history(self, path):
        if not path.exists():
            return []
        self.evidence(path)
        rows = []
        # Epoch summaries are small. Step histories are sampled separately.
        with path.open() as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                    if isinstance(value, dict):
                        rows.append(value)
                except ValueError:
                    self.issue("invalid_history_line", path, f"Line {number}; may be an in-progress write")
        return rows

    def step_sample(self, path):
        if not path.is_file():
            return dict(available=False)
        self.evidence(path)
        with path.open("rb") as stream:
            first = stream.readline(128 * 1024)
            stream.seek(0, 2)
            length = stream.tell()
            stream.seek(max(0, length - 128 * 1024))
            tail = stream.read().splitlines()
        def decode(line):
            try:
                return json.loads(line)
            except ValueError:
                return {}
        initial = decode(first)
        final = next((row for line in reversed(tail) if (row := decode(line))), {})
        return dict(available=True, path=self.relative(path), bytes=length,
                    sampled_fields=sorted(initial), first_step=initial.get("train_step"),
                    last_sampled_step=final.get("train_step"), validation="bounded sample; all rows not validated")

    def offline(self, owner, run_id=None):
        found = {}
        for pattern in ("wandb/*/*.wandb", "wandb/*/*/*.wandb"):
            for path in owner.glob(pattern):
                # latest-run is a convenience symlink, not another recording.
                if any(part == "latest-run" for part in path.parts):
                    continue
                rid = path.stem.removeprefix("run-")
                if run_id and rid != run_id:
                    continue
                resolved = str(path.resolve())
                found[resolved] = dict(run_id=rid, path=self.evidence(path),
                    bytes=path.stat().st_size, directory=self.relative(path.parent),
                    stream_validation="present; stream not decoded", remote_status="not_checked")
        return sorted(found.values(), key=lambda row: row["path"])

    def scan_run_directories(self):
        base = self.root / "runs"
        if not base.exists():
            return
        for current, dirs, files in os.walk(base, followlinks=False):
            current = Path(current)
            if "checkpoints" in dirs and any((current / "checkpoints").glob("*/*.pt")):
                self.unclassified_checkpoint_owners.append(current)
            dirs[:] = sorted(d for d in dirs if d not in PRUNE and not (current / d).is_symlink())
            if "resolved_config.yaml" in files:
                self.pretraining(current)
            if current.parent.name == "results" and "config.yaml" in files:
                self.decoder(current)
                dirs[:] = []
            markers = set(files) & {"status.json", "queue-status.json", "summary.json", "plan.json",
                                    "workflow-plan.json", "controller-status.json"}
            if markers:
                self.workflow(current, markers)

    def split_info(self, owner, config):
        path = owner / "split_manifest.json"
        if not path.exists():
            value = config.get("dataset", {}).get("split_manifest")
            if value and "${" not in str(value):
                path = self.path(value)
        split = self.read(path)
        counts = {}
        for partition, entries in split.get("partitions", {}).items():
            if not isinstance(entries, list):
                continue
            counts[partition] = {entry["dataset_id"]: len(entry.get("sessions", []))
                                 for entry in entries if isinstance(entry, dict) and "dataset_id" in entry}
        return dict(path=self.evidence(path), purpose=split.get("purpose"), session_counts=counts)

    def base_run(self, owner, cfg_path, config, kind, identity=None):
        source = self.relative(owner)
        wandb = config.get("wandb", {}) or {}
        support = any(word in source.lower() for word in SUPPORT_WORDS) or ".queue/" in source
        return dict(id=stable_id(kind, identity or source), kind=kind, source=source,
                    label=wandb.get("name") or owner.name,
                    scope="support_validation" if support else "research",
                    config_path=self.relative(cfg_path), seed=config.get("seed"),
                    configured_epochs=config.get("num_epochs"), batch_size=config.get("batch_size"),
                    original_wandb={k: wandb.get(k) for k in ("entity", "project", "mode", "name", "id")},
                    target_entity=self.target["entity"],
                    target_project=(self.target["pretraining_project"]
                        if self.target.get("pretraining_project") and kind in {"nuclr_pretrain", "zen_decode"}
                        else self.target.get("sandbox_project", self.target["project"]) if support
                        else self.target["project"]),
                    remote_status="not_checked", provenance_tags=[], missing=[], evidence=[])

    def pretraining(self, owner):
        cfg_path = owner / "resolved_config.yaml"
        config = self.config(cfg_path)
        status = self.read(owner / "status.json")
        epochs = self.epoch_history(owner / "epochs.jsonl")
        record = self.base_run(owner, cfg_path, config, "nuclr_pretrain")
        completed = status.get("completed_epochs")
        if completed is None:
            completed = max((r.get("epoch", 0) for r in epochs), default=None)
        latest = max(epochs, key=lambda r: r.get("epoch", -1), default={})
        last_steps = (status.get("last_epoch") or {}).get("train_step", latest.get("train_step"))
        record.update(recorded_state=status.get("state", status.get("phase", status.get("status", "unknown"))),
                      status_observed_at=self.sources.get(self.relative(owner / "status.json"), {}).get("mtime_utc"),
                      completed_epochs=completed, optimizer_steps=last_steps,
                      model={k: config.get("model", {}).get(k) for k in ("_target_", "dim", "t_layers", "st_layers")},
                      training_settings={k: config.get(k) for k in ("micro_batch_size", "lr", "wd", "precision")},
                      probe_qc=config.get("dataset", {}).get("probe_qc", "not_declared"),
                      split=self.split_info(owner, config),
                      epoch_history=dict(path=self.evidence(owner / "epochs.jsonl"), records=len(epochs),
                          epochs=sorted({r["epoch"] for r in epochs if "epoch" in r}),
                          fields=sorted({k for r in epochs for k in r})),
                      step_history=self.step_sample(owner / "steps.jsonl"))
        epoch_by_path = {}
        for row in epochs:
            if row.get("checkpoint"):
                epoch_by_path[row["checkpoint"]] = row
        cp_rows = []
        for path in sorted((owner / "checkpoints").glob("*/*.pt")):
            stat = path.stat()
            match = re.fullmatch(r"epoch_(\d+)\.pt", path.name)
            row = epoch_by_path.get(str(path), {})
            epoch = int(match[1]) if match else row.get("epoch")
            source = "filename" if match else "epoch_history" if row else "unknown"
            if path.name == "last.pt" and str(path) == status.get("last_completed_checkpoint") and epoch is None:
                epoch, source = completed, "status"
            cp_rows.append(dict(run_id=record["id"], path=self.relative(path), attempt_id=path.parent.name,
                epoch=epoch, epoch_source=source, bytes=stat.st_size, device=stat.st_dev, inode=stat.st_ino,
                mutable=path.name in ("last.pt", "best.pt"), registered_artifact_ids=[]))
        self.checkpoints.extend(cp_rows)
        record["checkpoint_epochs"] = sorted({r["epoch"] for r in cp_rows if r["epoch"] is not None})
        record["local_execution_ids"] = sorted({p.name for p in (owner / "checkpoints").glob("*") if p.is_dir()})
        record["offline_recordings"] = self.offline(owner)
        record["migration_route"] = "sync_offline" if record["offline_recordings"] else (
            "reconstruct_history" if epochs or record["step_history"]["available"] else "metadata_only")
        if not epochs:
            record["missing"].append("epoch_history")
        if not record["split"]["path"]:
            record["missing"].append("saved_split_manifest")
        if not cp_rows:
            record["missing"].append("retained_checkpoint")
        record["evidence"] = [self.evidence(p) for p in (cfg_path, owner / "status.json", owner / "registry.json") if p.exists()]
        record["evidence"] += [self.evidence(p) for p in (owner / "checkpoints").glob("*/commit_id.txt")]
        record["datasets"] = sorted({dataset for partition in record["split"]["session_counts"].values() for dataset in partition})
        self.runs.append(record)

    def enclosing_status(self, owner, run_id):
        for directory in (owner, *owner.parents):
            if not directory.is_relative_to(self.root / "runs"):
                break
            for filename in ("summary.json", "queue-status.json"):
                path = directory / filename
                data = self.read(path)
                for child in (data.get("runs") or {}).values():
                    if isinstance(child, dict) and child.get("run_id") == run_id:
                        return data, child, path
        return {}, {}, None

    def decoder(self, directory):
        owner, rid = directory.parent.parent, directory.name
        cfg_path = directory / "config.yaml"
        config = self.config(cfg_path)
        if "decoder" not in config:
            self.issue("unclassified_result_config", cfg_path, "Not recognized as a ZEN decoder")
            return
        record = self.base_run(owner, cfg_path, config, "zen_decode", self.relative(directory))
        summary, child, summary_path = self.enclosing_status(owner, rid)
        protocol = self.read(directory / "protocol.json")
        embeddings = self.read(directory / "embeddings.json")
        timings = sorted(directory.glob("timing_epoch_*.json"))
        epoch_nums = [int(p.stem.rsplit("_", 1)[1]) for p in timings]
        encoder = config.get("unit_encoder", {})
        ccf = config.get("ccf", {}) or {}
        offline = self.offline(owner, rid)
        best = self.read(directory / "best.json")
        record.update(local_execution_ids=[rid], task=config.get("task"),
            recorded_state=child.get("state", summary.get("state", "unknown")),
            completed_epochs=child.get("completed_epochs", max(epoch_nums, default=None)),
            optimizer_steps=None, checkpoint_epochs=sorted(int(p.stem.split("_")[1]) for p in (owner / "checkpoints" / rid).glob("epoch_*.pt")),
            results_directory=self.relative(directory),
            embedding_collection_id=embeddings.get("collection_id", encoder.get("collection_id")),
            datasets=[encoder.get("dataset_id") or config.get("dataset", {}).get("_target_", "unknown")],
            external_embedding_cache=embeddings.get("path", encoder.get("embs_path")),
            coordinate_artifact_id=ccf.get("artifact_id"), ccf_enabled=bool(ccf.get("artifact_id")),
            protocol=dict(path=self.evidence(directory / "protocol.json"), split_sha256=protocol.get("split_sha256"),
                          recording_counts={k: len(v) for k, v in protocol.get("recording_ids", {}).items()}),
            best_result={k: v for k, v in best.items() if isinstance(v, (str, int, float, bool)) or v is None},
            epoch_history={"timing_records": len(timings),
                           "validation_records": len(list(directory.glob("val_epoch_*.json"))),
                           "test_records": len(list(directory.glob("test_epoch_*.json")))},
            offline_recordings=offline, migration_route="sync_offline" if offline else "reconstruct_results",
            job_id=summary.get("job_id"), status_observed_at=summary.get("updated_at"),
            evidence=[self.evidence(p) for p in (cfg_path, directory / "protocol.json", directory / "embeddings.json",
                      directory / "ccf.json", directory / "best.json", directory / "checkpoints.json") if p.exists()])
        if summary_path:
            record["evidence"].append(self.evidence(summary_path))
        if not best:
            record["missing"].append("selected_checkpoint_results")
        if not protocol:
            record["missing"].append("evaluation_protocol")
        for path in (owner / "checkpoints" / rid).glob("*.pt"):
            stat = path.stat()
            match = re.fullmatch(r"epoch_(\d+)\.pt", path.name)
            epoch = int(match[1]) if match else None
            if path.name == "best.pt":
                epoch = best.get("best_epoch_1based")
            elif path.name == "last.pt":
                epoch = record["completed_epochs"]
            self.checkpoints.append(dict(run_id=record["id"], path=self.relative(path), attempt_id=rid,
                epoch=epoch, epoch_source="filename" if match else "result_metadata", bytes=stat.st_size,
                device=stat.st_dev, inode=stat.st_ino, mutable=not bool(match), registered_artifact_ids=[]))
        self.runs.append(record)

    def workflow(self, directory, markers):
        paths = [directory / name for name in sorted(markers)]
        states = {}
        planned_outputs, recorded_outputs = set(), set()
        def references(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    if key in ("collection_id", "analysis_id") and isinstance(child, str) and HASH_ID.fullmatch(child):
                        yield child
                    elif isinstance(child, (list, dict)):
                        yield from references(child)
            elif isinstance(value, list):
                for child in value:
                    yield from references(child)
        for path in paths:
            data = self.read(path)
            if isinstance(data, dict):
                states[path.name] = {k: data[k] for k in ("state", "phase", "status", "job_id", "step_id", "updated_at", "completed_epochs") if k in data}
                if path.name == "plan.json":
                    planned_outputs.update(references(data))
                elif path.name == "completed.json" or "analysis" in path.name or path.name in ("result.json", "results.json"):
                    recorded_outputs.update(references(data))
        self.workflows.append(dict(id=stable_id("workflow", self.relative(directory)), source=self.relative(directory),
            recorded_states=states, evidence=[self.evidence(p) for p in paths],
            planned_artifact_ids=sorted(planned_outputs), recorded_output_ids=sorted(recorded_outputs),
            live_state_verified=False, migration_role="execution context; not automatically a separate scientific run"))

    def scan_artifacts(self):
        for kind in ("checkpoints", "collections", "analyses"):
            for path in sorted((self.root / "artifacts" / kind).glob("*/manifest.json")):
                if path.parent.name.startswith("."):
                    continue
                manifest = self.read(path)
                if not manifest or manifest.get("id") != path.parent.name:
                    self.issue("invalid_manifest", path, "Missing or mismatched artifact ID")
                    continue
                recipe = manifest.get("recipe", {})
                files = manifest.get("files", {})
                row = dict(id=manifest["id"], kind=kind, label=manifest.get("label"),
                    manifest=self.relative(path), created_at=manifest.get("created_at"),
                    parents=manifest.get("parents", []), file_count=len(files),
                    operation=recipe.get("operation"), publication="manifest_present",
                    payload_verification="not_performed", migration_route="reference_payload_and_upload_metadata",
                    result_files=[f for f in files if Path(f).suffix in (".csv", ".json")],
                    figure_files=[f for f in files if Path(f).suffix in (".png", ".svg", ".pdf")],
                    source_code_sha256=recipe.get("implementation", {}).get("source_sha256"),
                    missing=[])
                if kind == "checkpoints":
                    ref = self.read(path.parent / "reference.json")
                    training = recipe.get("training", {})
                    row.update(reference_path=ref.get("path"), reference_bytes=ref.get("size"),
                        reference_exists=self.path(ref["path"]).is_file() if ref.get("path") else False,
                        checkpoint_sha256=recipe.get("checkpoint_sha256"),
                        training_run=self.relative(self.path(training["run_directory"])) if training.get("run_directory") else None,
                        epoch=training.get("completed_epochs"), family=training.get("family"))
                    if not row["reference_exists"]:
                        row["missing"].append("checkpoint_payload")
                elif kind == "collections":
                    index = self.read(path.parent / "index.json")
                    sessions = index.get("sessions", [])
                    counts = dict(Counter(s["dataset_id"] for s in sessions))
                    row.update(checkpoint_id=recipe.get("checkpoint_id"), session_counts=counts,
                               sessions=len(sessions), units=sum(s.get("units", 0) for s in sessions),
                               dimension=index.get("dimension"), output=recipe.get("output"),
                               embedding_layout="rate_separated" if recipe.get("embedding_layout") else "standard_or_layerwise")
                    if not index:
                        row["missing"].append("collection_index")
                self.artifacts.append(row)

    def scan_work_and_notes(self):
        for kind in ("extraction_runs", "analysis_runs", "benchmark_runs"):
            base = self.root / "artifacts" / kind
            directories = sorted(base.glob("*"))
            # Fused extraction workflows keep their validation runs in nested
            # smoke directories. They have distinct outputs and purposes.
            directories += sorted(child for parent in directories if parent.is_dir()
                for child in parent.iterdir() if child.is_dir()
                and any(word in child.name.lower() for word in SUPPORT_WORDS))
            for directory in directories:
                if directory.is_dir() and not directory.name.startswith("."):
                    markers = {p.name for p in directory.glob("*.json") if p.name in
                               {"status.json", "progress.json", "completed.json", "result.json", "results.json", "plan.json", "summary.json"}
                               or "analysis" in p.name or p.name.endswith("status.json")}
                    self.workflow(directory, markers)
        note_paths = [self.root / "README.md", self.root / "AGENTS.md"]
        note_paths += sorted((self.root / "docs").rglob("*.md"))
        note_paths += sorted((self.root / "docs").glob("*.json"))
        for path in note_paths:
            if not path.exists():
                continue
            text = path.read_text()
            title = next((line.lstrip("# ") for line in text.splitlines() if line.startswith("# ")), path.name)
            links = [r["id"] for r in self.runs if r["source"] in text or
                     any(rid in text for rid in r["local_execution_ids"] if len(rid) >= 8)]
            self.notes.append(dict(path=self.evidence(path), title=title, linked_run_ids=links,
                migration_role="curate into run notes/reports; retain original source",
                interpretation_date="source date if documented; otherwise retrospective import"))
        # Inventory result bundles and transfer manifests without descending into caches/payloads.
        for base in (self.root / "results", self.root / "artifacts/figures", self.root / "artifacts/transfer_inventory"):
            for entry in sorted(base.glob("*")):
                if entry.name == "cache" or entry.name.startswith("."):
                    continue
                paths = [entry] if entry.is_file() else sorted(p for p in entry.iterdir() if p.is_file())
                metadata = [p for p in paths if p.suffix in (".json", ".csv", ".md")]
                figures = [p for p in paths if p.suffix in (".png", ".svg", ".pdf")]
                self.supplements.append(dict(path=self.relative(entry),
                    metadata=[self.evidence(p) for p in metadata], figures=[self.relative(p) for p in figures],
                    migration_role="supporting evidence; reconcile with registered analyses before import"))

    def connect(self):
        artifacts = {r["id"]: r for r in self.artifacts}
        run_paths = {r["source"]: r for r in self.runs if r["kind"] == "nuclr_pretrain"}
        checkpoints = defaultdict(list)
        for row in self.checkpoints:
            checkpoints[str(self.path(row["path"]).resolve())].append(row)
        maxima = Counter()
        for row in self.artifacts:
            for dataset, count in row.get("session_counts", {}).items():
                maxima[dataset] = max(maxima[dataset], count)
        for row in self.artifacts:
            for parent in row["parents"]:
                present = parent["id"] in artifacts
                self.edges.append(dict(source=parent["id"], target=row["id"], relation="artifact_parent", source_present=present))
                if not present:
                    self.issue("unresolved_artifact_parent", self.path(row["manifest"]), parent["id"])
            if row["kind"] == "checkpoints":
                run = run_paths.get(row.get("training_run"))
                if run:
                    self.edges.append(dict(source=run["id"], target=row["id"], relation="produced_checkpoint", source_present=True))
                for cp in checkpoints.get(str(self.path(row.get("reference_path", "")).resolve()), []):
                    cp["registered_artifact_ids"].append(row["id"])
            if row["kind"] == "collections":
                row["coverage"] = "matches_largest_local_session_counts" if row.get("session_counts") and all(
                    count == maxima[dataset] for dataset, count in row["session_counts"].items()) else "subset_or_unknown"
                row["coverage_basis"] = "session counts only; not a scientific-cohort equivalence or payload-integrity check"
                row["checkpoint_epoch"] = artifacts.get(row.get("checkpoint_id"), {}).get("epoch")
        annotations = self.read(self.root / "docs/old_probe_qc_checkpoints.json").get("runs", [])
        for annotation in annotations:
            run = run_paths.get(annotation.get("run_directory"))
            if run:
                run["provenance_tags"].append(annotation.get("tag", "old-probe-qc"))
                run["evidence"].append("docs/old_probe_qc_checkpoints.json")
        for run in self.runs:
            if run["kind"] == "nuclr_pretrain":
                ids = {a["id"] for a in self.artifacts if a.get("training_run") == run["source"]}
                cols = [a for a in self.artifacts if a.get("checkpoint_id") in ids]
                run["embedding_epochs"] = sorted({a["checkpoint_epoch"] for a in cols if a.get("checkpoint_epoch") is not None})
                run["embedding_collections"] = [a["id"] for a in cols]
            for key, relation in (("embedding_collection_id", "consumed_embeddings"), ("coordinate_artifact_id", "consumed_coordinates")):
                if run.get(key):
                    present = run[key] in artifacts
                    self.edges.append(dict(source=run[key], target=run["id"], relation=relation, source_present=present))
                    if not present:
                        self.issue("unresolved_run_input", self.path(run["source"]), f"{key}: {run[key]}")
            if run.get("external_embedding_cache"):
                self.issue("external_reference", self.path(run["source"]),
                           "External embedding cache needs its own provenance record: " + run["external_embedding_cache"])
        identities = defaultdict(list)
        for cp in self.checkpoints:
            identities[(cp["device"], cp["inode"])].append(cp)
        for group in identities.values():
            representative = min(row["path"] for row in group)
            for row in group:
                row["physical_file_key"] = stable_id("checkpoint_file", representative)
                row["hardlink_alias_count"] = len(group)
        self.issue("remote_reconciliation_pending", self.root,
                   "Team/project access and existing remote IDs were not queried. Reconcile before uploading.")
        self.issue("conversation_notes_not_scanned", self.root,
                   "Only filesystem notes are inventoried; chat interpretations need explicit curation with dates and sources.")
        known_owners = {r["source"] for r in self.runs}
        for owner in self.unclassified_checkpoint_owners:
            if self.relative(owner) not in known_owners:
                paths = sorted((owner / "checkpoints").glob("*/*.pt"))
                self.supplements.append(dict(path=self.relative(owner), metadata=[], figures=[],
                    checkpoint_paths=[self.relative(p) for p in paths],
                    migration_role="unclassified execution: configuration/history discovery needs review"))
                self.issue("unclassified_checkpoint_owner", owner,
                           f"{len(paths)} checkpoint paths; no recognized run configuration. Listed as supplemental evidence.")
        for workflow in self.workflows:
            for identity in workflow["recorded_output_ids"]:
                if identity in artifacts:
                    self.edges.append(dict(source=workflow["id"], target=identity, relation="recorded_workflow_output", source_present=True))
            planned_missing = [identity for identity in workflow["planned_artifact_ids"] if identity not in artifacts]
            workflow["unpublished_planned_artifact_ids"] = planned_missing
            if planned_missing:
                self.issue("planned_output_not_published", self.path(workflow["source"]),
                           f"{len(planned_missing)} planned artifact(s) have no published local manifest; do not import as completed outputs.")
        offline_ids = defaultdict(list)
        for run in self.runs:
            recordings = run["offline_recordings"]
            history = run.get("epoch_history", {})
            run["history_summary"] = (
                f'{history.get("records", 0)} epoch summaries; step log ' +
                ("present" if run.get("step_history", {}).get("available") else "absent")
                if run["kind"] == "nuclr_pretrain" else
                f'{history.get("validation_records", 0)} validation / {history.get("test_records", 0)} test epoch files')
            run["proposed_wandb_run_id"] = recordings[0]["run_id"] if len(recordings) == 1 else "hist-" + run["id"].split(":", 1)[1][:20]
            run["id_mapping_status"] = "proposal only; remote reconciliation required"
            if run["recorded_state"] in ("running", "training", "starting", "extracting"):
                run["migration_readiness"] = "active_or_stale_status; refresh and reconcile before historical import"
            elif run["recorded_state"] == "unknown":
                run["migration_readiness"] = "review_original_execution_state"
            else:
                run["migration_readiness"] = "local_record_available; remote_reconciliation_pending"
            run["history_integrity"] = "epoch metadata parsed; step history sampled; offline stream not decoded"
            for recording in recordings:
                offline_ids[recording["run_id"]].append(run["id"])
        for identity, owners in offline_ids.items():
            if len(owners) > 1:
                self.issue("duplicate_offline_run_id", self.root, identity + ": " + ", ".join(owners))

    def build(self):
        self.scan_run_directories()
        self.scan_artifacts()
        self.scan_work_and_notes()
        self.connect()
        pilot = self.target.get("pilot", {})
        pilot_runs = [r["id"] for r in self.runs if r["source"] == pilot.get("pretraining_run") or
                      set(r["local_execution_ids"]) & set(pilot.get("decoder_run_ids", []))]
        return dict(schema_version=SCHEMA_VERSION, created_at=datetime.now(timezone.utc).isoformat(),
            source_root=str(self.root), target=self.target,
            method="Local metadata inventory only; no W&B/network/Slurm calls, weight loading, or payload checksums",
            status_semantics="Recorded statuses are snapshots, not verified live process states; active runs may change during scanning",
            counts=dict(runs=len(self.runs), research_runs=sum(r["scope"] == "research" for r in self.runs),
                run_kinds=dict(Counter(r["kind"] for r in self.runs)),
                migration_routes=dict(Counter(r["migration_route"] for r in self.runs)),
                artifacts=dict(Counter(a["kind"] for a in self.artifacts)),
                offline_recordings=sum(len(r["offline_recordings"]) for r in self.runs),
                pretraining_runs_with_epoch_history=sum(bool(r.get("epoch_history", {}).get("records")) for r in self.runs),
                checkpoint_paths=len(self.checkpoints), unique_checkpoint_files=len({r["physical_file_key"] for r in self.checkpoints}),
                workflows=len(self.workflows), notes=len(self.notes), supplements=len(self.supplements), issues=len(self.issues)),
            pilot=dict(run_ids=pilot_runs, artifact_ids=[pilot[k] for k in ("checkpoint_id", "collection_id") if k in pilot]),
            runs=self.runs, artifacts=self.artifacts, checkpoint_files=self.checkpoints,
            workflows=self.workflows, notes=self.notes, supplemental_results=self.supplements,
            lineage=self.edges, issues=self.issues, sources=list(self.sources.values()))


def write_csv(path, rows, columns):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json_text(row.get(key)) if isinstance(row.get(key), (list, dict)) else row.get(key) for key in columns})


def report(data):
    def cell(value):
        if isinstance(value, (list, dict)):
            value = json_text(value)
        return html.escape(str(value) if value is not None else "unknown")
    def table(rows, fields):
        return '<table><thead><tr>' + ''.join('<th>' + cell(label) + '</th>' for _, label in fields) + '</tr></thead><tbody>' + ''.join(
            '<tr>' + ''.join('<td>' + cell(row.get(key)) + '</td>' for key, _ in fields) + '</tr>' for row in rows) + '</tbody></table>'
    def section(title, rows, fields):
        return '<h2>' + cell(title) + '</h2><div class="table">' + table(rows, fields) + '</div>'
    counts = data["counts"]
    pilot_ids = set(data["pilot"]["run_ids"])
    cards = f'{counts["research_runs"]} research runs · {counts["runs"] - counts["research_runs"]} validation/support runs · {sum(counts["artifacts"].values())} registered artifacts · {counts["offline_recordings"]} offline recordings'
    content = '<h1>W&amp;B migration inventory</h1><p>Team: <b>' + cell(data["target"]["entity"]) + '</b> · Projects: <b>' + cell([data["target"]["project"], data["target"].get("sandbox_project")]) + '</b></p>'
    content += '<p>' + cell(data["created_at"]) + ' · Local inventory snapshot. Check upload_ledger.json for upload status.</p><p class="cards">' + cell(cards) + '</p>'
    content += '<p>Missing values remain unknown. Recorded running states are not live-verified. Artifact counts describe published manifests; payload integrity was not checked. Collection coverage compares local session counts only. Existing remote runs must be reconciled before import.</p>'
    content += '<p><a href="inventory.json">Full JSON</a> · <a href="runs.csv">Runs CSV</a> · <a href="artifacts.csv">Artifacts CSV</a> · <a href="checkpoint_files.csv">Checkpoint CSV</a> · <a href="notes.csv">Notes CSV</a> · <a href="issues.csv">Issues CSV</a></p>'
    content += '<p>Regenerate from the project root: <code>python scripts/prepare_wandb_migration.py</code>. Original training dates/durations must remain separate from import dates/durations. Proposed W&amp;B IDs are recorded in the JSON/CSV; no remote records were created.</p>'
    fields = [("label", "Run"), ("kind", "Type"), ("completed_epochs", "Completed epochs"), ("optimizer_steps", "Optimizer steps"),
              ("checkpoint_epochs", "Checkpoint epochs"), ("embedding_epochs", "Embedding epochs"),
              ("history_summary", "Saved history"), ("recorded_state", "Recorded state"), ("migration_route", "Import route"),
              ("migration_readiness", "Readiness"), ("provenance_tags", "Annotations"), ("missing", "Missing information")]
    content += section('Pilot: IBL E10 and reward decoding with/without CCF', [r for r in data['runs'] if r['id'] in pilot_ids], fields)
    content += section('Research runs', [r for r in data['runs'] if r['scope'] == 'research'], fields)
    content += '<details><summary>Validation and support runs</summary>' + table([r for r in data['runs'] if r['scope'] != 'research'], fields) + '</details>'
    content += '<details><summary>Registered artifacts</summary>' + table(data['artifacts'], [('label','Artifact'),('kind','Kind'),('epoch','Epoch'),('session_counts','Sessions by dataset'),('coverage','Coverage'),('figure_files','Figures'),('missing','Missing')]) + '</details>'
    content += section('Notes and written context', data['notes'], [('path','Source'),('title','Title'),('migration_role','Import treatment')])
    content += section('Migration issues', data['issues'], [('code','Issue'),('path','Source'),('detail','Detail')])
    return '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>W&B migration inventory</title><style>body{font:15px system-ui;margin:32px;color:#172334}h1{margin-bottom:8px}h2{margin-top:32px}.cards{padding:16px;background:#eaf2f9;border-radius:8px}.table,details{overflow:auto}table{border-collapse:collapse;font-size:13px;width:100%}td,th{text-align:left;vertical-align:top;padding:10px;border-bottom:1px solid #ddd;max-width:420px;overflow-wrap:anywhere}th{background:#f3f5f7}summary{padding:16px;cursor:pointer}a{color:#185b96}</style>' + content + '</html>'


def write_inventory(data, output):
    output.mkdir(parents=True, exist_ok=True)
    files = {
        "runs": (data["runs"], ["id", "kind", "scope", "label", "source", "config_path", "recorded_state", "completed_epochs", "optimizer_steps", "checkpoint_epochs", "embedding_epochs", "datasets", "seed", "model", "split", "probe_qc", "history_summary", "epoch_history", "step_history", "embedding_collection_id", "coordinate_artifact_id", "best_result", "results_directory", "migration_route", "migration_readiness", "local_execution_ids", "proposed_wandb_run_id", "original_wandb", "offline_recordings", "provenance_tags", "missing", "evidence"]),
        "artifacts": (data["artifacts"], ["id", "kind", "label", "manifest", "epoch", "checkpoint_id", "training_run", "session_counts", "coverage", "reference_path", "reference_exists", "migration_route", "parents", "figure_files", "missing"]),
        "checkpoint_files": (data["checkpoint_files"], ["run_id", "path", "attempt_id", "epoch", "epoch_source", "bytes", "mutable", "registered_artifact_ids", "physical_file_key", "hardlink_alias_count"]),
        "notes": (data["notes"], ["path", "title", "linked_run_ids", "migration_role"]),
        "lineage": (data["lineage"], ["source", "target", "relation", "source_present"]),
        "workflows": (data["workflows"], ["id", "source", "recorded_states", "recorded_output_ids", "planned_artifact_ids", "unpublished_planned_artifact_ids", "evidence", "migration_role"]),
        "supplemental_results": (data["supplemental_results"], ["path", "metadata", "figures", "checkpoint_paths", "migration_role"]),
        "issues": (data["issues"], ["code", "path", "detail"]),
    }
    # Write each generated file atomically so readers never see half a table.
    for name, (rows, columns) in files.items():
        tmp = output / (name + ".csv.tmp")
        write_csv(tmp, rows, columns)
        tmp.replace(output / (name + ".csv"))
    for name, text in (("inventory.json", json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"),
                       ("inventory.html", report(data))):
        tmp = output / (name + ".tmp")
        tmp.write_text(text)
        tmp.replace(output / name)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--target", type=Path, default=Path("configs/wandb_migration.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/.working/wandb-migration/wandb"))
    args = parser.parse_args()
    root = args.root.resolve()
    target_path = args.target if args.target.is_absolute() else root / args.target
    target = json.loads(target_path.read_text())
    inventory = Inventory(root, target)
    inventory.evidence(target_path)
    data = inventory.build()
    output = args.output if args.output.is_absolute() else root / args.output
    write_inventory(data, output)
    print(json_text(dict(output=str(output), counts=data["counts"], target=target["entity"] + "/" + target["project"])))


if __name__ == "__main__":
    main()
