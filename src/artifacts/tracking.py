"""W&B publication for immutable local products, with explicit retry receipts.

Local publication is independent of network availability. A failed or disabled
upload never turns a valid scientific output into a failed computation, and is
never reported as a remote backup. Invoke ``sync_artifacts.py`` to retry.
The default uploads payloads, including tensors; reference-only mode is opt-in.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
import tempfile
import warnings


KINDS = {"checkpoints": "model", "collections": "embeddings", "analyses": "analysis"}
_EXECUTION_RUN = ContextVar("nuclr_execution_run", default=None)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _clean(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): ("[REDACTED]" if re.search(
            r"api.?key|password|secret|access.?token|auth.?token", str(k), re.I)
            else _clean(v)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(_clean(value), stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def destination(kind, manifest=None):
    """Route model checkpoints separately from extraction and analysis outputs."""
    if kind not in KINDS:
        raise ValueError(kind)
    operation = (manifest or {}).get("recipe", {}).get("operation")
    project = "pretraining" if kind == "checkpoints" or operation in {
        "zen_decoder_training", "zen_decoder_evaluation"} else "analysis"
    return os.environ.get("WANDB_ENTITY", "nuclr-scaling"), os.environ.get(
        "NUCLR_WANDB_" + project.upper() + "_PROJECT", project)


def receipt_path(store, kind, artifact_id):
    entity, project = destination(kind, store.read(kind, artifact_id, verify=False))
    # W&B names cannot contain '/'; reject accidental path traversal locally too.
    if any(not re.fullmatch(r"[A-Za-z0-9_.-]+", item) or item in {".", ".."}
           for item in (entity, project)):
        raise ValueError("Invalid W&B entity or project")
    store.path(kind, artifact_id)  # validate the local identity
    return store.root / "catalog" / "wandb" / entity / project / (artifact_id + ".json")


def read_receipt(store, kind, artifact_id):
    path = receipt_path(store, kind, artifact_id)
    return json.loads(path.read_text()) if path.is_file() else None


def _settings(wandb):
    return wandb.Settings(init_timeout=30, x_service_wait=30, x_disable_stats=True,
                          disable_code=True, disable_git=True, quiet=True)


def _workspace(store, identity):
    root = store.root / ".working" / "wandb" / identity
    root.mkdir(parents=True, exist_ok=True)
    # Reference downloads can also use the SDK default artifact directory.
    # Keep downloads, caches, and upload staging inside working storage.
    for variable, suffix in (("WANDB_CACHE_DIR", "cache"), ("WANDB_DATA_DIR", "data"),
                             ("WANDB_ARTIFACT_DIR", "downloads")):
        os.environ.setdefault(variable, str(store.root / ".working" / "wandb" / suffix))
    return root


def _payloads(store, kind, artifact_id, manifest):
    folder = store.path(kind, artifact_id)
    items = {"manifest.json": folder / "manifest.json"}
    items.update({name: folder / name for name in manifest["files"]})
    if kind == "checkpoints":
        checkpoint = store.checkpoint_path(artifact_id)
        if checkpoint not in items.values():
            items["weights.pt"] = checkpoint
    return items


def publish_artifact(store, kind, artifact_id, run=None, *, force=False, as_input=False, _ancestors=()):
    """Publish a completed product and its exact parent edges; return its receipt.

    The hook is safe on cache hits. A committed receipt prevents duplicate remote
    versions, while pending/failed receipts retry on the next call. A successful
    ``log_artifact().wait()`` is required before recording synchronization.
    ``WANDB_MODE=disabled`` is the explicit no-network mode for tests. Offline
    publication is queued locally rather than pretending lineage is synchronized.
    """
    if artifact_id in _ancestors:
        raise ValueError("Cyclic artifact ancestry")
    path = receipt_path(store, kind, artifact_id)
    manifest = store.read(kind, artifact_id, verify=False)
    archived = manifest.get("recipe", {}).get("operation") in {
        "legacy_execution_archive", "legacy_output_archive"}
    policy = os.environ.get("NUCLR_WANDB_PAYLOAD_POLICY", "archive" if archived else "upload")
    if policy not in {"upload", "reference", "archive"}:
        raise ValueError("NUCLR_WANDB_PAYLOAD_POLICY must be upload, reference, or archive")
    entity, project = destination(kind, manifest)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = store.root / ".working" / "wandb" / "locks" / (artifact_id + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return read_receipt(store, kind, artifact_id) or {
                "artifact_id": artifact_id, "state": "pending", "reason": "publication in another process"}
        previous = read_receipt(store, kind, artifact_id) or {}
        if (not force and previous.get("state") == "synced"
                and (previous.get("payload_policy") == policy or
                     (previous.get("historical") and "NUCLR_WANDB_PAYLOAD_POLICY" not in os.environ))):
            return previous
        receipt = {"schema_version": 1, "artifact_id": artifact_id, "kind": kind,
            "entity": entity, "project": project, "payload_policy": policy,
            "state": "pending", "remote_payload_complete": False,
            "local_path": str(store.path(kind, artifact_id)), "host": socket.gethostname(),
            "attempted_at": _now(), "attempts": previous.get("attempts", 0) + 1}
        _write(path, receipt)
        mode = os.environ.get("WANDB_MODE", "online").lower()
        sdk = sys.modules.get("wandb")
        configured_run = run if run is not None else (_EXECUTION_RUN.get() or getattr(sdk, "run", None))
        if configured_run is not None:
            if getattr(configured_run, "disabled", False):
                mode = "disabled"
            elif getattr(configured_run, "offline", False):
                mode = "offline"
        if mode in {"disabled", "offline", "dryrun"}:
            receipt.update(state="disabled" if mode == "disabled" else "pending",
                           reason="WANDB_MODE=" + mode)
            _write(path, receipt)
            return receipt
        owned_run = None
        try:
            import wandb
            manifest = store.read(kind, artifact_id, verify=True)
            parents = []
            for parent in manifest.get("parents", []):
                saved = publish_artifact(store, parent["kind"], parent["id"],
                    run=configured_run, _ancestors=(*_ancestors, artifact_id))
                if saved.get("state") != "synced":
                    raise RuntimeError("Parent is not synchronized: " + parent["id"])
                parents.append(saved["qualified_name"])
            active = configured_run
            if (as_input or _ancestors or
                    manifest.get("recipe", {}).get("training", {}).get("checkpoint_role") == "input_snapshot"):
                # A resume/model-only input is a preserved source, not an output
                # of the resumed training run that will consume it.
                active = None
            if active is not None and (active.project != project or active.entity != entity):
                active = None
            if active is None:
                job_type = {"checkpoints": "checkpoint_publication", "collections": "embedding_extraction",
                            "analyses": "analysis"}[kind]
                owned_run = active = wandb.init(entity=entity, project=project,
                    id="artifact-" + artifact_id, resume="allow", reinit="create_new",
                    job_type=job_type, name=manifest.get("label") or artifact_id[:12],
                    group=manifest.get("recipe", {}).get("operation", job_type),
                    tags=["validation"] if manifest.get("recipe", {}).get("purpose") == "validation" else [],
                    config=_clean({"local_artifact_id": artifact_id, "recipe": manifest["recipe"],
                        "local_created_at": manifest.get("created_at"),
                        "parent_execution": os.environ.get("NUCLR_WANDB_PARENT_RUN"),
                        "execution_record": "publication of completed local product"}),
                    dir=str(_workspace(store, artifact_id)), mode="online", settings=_settings(wandb))
            for parent in parents:
                active.use_artifact(parent)
            metadata = _clean({"local_artifact_id": artifact_id, "kind": kind,
                "local_path": str(store.path(kind, artifact_id)), "host": socket.gethostname(),
                "recipe": manifest["recipe"], "parents": manifest.get("parents", []),
                "payload_policy": policy, "remote_payload_complete": policy == "upload"})
            artifact = wandb.Artifact(kind + "-" + artifact_id, type=KINDS[kind],
                description=manifest.get("label") or kind, metadata=metadata)
            payloads = _payloads(store, kind, artifact_id, manifest)
            uploaded, referenced = [], []
            for name, source in payloads.items():
                small_metadata = (policy == "archive" and source.stat().st_size <= 5 * 1024 * 1024
                    and source.suffix.lower() in {".json", ".jsonl", ".yaml", ".yml", ".csv", ".md", ".txt", ".png", ".pdf", ".svg"}
                    and not any(part in {"runtime", "cache", ".cache", "__pycache__", "wandb"} for part in Path(name).parts))
                if policy == "upload" or name == "manifest.json" or small_metadata:
                    artifact.add_file(str(source), name=name)
                    uploaded.append(name)
                else:
                    artifact.add_reference("file://" + str(source), name=name, checksum=False)
                    referenced.append(name)
            logged = active.log_artifact(artifact, aliases=["latest", "local-" + artifact_id[:16]])
            logged.wait(timeout=int(os.environ.get("NUCLR_WANDB_UPLOAD_TIMEOUT", "1800")))
            # Capture a committed version, never :latest, in downstream input edges.
            receipt.update(state="synced", synchronized_at=_now(),
                qualified_name=f"{entity}/{project}/{logged.name}", url=logged.url,
                producer_run_id=active.id, producer_run_url=active.url,
                uploaded_files=uploaded, referenced_files=referenced,
                remote_payload_complete=policy == "upload")
            active.summary["artifacts/last_local_id"] = artifact_id
            active.summary["artifacts/payload_policy"] = policy
            if owned_run is not None:
                owned_run.finish()
                owned_run = None
            _write(path, receipt)
        except Exception as exc:
            receipt.update(state="failed", error_type=type(exc).__name__, error=str(exc)[:1000])
            _write(path, receipt)
            warnings.warn(f"W&B publication pending for {kind}/{artifact_id[:12]}: "
                          f"{type(exc).__name__}; retry with scripts/sync_artifacts.py", RuntimeWarning)
        finally:
            if owned_run is not None:
                try:
                    owned_run.finish(exit_code=1)
                except Exception:
                    pass
        return receipt


def consume_artifact(store, kind, artifact_id, run):
    """Preserve a training input and record its use before computation starts.

    Unsynchronized inputs get an independent publication producer, so resuming
    training cannot accidentally become the producer of its own input. Failed
    input edges remain retryable even when training produces no checkpoint.
    """
    identity = "/".join(str(getattr(run, key, "unknown")) for key in ("entity", "project", "id"))
    key = hashlib.sha256((identity + "/" + artifact_id).encode()).hexdigest()
    path = store.root / "catalog" / "wandb" / "inputs" / (key + ".json")
    receipt = {"schema_version": 1, "kind": kind, "artifact_id": artifact_id,
        "consumer_run": identity, "attempted_at": _now(), "state": "pending"}
    _write(path, receipt)
    try:
        saved = publish_artifact(store, kind, artifact_id, run=run, as_input=True)
        if saved.get("state") != "synced":
            receipt.update(state=saved.get("state", "pending"), reason="Input publication is not synchronized")
        else:
            # Honor offline/disabled even when an earlier online receipt exists.
            mode = os.environ.get("WANDB_MODE", "online").lower()
            if getattr(run, "disabled", False) or mode == "disabled":
                receipt.update(state="disabled", reason="Input consumer is disabled")
            elif getattr(run, "offline", False) or mode in {"offline", "dryrun"}:
                receipt.update(state="pending", reason="Input consumer is offline")
            else:
                run.use_artifact(saved["qualified_name"])
                receipt.update(state="synced", qualified_name=saved["qualified_name"], synchronized_at=_now())
    except Exception as exc:
        receipt.update(state="failed", error_type=type(exc).__name__, error=str(exc)[:1000])
        warnings.warn("W&B input lineage pending; retry with scripts/sync_artifacts.py", RuntimeWarning)
    _write(path, receipt)
    return receipt


def retry_input_edges(store, *, selected=None):
    """Retry saved consumer edges without resuming or changing training history."""
    results = []
    for path in sorted((store.root / "catalog" / "wandb" / "inputs").glob("*.json")):
        receipt = json.loads(path.read_text())
        if selected is not None and (receipt["kind"], receipt["artifact_id"]) not in selected:
            continue
        # Disabled executions have no remote consumer run and are deliberately
        # nonretryable. Offline executions remain pending until their run syncs.
        if receipt.get("state") in {"synced", "disabled"}:
            continue
        try:
            saved = publish_artifact(store, receipt["kind"], receipt["artifact_id"], as_input=True)
            if saved.get("state") != "synced":
                receipt.update(state=saved.get("state", "pending"), reason="Input publication is not synchronized")
            elif os.environ.get("WANDB_MODE", "online").lower() in {"disabled", "offline", "dryrun"}:
                receipt.update(state="pending", reason="Online mode is required to retry input edges")
            else:
                import wandb
                api = wandb.Api(timeout=30)
                api.run(receipt["consumer_run"]).use_artifact(api.artifact(saved["qualified_name"]))
                receipt.update(state="synced", qualified_name=saved["qualified_name"], synchronized_at=_now())
        except Exception as exc:
            receipt.update(state="failed", error_type=type(exc).__name__, error=str(exc)[:1000])
        _write(path, receipt)
        results.append(receipt)
    return results


@contextmanager
def tracked_execution(store, job_type, config, *, name=None, group=None):
    """Optional outer context for entry points that should also record failures.

    Artifact publication alone records completed products. Wrapping execution
    records the full lifecycle, including an exception before a product exists.
    """
    project = "pretraining" if job_type in {"pretraining", "zen_decoder_training"} else "analysis"
    identity = os.urandom(8).hex()
    state_path = _workspace(store, identity) / "execution.json"
    execution = {"command": sys.argv, "host": socket.gethostname(), "python": sys.version,
        "resources": {key: os.environ[key] for key in ("SLURM_JOB_ID", "SLURM_STEP_ID", "SLURM_CPUS_PER_TASK",
            "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS") if key in os.environ}}
    configuration = dict(config, execution=execution)
    state = {"id": identity, "job_type": job_type, "started_at": _now(),
             "computation_status": "running", "tracking_status": "pending", "config": _clean(configuration)}
    _write(state_path, state)
    active = None
    owned = False
    token = None
    try:
        try:
            import wandb
            active = _EXECUTION_RUN.get() or wandb.run
            mode = os.environ.get("WANDB_MODE", "online")
            if active is not None:
                if active.disabled:
                    mode = "disabled"
                elif active.offline:
                    mode = "offline"
                if (active.entity != os.environ.get("WANDB_ENTITY", "nuclr-scaling")
                        or active.project != os.environ.get("NUCLR_WANDB_" + project.upper() + "_PROJECT", project)):
                    active = None
            if active is None:
                active = wandb.init(entity=os.environ.get("WANDB_ENTITY", "nuclr-scaling"),
                    project=os.environ.get("NUCLR_WANDB_" + project.upper() + "_PROJECT", project),
                    id=identity, job_type=job_type, name=name, group=group,
                    config=_clean(configuration), dir=str(state_path.parent), settings=_settings(wandb),
                    mode=mode, reinit="create_new")
                owned = True
            token = _EXECUTION_RUN.set(active)
            state["tracking_status"] = mode
            state["run_url"] = active.url
        except Exception as exc:
            state.update(tracking_status="failed", tracking_error=type(exc).__name__)
            warnings.warn("W&B initialization failed; execution retained locally", RuntimeWarning)
        _write(state_path, state)
        yield active
        state["computation_status"] = "completed"
    except BaseException as exc:
        state.update(computation_status="failed", computation_error=type(exc).__name__)
        raise
    finally:
        if token is not None:
            _EXECUTION_RUN.reset(token)
        if active is not None and owned:
            try:
                active.finish(exit_code=0 if state["computation_status"] == "completed" else 1)
                state["tracking_status"] = "synced" if not active.offline and not active.disabled else "local"
            except Exception as exc:
                state.update(tracking_status="failed", tracking_error=type(exc).__name__)
        state["finished_at"] = _now()
        _write(state_path, state)
