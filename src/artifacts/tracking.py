"""Local execution records and read access to historical W&B receipts.

A local product, including a cache hit, never implies a network operation.
New W&B runs are managed exclusively by the training logger.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
import tempfile

from .store import KINDS


def _now():
    return datetime.now(timezone.utc).isoformat()


def _clean(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): ("[REDACTED]" if re.search(
            r"api.?key|password|secret|access.?token|auth.?token", str(k), re.I)
            else _clean(v)) for k, v in value.items() if k != "eden_inputs"}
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
    """Resolve the original project for a historical receipt lookup only."""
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


@contextmanager
def tracked_execution(store, job_type, config, *, name=None, group=None):
    """Keep a command, resource snapshot and terminal status on the compute host."""
    identity = os.urandom(8).hex()
    state_path = store.root / ".working" / "executions" / identity / "execution.json"
    # Handoff paths are valid only for this invocation. Preserve the immutable
    # selection, never copy the full path map into execution records.
    command = list(sys.argv)
    if store.inputs:
        for index, arg in enumerate(command):
            option, equals, _ = arg.partition("=")
            if option.startswith("--") and len(option) > 2 and "--eden-inputs".startswith(option):
                if equals:
                    command[index] = option + "=[selected IDs]"
                elif index + 1 < len(command):
                    command[index + 1] = "[selected IDs]"
    execution = {"command": command, "host": socket.gethostname(), "python": sys.version,
        "resources": {key: os.environ[key] for key in ("EDEN_JOB_ID", "SLURM_JOB_ID", "SLURM_STEP_ID",
            "SLURM_CPUS_PER_TASK", "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS") if key in os.environ}}
    if store.inputs:
        execution["selected_ids"] = sorted(store.inputs)
    state = {"id": identity, "job_type": job_type, "name": name, "group": group,
             "started_at": _now(), "computation_status": "running", "tracking_status": "disabled",
             "config": _clean(dict(config, execution=execution))}
    _write(state_path, state)
    try:
        yield
        state["computation_status"] = "completed"
    except BaseException as exc:
        state.update(computation_status="failed", computation_error=type(exc).__name__)
        raise
    finally:
        state["finished_at"] = _now()
        _write(state_path, state)
