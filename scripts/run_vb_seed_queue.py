"""Run fresh VB seeds serially inside one Eden Slurm step, retaining E112."""

import argparse
import json
import os
import pwd
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from src.artifacts.lifecycle import atomic_json
from src.artifacts.store import ArtifactStore

PRESET = "train_nuclr_vb_pretrain_parcc_50k"
KERNEL = "vb_fused_recompute"
CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def verify_step(allocation):
    """Require this user's exact Eden step and no other compute steps."""
    step = os.environ["SLURM_STEP_ID"]
    job = os.environ["EDEN_JOB_ID"]
    if (
        not re.fullmatch("[1-9][0-9]*", allocation)
        or os.environ["SLURM_JOB_ID"] != allocation
        or not step.isdigit()
        or not re.fullmatch("[0-9a-f]{32}", job)
    ):
        raise RuntimeError("Allocation or step identity mismatch")
    user = pwd.getpwuid(os.getuid()).pw_name
    listing = subprocess.check_output(
        ["squeue", "--steps", "--noheader", "--jobs=" + allocation, "-o", "%i|%u|%j"],
        text=True,
        timeout=30,
    )
    active = []
    for line in listing.splitlines():
        identifier, owner, name = (field.strip() for field in line.split("|"))
        if owner != user:
            raise RuntimeError("Step owner mismatch")
        if identifier not in (allocation + ".batch", allocation + ".extern"):
            active.append((identifier, name))
    if active != [(allocation + "." + step, "eden-" + job)]:
        raise RuntimeError(f"Unexpected active Slurm steps: {active}")
    return user


def verify_final(output, seed, allocation, store):
    status = json.loads((output / "status.json").read_text())
    expected = {
        "state": "complete",
        "job_id": allocation,
        "completed_epochs": 112,
        "batch_size": 84,
        "micro_batch_size": 21,
        "accumulation_steps": 4,
        "steps_per_epoch": 448,
        "sessions": {"allen_visual_behavior": 88},
        "temporal_attention": KERNEL,
        "fused_verified": True,
        "first_update_fused_calls": [4] * 6,
    }
    if any(status.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"Seed {seed} did not complete the VB schedule")
    record = status["retained_checkpoint"]
    if (
        status["last_epoch"]["train_step"] != 50176
        or record["epoch"] != 112
        or record["train_step"] != 50176
    ):
        raise RuntimeError(f"Seed {seed} did not retain step 50,176")
    identifier = record["artifact_id"]
    path = store.checkpoint_path(identifier, verify=True)
    training = store.read("checkpoints", identifier, verify=False)["recipe"]["training"]
    if (
        training["config"]["seed"] != seed
        or training["config"]["temporal_attention"] != KERNEL
        or training["run_id"] != status["run_id"]
        or training["completed_epochs"] != 112
        or training["train_step"] != 50176
        or path != Path(record["path"])
    ):
        raise RuntimeError("Final checkpoint provenance mismatch")
    return {
        "seed": seed,
        "run_id": status["run_id"],
        "artifact_id": identifier,
        "checkpoint": str(path),
    }


def run_queue(allocation, seeds, root, output, release):
    if seeds != [43, 44]:
        raise ValueError("Require seed 43 followed by 44")
    verify_step(allocation)
    if release and not shutil.which("scancel"):
        raise RuntimeError("Slurm cancellation unavailable")
    store = ArtifactStore(root)
    work = root / ".working" / "pretraining" / ("vb-50k-" + os.environ["EDEN_JOB_ID"])
    work.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "eden-result.json", {"wandbSync": "offline"})
    state = {
        "allocation": allocation,
        "wandb_mode": "offline",
        "temporal_attention": KERNEL,
        "work": str(work),
        "queued": seeds.copy(),
        "completed": [],
        "release": "queued" if release else "disabled",
    }

    def publish(**updates):
        state.update(updates, updated_at=datetime.now(UTC).isoformat())
        atomic_json(output / "queue-status.json", state)
        print("VB_QUEUE", json.dumps(state), flush=True)

    try:
        for seed in seeds:
            run = work / f"seed-{seed}"
            publish(state="training", running=seed, queued=state["queued"][1:])
            # freeze_data_inputs resolves relative paths against the shared artifact
            # store. Pin the actual inputs to the isolated checkout instead.
            command = [
                sys.executable,
                "-u",
                "-m",
                "scripts.run_allen_pretraining",
                "--config",
                PRESET,
                "--artifact-root",
                str(root),
                "--output",
                str(run),
                "--retain-final",
                "--override",
                f"seed={seed}",
                "--override",
                f"+temporal_attention={KERNEL}",
                "--override",
                f"dataset.registry={CONFIGS}/registries/parcc_vb_pretrain.json",
                "--override",
                f"dataset.split_manifest={CONFIGS}/splits/vb_pretrain_only.json",
                "--override",
                "wandb.mode=offline",
                "--override",
                f"wandb.name=nuclr-vb-pretrain88-inductive-50k-batch84-seed{seed}",
            ]
            # Use a short private temp path for the W&B and loader Unix sockets.
            with tempfile.TemporaryDirectory(prefix=f"vb-{seed}-", dir="/tmp") as tmp:
                env = dict(
                    os.environ,
                    WANDB_MODE="offline",
                    TMPDIR=tmp,
                    OMP_NUM_THREADS="1",
                    MKL_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1",
                    TORCHINDUCTOR_COMPILE_THREADS="1",
                )
                subprocess.run(command, check=True, env=env)
            state["completed"].append(verify_final(run, seed, allocation, store))
        if [r["seed"] for r in state["completed"]] != [43, 44]:
            raise RuntimeError("Missing a completed seed")
        publish(state="complete", running=None)
    except Exception as exc:
        publish(state="failed", error=str(exc), release="not_requested")
        raise

    if release:
        # Slurm may terminate this supervisor as soon as the request is accepted.
        # Persist both verified checkpoint receipts before making the one request.
        try:
            owner = verify_step(allocation)
        except Exception as exc:
            publish(release="blocked", error=str(exc))
            raise
        publish(release="requesting")
        try:
            subprocess.run(
                ["scancel", "--user=" + owner, allocation], check=True, timeout=30
            )
        except Exception as exc:
            publish(release="unconfirmed", error=str(exc))
            raise
        publish(release="requested")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allocation", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--release-after-success", action="store_true")
    args = parser.parse_args()
    run_queue(
        args.allocation,
        args.seeds,
        args.artifact_root.resolve(strict=True),
        Path(os.environ["EDEN_OUTPUT_DIR"]),
        args.release_after_success,
    )
