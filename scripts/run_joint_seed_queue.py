"""Train time-only joint NuCLR seeds serially inside one Eden full-B200 step."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from src.artifacts.lifecycle import atomic_json
from src.artifacts.store import ArtifactStore

PROJECT = Path(__file__).resolve().parents[1]
PRESET = "train_nuclr_joint_inductive_probe_window_150k"
GROUPED = "src.losses.nuclr_probe_grouped.GroupedProbeLoss"
STANDARD = "src.losses.nuclr_loss.NuCLRLoss"
SESSIONS = {"allen_visual_behavior": 88, "allen_visual_coding": 42, "ibl_brain_wide_bench_2026": 391}


def command(args, seed, run):
    overrides = [
        f"seed={seed}", "+triton_kernels=temporal", f"num_workers={args.workers}",
        f"dataset.registry={PROJECT}/configs/registries/parcc_allen_ibl_probe_qc.json",
        f"dataset.split_manifest={PROJECT}/configs/splits/allen_ibl_inductive_pretrain_probe_qc.json",
        f"wandb.name=nuclr-joint-probe-window-150k-triton-seed{seed}",
        f"wandb.mode={os.environ.get('WANDB_MODE', 'disabled')}",
    ]
    if args.grouped_loss:
        overrides.append(f"loss._target_={GROUPED}")
    if args.indexed_windows:
        overrides.append("+indexed_windows=true")
    if args.ram_windows:
        overrides.extend(["+ram_windows=true", f"+ram_preload_workers={args.ram_preload_workers}"])
    cmd = [sys.executable, "-u", "-m", "scripts.run_allen_pretraining",
           "--config", PRESET, "--artifact-root", str(args.artifact_root),
           "--output", str(run), "--deadline-unix", str(args.deadline_unix),
           "--min-free-gib", "25"]
    if args.publish_epochs:
        cmd.append("--publish-epochs")
    for value in overrides:
        cmd.extend(["--override", value])
    return cmd


def verify(store, run, seed, args):
    status = json.loads((run / "status.json").read_text())
    epoch = status["completed_epochs"]
    expected = dict(state="complete" if epoch == 41 else "time_limit", target_epochs=41,
                    job_id=os.environ["SLURM_JOB_ID"], steps_per_epoch=3658, samples_per_epoch=460829,
                    batch_size=126, micro_batch_size=63, accumulation_steps=2, sessions=SESSIONS,
                    triton_kernels="temporal", first_update_triton_calls=[2] * 6)
    if not 1 <= epoch <= 41 or any(status.get(k) != v for k, v in expected.items()):
        raise RuntimeError(f"Seed {seed} returned unexpected joint training status")
    last = Path(status["last_completed_checkpoint"])
    record = status["retained_checkpoint"]
    cid = record["artifact_id"]
    payload = store.checkpoint_path(cid, verify=True)
    train = store.read("checkpoints", cid, verify=False)["recipe"]["training"]
    cfg = train["config"]
    step = epoch * 3658
    if (not last.stat().st_size or last.name != "last.pt" or payload != Path(record["path"])
            or train["run_id"] != status["run_id"] or train["completed_epochs"] != epoch
            or record["epoch"] != epoch or record["train_step"] != step
            or train["train_step"] != step or status["last_epoch"]["train_step"] != step
            or cfg["seed"] != seed or cfg["num_workers"] != args.workers
            or cfg["triton_kernels"] != "temporal" or cfg["views"].get("same_stimulus_datasets") is not None
            or cfg["views"]["max_distance"] != 120 or cfg["views"]["duration"] != 20
            or cfg["loss"]["weighting"] != "equal_probe"
            or cfg.get("indexed_windows", False) != args.indexed_windows
            or cfg.get("ram_windows", False) != args.ram_windows
            or (args.ram_windows and cfg["ram_preload_workers"] != args.ram_preload_workers)
            or cfg["loss"]["_target_"] != (GROUPED if args.grouped_loss else STANDARD)):
        raise RuntimeError(f"Seed {seed} checkpoint provenance mismatch")
    return dict(seed=seed, output=str(run), run_id=train["run_id"], epoch=epoch, train_step=step,
                artifact_id=cid, checkpoint=str(payload), last_completed_checkpoint=str(last))


def run_queue(args):
    job = os.environ["EDEN_JOB_ID"]
    allocation = os.environ["SLURM_JOB_ID"]
    if (not re.fullmatch("[0-9a-f]{32}", job) or not allocation.isdecimal()
            or not os.environ.get("SLURM_STEP_ID", "").isdecimal()
            or os.environ.get("SLURM_JOB_PARTITION") != "dgx-b200"):
        raise RuntimeError("Expected an Eden Slurm step on dgx-b200")
    store = ArtifactStore(args.artifact_root)
    work = store.root / ".working" / "pretraining" / f"joint-150k-{job}"
    work.mkdir(parents=True, exist_ok=False)
    state = dict(allocation=allocation, deadline_unix=args.deadline_unix, work=str(work),
                 workers=args.workers, grouped_loss=args.grouped_loss,
                 indexed_windows=args.indexed_windows, ram_windows=args.ram_windows, completed=[],
                 pending_seeds=args.seeds.copy(), running=None)

    def publish(**updates):
        state.update(updates, updated_at=datetime.now(timezone.utc).isoformat())
        atomic_json(args.output / "queue-status.json", state)
        print("JOINT_QUEUE", json.dumps(state), flush=True)

    try:
        first_epoch_seconds = 0
        for seed in args.seeds:
            # Only reserve time for the next epoch, including cold startup on a new seed.
            if args.deadline_unix - time.time() < first_epoch_seconds * 1.05 + 90:
                publish(state="time_limit", running=None)
                return
            run = work / f"seed-{seed}"
            publish(state="training", running=seed, current_output=str(run))
            started = time.time()
            with tempfile.TemporaryDirectory(prefix=f"joint-{seed}-", dir="/tmp") as tmp:
                env = dict(os.environ, TMPDIR=tmp,
                           OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                           NUMEXPR_NUM_THREADS="1", BLIS_NUM_THREADS="1", TORCHINDUCTOR_COMPILE_THREADS="1")
                subprocess.run(command(args, seed, run), cwd=PROJECT, env=env, check=True)
            result = verify(store, run, seed, args)
            if result["epoch"] < 41:
                publish(state="time_limit", running=None, resume=result)
                return
            state["completed"].append(result)
            state["pending_seeds"].remove(seed)
            with (run / "epochs.jsonl").open() as stream:
                first_epoch_seconds = json.loads(next(stream))["seconds"]
            publish(state="verified", running=None, current_output=None,
                    last_seed_seconds=time.time() - started)
        publish(state="complete")
    except Exception as exc:
        publish(state="failed", error=str(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=56)
    parser.add_argument("--ram-preload-workers", type=int, default=1)
    parser.add_argument("--seeds", type=int, nargs="+", choices=(42, 43, 44), default=[43, 44])
    parser.add_argument("--publish-epochs", action="store_true",
                        help="Report each finished checkpoint to Eden for workstation evaluation")
    parser.add_argument("--grouped-loss", action="store_true")
    parser.add_argument("--wandb-offline", action="store_true",
                        help="Keep training metrics on the host when W&B tracking is enabled")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--indexed-windows", action="store_true")
    source.add_argument("--ram-windows", action="store_true")
    parser.add_argument("--deadline-unix", type=int)
    args = parser.parse_args()
    # The training override and the child environment both inherit this mode.
    if args.wandb_offline and os.environ.get("WANDB_MODE", "").lower() == "online":
        os.environ["WANDB_MODE"] = "offline"
    if args.workers < 1 or args.seeds != sorted(set(args.seeds)):
        parser.error("Use positive workers and distinct seeds in ascending order")
    deadlines = [int(v) for v in (args.deadline_unix, os.getenv("SLURM_JOB_END_TIME")) if v is not None]
    if not deadlines:
        parser.error("Provide --deadline-unix when SLURM_JOB_END_TIME is unavailable")
    args.deadline_unix = min(deadlines)
    args.artifact_root = args.artifact_root.resolve(strict=True)
    run_queue(args)


if __name__ == "__main__":
    main()
