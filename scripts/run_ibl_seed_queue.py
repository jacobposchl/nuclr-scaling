"""Run fresh IBL-only temporal Triton seeds serially in one Betty MIG45 step."""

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
PRESET = "train_nuclr_ibl_pretrain_qc_10m_parcc_50epochs"
REGISTRY = PROJECT / "configs/registries/parcc_ibl_probe_qc.json"
SPLIT = PROJECT / "configs/splits/ibl_pretrain_neural_qc.json"


def command(args, seed, run):
    overrides = [
        f"seed={seed}", "+ibl_mig45=true", "+triton_kernels=temporal",
        "+loss.weighting=positive_matches", f"num_workers={args.workers}",
        f"micro_batch_size={args.micro_batch_size}", f"compile_kernels={str(args.compile_kernels).lower()}",
        f"dataset.registry={REGISTRY}", f"dataset.split_manifest={SPLIT}",
        f"wandb.name=nuclr-ibl-391-50epochs-mig45-triton-seed{seed}",
        f"wandb.mode={os.environ.get('WANDB_MODE', 'disabled')}",
    ]
    if args.ram_windows:
        overrides.extend(["+ram_windows=true", f"+ram_preload_workers={args.ram_preload_workers}"])
    if args.every_epoch:
        overrides.append("ckpt.every_n_epochs=1")
    cmd = [sys.executable, "-u", "-m", "scripts.run_allen_pretraining",
           "--config", PRESET, "--artifact-root", str(args.artifact_root), "--output", str(run),
           "--deadline-unix", str(args.deadline_unix), "--min-free-gib", "25"]
    for value in overrides:
        cmd.extend(["--override", value])
    return cmd


def verify(store, run, seed, args):
    status = json.loads((run / "status.json").read_text())
    epoch = status["completed_epochs"]
    passes = 84 // args.micro_batch_size
    expected = dict(state="complete" if epoch == 50 else "time_limit", seed=seed,
                    job_id=os.environ["SLURM_JOB_ID"], target_epochs=50, steps_per_epoch=1110,
                    samples_per_epoch=93212, sessions={"ibl_brain_wide_bench_2026": 391},
                    batch_size=84, micro_batch_size=args.micro_batch_size, accumulation_steps=passes,
                    triton_kernels="temporal", first_update_triton_calls=[passes] * 6,
                    compile_kernels=args.compile_kernels, loss_weighting="positive_matches")
    last = Path(status["last_completed_checkpoint"])
    if (not 1 <= epoch <= 50 or any(status.get(k) != v for k, v in expected.items())
            or status["resume_from"] is not None or status["last_epoch"]["train_step"] != epoch * 1110
            or last != run / "checkpoints" / status["run_id"] / "last.pt" or not last.stat().st_size
            or (args.ram_windows and status["ram_table"]["sessions"] != 391)):
        raise RuntimeError(f"Seed {seed} returned unexpected IBL training status")

    # The rolling checkpoint may be newer than any published one, even before E5.
    cadence = 1 if args.every_epoch else 5
    records = {}
    if epoch >= cadence:
        records = json.loads(Path(status["checkpoint_inventory"]).read_text())["checkpoints"]
    ids = {}
    for number in range(cadence, epoch + 1, cadence):
        record = records[f"epoch:{number}"]
        cid = record["artifact_id"]
        payload = store.checkpoint_path(cid, verify=True)
        train = store.read("checkpoints", cid, verify=False)["recipe"]["training"]
        cfg = train["config"]
        if (payload != Path(record["path"]) or record["epoch"] != number
                or train["run_id"] != status["run_id"] or train["completed_epochs"] != number
                or record["train_step"] != number * 1110 or train["train_step"] != number * 1110
                or cfg["seed"] != seed or cfg["num_workers"] != args.workers
                or cfg["micro_batch_size"] != args.micro_batch_size or cfg["batch_size"] != 84
                or cfg["ckpt"]["resume"] or cfg["ckpt"]["load_from"] is not None
                or cfg["loss"]["weighting"] != "positive_matches" or cfg["triton_kernels"] != "temporal"
                or cfg["compile_kernels"] != args.compile_kernels or cfg["views"]["duration"] != 20
                or cfg["views"]["max_distance"] != 120 or cfg["dataset"]["probe_qc"] != "exclude_fail"
                or cfg.get("ram_windows", False) != args.ram_windows
                or (args.ram_windows and cfg["ram_preload_workers"] != args.ram_preload_workers)):
            raise RuntimeError(f"Seed {seed} E{number} checkpoint provenance mismatch")
        ids[str(number)] = cid
    return dict(seed=seed, output=str(run), run_id=status["run_id"], epoch=epoch, train_step=1110 * epoch,
                checkpoint_ids=ids, last_completed_checkpoint=str(last), wandb_url=status.get("wandbUrl"))


def run_queue(args):
    job = os.environ["EDEN_JOB_ID"]
    allocation = os.environ["SLURM_JOB_ID"]
    if (not re.fullmatch("[0-9a-f]{32}", job) or not allocation.isdecimal()
            or not os.environ.get("SLURM_STEP_ID", "").isdecimal()
            or os.environ.get("SLURM_JOB_PARTITION") != "b200-mig45"):
        raise RuntimeError("Expected an Eden Slurm step on b200-mig45")
    store = ArtifactStore(args.artifact_root)
    work = store.root / ".working" / "pretraining" / f"ibl-50epochs-{job}"
    work.mkdir(parents=True, exist_ok=False)
    state = dict(allocation=allocation, deadline_unix=args.deadline_unix, work=str(work),
                 workers=args.workers, micro_batch_size=args.micro_batch_size,
                 compile_kernels=args.compile_kernels, ram_windows=args.ram_windows,
                 completed=[], pending_seeds=args.seeds.copy(), running=None)

    def publish(**updates):
        state.update(updates, updated_at=datetime.now(timezone.utc).isoformat())
        atomic_json(args.output / "queue-status.json", state)
        print("IBL_QUEUE", json.dumps(state), flush=True)

    try:
        required = 90
        for seed in args.seeds:
            remaining = args.deadline_unix - time.time()
            if remaining < required:
                publish(state="time_limit", running=None, required_seconds=required,
                        remaining_seconds=remaining)
                return
            run = work / f"seed-{seed}"
            publish(state="training", running=seed, current_output=str(run))
            started = time.monotonic()
            with tempfile.TemporaryDirectory(prefix=f"ibl-{seed}-", dir="/tmp") as tmp:
                env = dict(os.environ, TMPDIR=tmp, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                           OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", BLIS_NUM_THREADS="1",
                           TORCHINDUCTOR_COMPILE_THREADS="1")
                subprocess.run(command(args, seed, run), cwd=PROJECT, env=env, check=True)
            result = verify(store, run, seed, args)
            if result["epoch"] < 50:
                publish(state="time_limit", running=None, resume=result)
                return
            state["completed"].append(result)
            state["pending_seeds"].remove(seed)
            elapsed = time.monotonic() - started
            # Start 44 only if the whole measured seed 43, plus margin, fits.
            required = 1.05 * elapsed + 90
            publish(state="verified", running=None, current_output=None, last_seed_seconds=elapsed)
        publish(state="complete")
    except Exception as exc:
        publish(state="failed", error=str(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[43, 44])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--micro-batch-size", type=int, choices=(14, 28), default=14)
    parser.add_argument("--compile-kernels", action="store_true")
    parser.add_argument("--ram-windows", action="store_true")
    parser.add_argument("--ram-preload-workers", type=int, default=6)
    parser.add_argument("--every-epoch", action="store_true")
    parser.add_argument("--deadline-unix", type=int)
    args = parser.parse_args()
    if args.seeds not in ([43], [43, 44]):
        parser.error("Use --seeds 43 or --seeds 43 44")
    if args.workers < 0 or args.ram_preload_workers < 1:
        parser.error("Use nonnegative loader workers and positive preload workers")
    deadlines = [int(v) for v in (args.deadline_unix, os.getenv("SLURM_JOB_END_TIME")) if v is not None]
    if not deadlines:
        parser.error("Provide --deadline-unix when SLURM_JOB_END_TIME is unavailable")
    args.deadline_unix = min(deadlines)
    args.artifact_root = args.artifact_root.resolve(strict=True)
    run_queue(args)


if __name__ == "__main__":
    main()
