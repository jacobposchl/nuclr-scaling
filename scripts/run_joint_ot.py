"""Validate and train a fresh Joint student using the frozen E41 transport plans."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import time

from src.datasets.joint_ot_pairs import BLOCKS

CHECK_STEPS = 96
TRAIN_STEPS = 41 * 3658
TEACHER_COLLECTION = "nuclr-ot-e41-train-s42-v1"


def teacher_inputs(sha256):
    return [dict(collectionId=TEACHER_COLLECTION, versionId=sha256)]


def check_updates(summary, steps, checking):
    counts = {block: (steps // 4 + 2 - i) // 3 for i, block in enumerate(BLOCKS)}
    expected = dict(updates=steps, train_step=steps, start_step=0,
                    ot_updates=steps // 4, by_stimulus=counts)
    if any(summary.get(k) != v for k, v in expected.items()):
        raise RuntimeError("Unexpected OT counts or rotation")
    for name, count in dict(total_loss=steps, ot_loss=steps // 4, ot_grad_norm=steps // 4,
                            grad_norm=steps if checking else 12).items():
        info = summary["stats"][name]
        if (info["count"] != count or not all(math.isfinite(value) for value in info.values())
                or ("norm" in name and info["min"] <= 0)):
            raise RuntimeError(f"Unexpected {name} diagnostics")


def check_steps(path):
    with path.open() as stream:
        rows = [json.loads(s) for s in stream]
    if len(rows) != CHECK_STEPS:
        raise RuntimeError("Wrong number of validation updates")
    for index, row in enumerate(rows, 1):
        pair = index // 4 - 1 if index % 4 == 0 else None
        stim = None if pair is None else pair % 3
        if (row["train_step"] != index or row["ot_pair_index"] != pair
                or row["ot_stimulus_index"] != stim or row["micro_batches"] != 2 * index
                or (row["ot_loss"] is None) != (pair is None)
                or not math.isclose(row["ot_weighted_loss"], .1 * (row["ot_loss"] or 0.))
                or not math.isclose(row["total_loss"], row["loss"] + row["ot_weighted_loss"],
                                    rel_tol=1e-5, abs_tol=1e-6)):
            raise RuntimeError(f"Inconsistent validation update {index}")
    warm = rows[12:]
    result = {}
    for key, times in (
        ("ordinary", [r["step_seconds"] for r in warm if r["ot_loss"] is None]),
        ("with_ot", [r["step_seconds"] for r in warm if r["ot_loss"] is not None]),
        ("auxiliary", [r["ot_seconds"] for r in warm if r["ot_loss"] is not None]),
    ):
        result[key] = dict(count=len(times), mean=statistics.mean(times), median=statistics.median(times))
    return result


def verified_validation(path, expected, teacher):
    from src.artifacts.store import file_digest
    if not expected or not path or file_digest(path) != expected:
        raise RuntimeError("Verified validation summary required for training")
    receipt = json.loads(path.read_text())
    if (receipt["teacher_sha256"] != teacher or receipt["mode"] != "validate"
            or receipt["state"] != "validated" or receipt["seed"] != 42
            or receipt["first_update_triton_calls"] != [2] * 6 or not receipt["warm_seconds"]):
        raise RuntimeError("Invalid validation receipt")
    check_updates(receipt["ot"], CHECK_STEPS, True)


def execute(args):
    from scripts import run_joint_seed_queue as joint
    from src.artifacts.lifecycle import atomic_json
    from src.artifacts.store import ArtifactStore, file_digest

    job, allocation = os.environ["EDEN_JOB_ID"], os.environ["SLURM_JOB_ID"]
    out = Path(os.environ["EDEN_OUTPUT_DIR"])
    checking = args.mode == "validate"
    if checking and args.publish_epochs:
        raise ValueError("--publish-epochs requires --mode train")
    if (not re.fullmatch("[a-f0-9]{32}", job) or not allocation.isdecimal()
            or not os.environ.get("SLURM_STEP_ID", "").isdecimal()
            or (not checking and os.environ.get("SLURM_JOB_PARTITION") != "dgx-b200")):
        raise RuntimeError("Expected an Eden GPU Slurm step")
    if not args.teacher.is_absolute() or file_digest(args.teacher) != args.sha256:
        raise RuntimeError("Unexpected frozen teacher")
    if not checking:
        verified_validation(args.validation, args.validation_sha256, args.sha256)

    started = time.time()
    limit = int(started) + 60 * args.minutes
    args.deadline_unix = min(limit, int(os.getenv("SLURM_JOB_END_TIME", str(limit)))) - 90
    args.artifact_root = args.store.resolve(strict=True)
    args.workers = 4 if checking else 56
    args.grouped_loss = True
    args.ram_windows, args.indexed_windows = not checking, checking
    args.ram_preload_workers = 24
    store = ArtifactStore(args.artifact_root)
    work = store.root / ".working" / "pretraining" / f"joint-ot-{job}"
    work.mkdir(parents=True, exist_ok=False)
    run = work / "seed-42"
    if checking:
        os.environ["WANDB_MODE"] = "disabled"
    elif os.getenv("WANDB_MODE") == "online":
        os.environ["WANDB_MODE"] = "offline"
    cmd = joint.command(args, 42, run)
    cmd = ["wandb.name=nuclr-joint-ot-e41-150k-seed42" if item.startswith("wandb.name=")
           else item for item in cmd]
    cmd += ["--override", f"+ot_teacher={args.teacher}", "--override", f"+ot_sha256={args.sha256}"]
    if checking:
        cmd += ["--override", f"+ot_check_steps={CHECK_STEPS}"]
    print("OT_RUN", args.mode, job, allocation, run, flush=True)
    with tempfile.TemporaryDirectory(prefix="ot42-", dir="/tmp") as tmp:
        env = dict(os.environ, TMPDIR=tmp, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", BLIS_NUM_THREADS="1",
                   TORCHINDUCTOR_COMPILE_THREADS="1")
        subprocess.run(cmd, cwd=joint.PROJECT, env=env, check=True)
    status = json.loads((run / "status.json").read_text())
    if not checking and status.get("state") == "time_limit":
        partial = joint.verify(store, run, 42, args)
        summary = status["last_epoch"]["ot"]
        check_updates(summary, partial["train_step"], False)
        atomic_json(out / "partial.json", dict(state="time_limit", checkpoint=partial,
                                               teacher_sha256=args.sha256, ot=summary))
        print("OT_TIME_LIMIT", json.dumps(partial), flush=True)
        raise RuntimeError("Reached time limit before E41, see partial.json for verified resume point")
    expected = dict(state="validated" if checking else "complete", job_id=allocation,
                    steps_per_epoch=3658, target_epochs=41, samples_per_epoch=460829,
                    completed_epochs=0 if checking else 41, sessions=joint.SESSIONS,
                    batch_size=126, micro_batch_size=63, accumulation_steps=2,
                    triton_kernels="temporal", first_update_triton_calls=[2] * 6)
    bad = [k for k, v in expected.items() if status.get(k) != v]
    if bad:
        raise RuntimeError(f"Unexpected joint status fields {bad}")
    check_updates(status["ot"], CHECK_STEPS if checking else TRAIN_STEPS, checking)
    report = dict(expected, seed=42, mode=args.mode, gpu=status["gpu"], ot=status["ot"],
                  teacher_sha256=args.sha256, validation_sha256=args.validation_sha256,
                  work=str(run), wall_seconds=time.time() - started)
    if checking:
        report.update(warm_seconds=check_steps(run / "steps.jsonl"),
                      peak_allocated_gpu_gib=status["peak_allocated_gpu_gib"],
                      peak_reserved_gpu_gib=status["peak_reserved_gpu_gib"])
    else:
        report.update(checkpoint=joint.verify(store, run, 42, args),
                      checkpoint_inventory=status["checkpoint_inventory"])
        record = store.read("checkpoints", report["checkpoint"]["artifact_id"], verify=False)
        config = record["recipe"]["training"]["config"]
        policy = config["data_provenance"]["joint_ot"]
        if (config["ot_sha256"] != args.sha256 or policy["coefficient"] != .1
                or policy["every_optimizer_steps"] != 4 or tuple(policy["stimuli"]) != BLOCKS):
            raise RuntimeError("Wrong checkpoint OT provenance")
    summary = out / "summary.json"
    atomic_json(summary, report)
    version = file_digest(summary)
    manifest = out / "eden-artifacts.json"
    outputs = json.loads(manifest.read_text())["outputs"] if args.publish_epochs else []
    outputs.append(dict(kind="metadata", path=summary.name, versionId=version))
    atomic_json(manifest, dict(inputs=teacher_inputs(args.sha256), outputs=outputs))
    print("OT_VERIFIED", version, json.dumps(report["ot"]["by_stimulus"]),
          json.dumps(report.get("warm_seconds")), report.get("peak_allocated_gpu_gib"),
          report.get("peak_reserved_gpu_gib"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("validate", "train"), required=True)
    parser.add_argument("--publish-epochs", action="store_true",
                        help="Report each finished checkpoint to Eden for workstation evaluation")
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--minutes", type=int, required=True)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--validation-sha256")
    execute(parser.parse_args())
