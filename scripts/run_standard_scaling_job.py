"""Execute one authorized standard-sampling run, resuming at epoch boundaries.

The Slurm dependency must release this job only after its predecessor exits.
Training source and configuration are immutable snapshots recorded in plan.json.
"""

import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts.lifecycle import resolve_path, working_path
import subprocess


def read_json(path):
    return json.loads(resolve_path(path).read_text())


def resume_checkpoint(status, target_epochs):
    if status.get("state") == "complete":
        if status.get("completed_epochs") != target_epochs:
            raise RuntimeError("Completion status does not match the requested epochs")
        return None
    if status.get("state") not in {"running", "interrupted", "starting"}:
        raise RuntimeError(f"Refusing automatic restart of state {status.get('state')!r}")
    checkpoint = status.get("last_completed_checkpoint")
    if not checkpoint or not resolve_path(checkpoint).is_file():
        raise RuntimeError("No completed epoch checkpoint is available for safe resume")
    return str(resolve_path(checkpoint))


def selected_micro(calibration, expected_encoder):
    summary = read_json(Path(calibration) / "summary.json")
    workload = read_json(Path(calibration) / "workload.json")
    assert workload["sessions"] == dict(allen_visual_behavior=103, allen_visual_coding=58,
                                        ibl_brain_wide_bench_2026=452)
    assert workload["windows_per_epoch"] == 179306
    micro = summary["selected_micro_batch_size"]
    assert micro > 0 and 84 % micro == 0
    result = next(r for r in summary["results"] if r["micro_batch_size"] == micro)
    assert result["encoder_parameters"] == expected_encoder and result["eligible"]
    assert result["status"] == "passed"
    return micro, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queue_root", type=Path)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or int(os.environ.get("SLURM_CPUS_PER_TASK", "0")) != 28:
        raise RuntimeError("Requires a scheduled GPU job with 28 allocated CPUs")
    root = working_path(args.queue_root)
    plan = read_json(root / "plan.json")
    if plan["sampling"] != "original" or plan["epochs"] != 30:
        raise RuntimeError("This queue is restricted to the requested standard 30-epoch runs")
    source, output = resolve_path(plan["source"]), working_path(plan["output"])
    lock = (root / "execution.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    environment = os.environ.copy()
    environment.update(PYTHONPATH=f"{source}:{source / 'tests'}",
                       OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       NUMBA_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
                       MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    job = environment["SLURM_JOB_ID"]

    def publish(state, **extra):
        info = dict(state=state, job_id=job, output=str(output), sampling="original",
                    updated_at=datetime.datetime.now().astimezone().isoformat(), **extra)
        temp = root / ".queue-status.tmp"
        temp.write_text(json.dumps(info, indent=2) + "\n")
        temp.replace(root / "queue-status.json")
        print(json.dumps(info), flush=True)

    def run(command, logfile=None):
        if logfile:
            with Path(logfile).open("a") as log:
                subprocess.run(command, cwd=source, env=environment,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
        else:
            subprocess.run(command, cwd=source, env=environment, check=True)

    try:
        subprocess.run(["sha256sum", "--check", "--quiet", plan["runtime_manifest"]],
                       cwd=Path(__file__).resolve().parents[1], check=True)
        run(["sha256sum", "--check", "--quiet", plan["source_manifest"]])
        status_path = output / "status.json"
        checkpoint = None
        if status_path.exists():
            status = read_json(status_path)
            checkpoint = resume_checkpoint(status, plan["epochs"])
            if status["state"] == "complete":
                publish("complete", completed_epochs=30, note="Predecessor completed this run; no training repeated")
                return
            previous_job = status.get("job_id")
            if not previous_job or str(previous_job) == job:
                raise RuntimeError("Cannot establish that the previous trainer has exited")
            active_jobs = subprocess.check_output(
                ["squeue", "--noheader", "--user", str(os.getuid()), "--format=%A"],
                text=True).split()
            if str(previous_job) in active_jobs:
                raise RuntimeError(f"Previous allocation {previous_job} is still present")
        elif output.exists():
            raise RuntimeError("Existing output without a training status; inspect before restarting")

        publish("validating", resume_from=checkpoint)
        validation = Path(plan["validator"])
        run([plan["python"], str(validation), "--config", plan["config"],
             "--output", str(root / "model.json")], root / "preflight.log")
        counts = read_json(root / "model.json")
        assert counts["encoder"] == plan["encoder_parameters"]
        calibration = Path(plan["calibration"])
        if not (calibration / "summary.json").exists():
            if calibration.exists():
                raise RuntimeError("Incomplete calibration exists; inspect before restarting it")
            publish("calibrating")
            run([plan["python"], "-u", "scripts/benchmark_pretraining_batches.py",
                 "--config", plan["config"], "--output", str(calibration), "--batch", "84",
                 "--effective-batches", "84", "--samples", "1008", "--repeats", "2",
                 "--micro-sizes", *map(str, plan["micro_batch_candidates"])], root / "calibration.log")
        micro, measurement = selected_micro(calibration, counts["encoder"])
        estimate = dict(micro_batch_size=micro, batch_size=84, target_epochs=30,
                        measured_pairs_per_second=measurement["median_pairs_per_second"],
                        estimated_training_hours=30 * 179306 / measurement["median_pairs_per_second"] / 3600,
                        caveat="Warm-cache estimate; full epochs include additional I/O, compilation and checkpoint overhead.")
        (root / "timing-estimate.json").write_text(json.dumps(estimate, indent=2) + "\n")
        command = [plan["python"], "-u", "scripts/run_allen_pretraining.py", "--config", plan["config"],
                   "--output", str(output), "--require-idle-gpu", "--min-free-gib", "30"]
        if checkpoint:
            command += ["--resume", checkpoint]
        else:
            command += ["--override", f"micro_batch_size={micro}"]
        publish("training", micro_batch_size=micro, resume_from=checkpoint)
        run(command, root / f"training-{job}.log")
        status = read_json(status_path)
        assert status["state"] == "complete" and status["completed_epochs"] == 30
        run(["sha256sum", "--check", "--quiet", plan["source_manifest"]])
        publish("complete", completed_epochs=30)
    except BaseException as error:
        publish("failed", reason=f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    main()
