"""Wait for a saved epoch, stop only its training step, and extract without resume.

This controller uses only the standard library on the login node. Model loading
and extraction run through srun in the existing, explicitly specified allocation.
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
import re
import subprocess
import time


def read_json(path):
    return json.loads(resolve_path(path).read_text())


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def validate_plan(plan, status):
    job = str(plan["job_id"])
    if not job.isdigit() or not re.fullmatch(re.escape(job) + r"\.[0-9]+", plan["training_step"]):
        raise ValueError("Only a numeric training step inside the specified allocation may be stopped")
    if str(status.get("job_id")) != job:
        raise ValueError("Training belongs to a different allocation")
    if plan["allow_new_allocations"] is not False or plan["resume_after_extraction"] is not False:
        raise ValueError("This request permits neither new allocations nor automatic training resume")
    if not 0 < plan["pause_after_epoch"] < status["target_epochs"]:
        raise ValueError("Pause epoch must precede the configured training target")
    run = resolve_path(plan["training_run"])
    directory = resolve_path(status["checkpoint_dir"])
    if not directory.is_relative_to(run / "checkpoints"):
        raise ValueError("Checkpoint directory is outside the requested run")
    config = read_json(plan["extraction_config"])
    if [item["epoch"] for item in config["checkpoints"]] != plan["extract_epochs"]:
        raise ValueError("Extraction checkpoint epochs differ from the requested plan")
    for item in config["checkpoints"]:
        expected = resolve_path(Path(status["checkpoint_dir"]) / f"epoch_{item['epoch']}.pt")
        if resolve_path(item["path"]) != expected:
            raise ValueError("Extraction checkpoint is from another run or epoch")


def completed_checkpoint(plan, status):
    target = plan["pause_after_epoch"]
    if status.get("completed_epochs", 0) < target:
        return None
    directory = Path(status["checkpoint_dir"])
    checkpoint = resolve_path(directory / f"epoch_{target}.pt")
    last = resolve_path(status["last_completed_checkpoint"])
    expected_last = resolve_path(directory / "last.pt")
    if last != expected_last or not last.is_file():
        raise RuntimeError("The completed epoch has no saved resume checkpoint")
    if plan.get("resume_checkpoint_kind") == "rolling":
        if status['completed_epochs'] != target:
            raise RuntimeError('Rolling checkpoint has advanced beyond the requested pause epoch')
        if last.name != 'last.pt' or last.stat().st_size == 0:
            raise RuntimeError('Requested rolling checkpoint is missing or empty')
        return last
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise RuntimeError("Requested periodic checkpoint is missing or empty")
    return checkpoint


def active_steps(job):
    result = subprocess.check_output(
        ["squeue", "--noheader", "--steps", "--user", str(os.getuid()), "--format=%i"], text=True)
    return {item for item in result.split() if item.startswith(str(job) + ".")}


def extract_without_resume(command, log_path):
    # A failure deliberately leaves training paused, matching the user's request.
    with Path(log_path).open("a") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    args = parser.parse_args()
    plan = read_json(args.plan)
    work = working_path(args.plan.resolve().parent)
    lock = (work / "controller.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (work / "controller.pid").write_text(str(os.getpid()) + "\n")
    (work / "controller.host").write_text(os.uname().nodename + "\n")
    status_path = working_path(Path(plan["training_run"]) / "status.json")
    status = read_json(status_path)
    validate_plan(plan, status)
    job, step = str(plan["job_id"]), plan["training_step"]

    def publish(state, **updates):
        result = dict(state=state, job_id=job, training_step=step,
                      pause_after_epoch=plan["pause_after_epoch"], extract_epochs=plan["extract_epochs"],
                      allow_new_allocations=False, resume_after_extraction=False,
                      updated_at=datetime.datetime.now().astimezone().isoformat(), **updates)
        write_json(work / "controller-status.json", result)
        print(json.dumps(result), flush=True)

    try:
        if step not in active_steps(job):
            raise RuntimeError("The specified training step is not active")
        publish("waiting_for_saved_epoch")
        checked = time.monotonic()
        while True:
            status = read_json(status_path)
            if status["state"] != "running":
                raise RuntimeError(f"Training unexpectedly changed state: {status['state']}")
            checkpoint = completed_checkpoint(plan, status)
            if checkpoint is not None:
                break
            if time.monotonic() - checked > 60:
                if step not in active_steps(job):
                    raise RuntimeError("Training step ended before saving the requested epoch")
                checked = time.monotonic()
            time.sleep(1)

        validate_plan(plan, status)
        # completed_epochs is published only after both periodic and rolling
        # checkpoints have been written. The next epoch's partial work is disposable.
        publish("stopping_training", checkpoint=str(checkpoint), completed_epochs=status["completed_epochs"])
        subprocess.run(["scancel", "--signal=TERM", step], check=True)
        deadline = time.monotonic() + 180
        while step in active_steps(job):
            if time.monotonic() > deadline:
                raise RuntimeError("Training did not release the GPU; extraction was not launched")
            time.sleep(2)
        receipt = dict(job_id=job, stopped_step=step, checkpoint=str(checkpoint),
                       completed_epochs=status["completed_epochs"], paused_after_epoch=plan["pause_after_epoch"],
                       resume_after_extraction=False, reason="User requested pause and checkpoint extraction",
                       stopped_at=datetime.datetime.now().astimezone().isoformat())
        write_json(work / "training_pause.json", receipt)

        # Let the original queue observe the interrupted step and exit, then
        # distinguish this requested pause from an unexpected training failure.
        sequential = working_path(plan["sequential_queue_root"])
        settled = False
        with (sequential / "existing-allocation.lock").open("a") as queue_lock:
            for _ in range(45):
                try:
                    fcntl.flock(queue_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    settled = True
                    break
                except BlockingIOError:
                    time.sleep(2)
            if settled:
                paused = read_json(status_path)
                paused.update(state="paused", pause_after_epoch=plan["pause_after_epoch"],
                              resume_checkpoint=str(checkpoint), pause_receipt=str(work / "training_pause.json"),
                              updated_at=datetime.datetime.now().astimezone().isoformat())
                write_json(status_path, paused)
                write_json(plan["training_queue_status"], dict(state="paused", **receipt))
                write_json(sequential / "existing-allocation-status.json",
                           dict(state="held_for_training_resume", job_id=job, allow_new_allocations=False,
                                reason=plan.get('pause_reason', "95M width-only training paused by user"),
                                updated_at=receipt["stopped_at"]))
        command = ["srun", "--jobid=" + job, "--partition=dgx-b200", "--exact",
                   "--nodes=1", "--ntasks=1", "--cpus-per-task=28", "--gres=gpu:1",
                   "bash", plan["extraction_script"]]
        publish("extracting", checkpoint=str(checkpoint), training_queue_settled=settled)
        extract_without_resume(command, work / "launcher.log")
        if read_json(work / "status.json")["state"] != "complete":
            raise RuntimeError("Extraction exited without its completion marker")
        publish("complete", training_state="paused", checkpoint=str(checkpoint),
                summary=str(work / "summary.json"))
    except BaseException as error:
        publish("failed", error=f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    main()
