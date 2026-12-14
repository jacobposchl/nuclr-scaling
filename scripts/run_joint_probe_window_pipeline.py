"""Sequence validation, training, all-epoch extraction, then release an existing allocation.

The supervisor performs only scheduling and metadata I/O. Numerical work runs
in allocation steps. A failed stage stops the chain and leaves the allocation.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def training_complete(plan):
    status = json.loads((Path(plan["output"]) / "status.json").read_text())
    expected = dict(state="complete", job_id=plan["job_id"],
                    target_epochs=plan["epochs"], completed_epochs=plan["epochs"],
                    batch_size=plan["batch_size"], micro_batch_size=plan["micro_batch_size"],
                    steps_per_epoch=plan["steps_per_epoch"], samples_per_epoch=plan["samples_per_epoch"])
    if any(status.get(key) != value for key, value in expected.items()) or not status.get("run_id"):
        raise ValueError("Training completion does not match the authorized plan")
    if status["last_epoch"]["train_step"] != plan["total_steps"]:
        raise ValueError("Training did not complete the planned optimizer steps")
    return status


def collections_complete(plan):
    work = Path(plan["extraction_work"])
    status = json.loads((work / "status.json").read_text())
    completed = json.loads((work / "completed.json").read_text())
    collections = json.loads((work / "collections.json").read_text())
    if (status.get("state") != "completed" or status.get("sessions") != plan["extraction_sessions"]
            or status.get("collections") != plan["epochs"]
            or completed["collections"] != collections
            or len(collections) != plan["epochs"]
            or sorted(item["epoch"] for item in collections) != list(range(1, plan["epochs"] + 1))
            or len({item["collection_id"] for item in collections}) != plan["epochs"]):
        raise ValueError("All epoch collections must be verified and published before releasing the allocation")
    for item in collections:
        if not (Path(item["path"]) / "manifest.json").is_file():
            raise ValueError("A published collection manifest is missing")
    return collections


def extract(bundle, plan):
    if os.environ.get("SLURM_JOB_ID") != plan["job_id"] or not os.environ.get("SLURM_STEP_ID"):
        raise RuntimeError("Extraction requires a step in the authorized existing allocation")
    import torch
    from src.artifacts.checkpoint_discovery import checkpoint_records
    from src.artifacts.collections import expand_selection
    from src.artifacts.parallel_extract import extract_many_parallel
    from src.artifacts.store import ArtifactStore
    from src.artifacts.tracking import tracked_execution
    from src.datasets.allen_sessions import AllenRegistry, windows
    from src.utils.run_resources import check_free_storage, require_idle_gpu

    require_idle_gpu(os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    check_free_storage(bundle, 25)
    status = training_complete(plan)
    store = ArtifactStore(plan["artifact_root"])
    records = checkpoint_records(status["checkpoint_dir"], plan["artifact_root"], epochs_only=True)
    if [record["epoch"] for record in records] != list(range(1, plan["epochs"] + 1)):
        raise ValueError("Missing or duplicate retained epoch checkpoints")
    checkpoints = []
    for record in records:
        raw = torch.load(record["path"], map_location="cpu", weights_only=False)
        epoch = record["epoch"]
        if (raw["run_id"] != status["run_id"] or int(raw["epoch"]) + 1 != epoch
                or int(raw["train_step"]) != epoch * plan["steps_per_epoch"]):
            raise ValueError("Checkpoint run, epoch or step count differs from training")
        del raw
        cid = record["artifact_id"] or store.checkpoint_id_for_path(record["path"])
        if cid is None:
            raise ValueError("Retained checkpoint was not published")
        checkpoints.append(dict(label=f"NuCLR-joint-inductive-probe-window-{status['run_id']}-E{epoch}",
                                family="NuCLR", epoch=epoch, rate_separation=False,
                                path=record["path"], checkpoint_id=cid))
    training = Path(plan["output"])
    manifest = json.loads((training / "split_manifest.json").read_text())
    selection = [dict(entry, split=split) for split in ("eval", "pretrain")
                 for entry in manifest["partitions"][split]]
    registry = AllenRegistry(training / "registry.json")
    sessions = expand_selection(registry, selection)
    counts = dict(Counter(f"{s['dataset_id']}/{s['split']}" for s in sessions))
    if len(sessions) != plan["extraction_sessions"] or counts != plan["extraction_cohort"]:
        raise ValueError("Extraction cohort differs from the frozen pretrain/evaluation splits")
    subjects = {}
    for item in sessions:
        dataset, split = item["dataset_id"], item["split"]
        desc = registry.describe(dataset, item["session_id"])
        if (len(desc["rows"]) < 2 or not any(windows(desc["intervals"], 20., 20.))
                or any(row.get("qc_neural") == "FAIL" for row in desc["rows"])):
            raise ValueError("Empty session or failed-probe units in extraction cohort")
        subjects.setdefault((dataset, split), set()).update(row["subject_uid"] for row in desc["rows"])
    for dataset in plan["sessions"]:
        if subjects[(dataset, "pretrain")] & subjects[(dataset, "eval")]:
            raise ValueError("Pretrain and evaluation subjects overlap")
    config = dict(registry=str(training / "registry.json"), store=plan["artifact_root"],
                  work_directory=plan["extraction_work"], datasets=selection,
                  checkpoints=checkpoints, output="unit_mean")
    write_json(bundle / "extraction.json", config)
    write_json(bundle / "extraction-preflight.json", dict(state="passed", run_id=status["run_id"],
               epochs=[item["epoch"] for item in checkpoints], cohort=counts))
    with tracked_execution(store, "embedding_extraction", dict(config=config, **plan["extraction_settings"]),
                           name=f"joint-inductive-probe-window-{status['run_id']}-epochs1-{plan['epochs']}"):
        extract_many_parallel(config, **plan["extraction_settings"])
        collections = collections_complete(plan)
        write_json(bundle / "extraction-receipt.json", dict(
            computation_status="completed", tracking_status="disabled",
            collections=len(collections), sessions=len(sessions), run_id=status["run_id"],
            products=collections))


def supervise(bundle, plan, green_light):
    if not green_light or not plan.get("training_authorized") or not plan.get("terminate_after_extraction_authorized"):
        raise RuntimeError("Training and allocation release require explicit user authorization")
    with (bundle / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = bundle / "pipeline-status.json"
        if state_path.exists():
            raise RuntimeError("This pipeline has already been launched; inspect its state before recovery")
        state = dict(job_id=plan["job_id"], supervisor_pid=os.getpid(),
                     training="queued", extraction="queued", allocation_termination="queued")

        def publish(**updates):
            state.update(updates, updated_at=datetime.now(timezone.utc).isoformat())
            write_json(state_path, state)
            print(json.dumps(state), flush=True)

        def step(command, logfile):
            with (bundle / logfile).open("a") as output:
                subprocess.run(["bash", str(Path(plan["source"]) / "scripts/run_existing_gpu.sh"),
                                plan["job_id"], *command], check=True, cwd=plan["source"],
                               stdout=output, stderr=subprocess.STDOUT)

        try:
            runner = str(Path(plan["source"]) / "scripts/run_joint_probe_window.sh")
            publish(state="validating")
            step(["bash", runner, str(bundle), plan["python"], "validate"], "validation-step.log")
            receipt = json.loads((bundle / "validation-receipt.json").read_text())
            result = json.loads((Path(receipt["validation_directory"]) / "result.json").read_text())
            for key in ("batch_size", "micro_batch_size", "epochs", "steps_per_epoch", "total_steps"):
                if result[key] != plan[key]:
                    raise ValueError("Validated budget differs from authorized plan: " + key)
            publish(state="training", validation="passed", training="running")
            step(["bash", runner, str(bundle), plan["python"], "train", "--green-light"], "training-step.log")
            training = training_complete(plan)
            publish(state="extracting", training="completed", training_run_id=training["run_id"], extraction="running")
            # Verify frozen code before the second scientific stage too.
            subprocess.run(["sha256sum", "--check", "--quiet", str(bundle / "source.sha256")],
                           check=True, cwd=plan["source"])
            step([plan["python"], "-u", str(Path(plan["source"]) / "scripts/run_joint_probe_window_pipeline.py"),
                  "--bundle", str(bundle), "--stage", "extract"], "extraction.log")
            collections = collections_complete(plan)
            receipt = json.loads((bundle / "extraction-receipt.json").read_text())
            if receipt["computation_status"] != "completed" or receipt["collections"] != plan["epochs"]:
                raise ValueError("Extraction completion receipt is missing or incomplete")
            publish(state="terminating_allocation", extraction="completed", collections=len(collections),
                    allocation_termination="requested", extraction_receipt=receipt)
            subprocess.run(["scancel", plan["job_id"]], check=True)
            publish(state="completed", allocation_termination="scancel_succeeded")
        except BaseException as error:
            publish(state="failed", error=f"{type(error).__name__}: {error}",
                    allocation_termination="not_performed", recovery="Inspect logs; no replacement allocation requested")
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--stage", choices=("supervise", "extract"), default="supervise")
    parser.add_argument("--green-light", action="store_true")
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    plan = json.loads((bundle / "plan.json").read_text())
    if args.stage == "supervise":
        supervise(bundle, plan, args.green_light)
    else:
        # Only this extraction process and its workers inherit the override.
        os.environ["WANDB_MODE"] = "disabled"
        extract(bundle, plan)
