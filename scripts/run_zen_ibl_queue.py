"""Run selected reference IBL decoders on one authorized GPU.

Execute from a frozen runtime snapshot containing source.sha256. All model
work, tests, and data checks take place in a supplied Slurm step or on an
explicitly authorized local GPU. Local callers must wait until the GPU is idle.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts.lifecycle import working_path
import time


TASKS = ("whisker", "wheel_speed", "reward")
COLLECTIONS = {
    "zen_nuclr_ibl_e10": "6611b70c9da3c6c5cd5bd77e8950d0309f2fcb34544b76293a2585480193678e",
    "zen_nuclr_scaled_e10": "59658f60a138831d9ae27777b278d8f5557d8caab2e9abf208c41f20f753d914",
    "zen_nuclr_42m_e10": "059a4d4647708698263259aa4900a7b361d679aba31e0177ccf845a7b665562b",
    "zen_nuclr_42m_deep_e5": "4d9fa5b9c1df3efa8a4836685b937a97285a80966809c3be01ed2178bec264bf",
    "zen_nuclr_42m_deep_e10": "8ce8f55d78abeafcd20d854110880d3351204126afbd34819f761fc100d89270",
    "zen_reference": None,
}
REFERENCE_CACHE = Path("/vast/projects/dyer1/lab/user/vinam/ibl-benchmark/embs/nwrhk6zp.pt")
CACHE_PRESET = "zen_ibl_cache"


def path_override(key, path):
    # Quote spaces and Hydra grammar characters such as ~ in Windows temp paths.
    return f"{key}={json.dumps(path.as_posix(), ensure_ascii=False)}"


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def run_summary(output):
    directories = list((output / "results").glob("*"))
    if not directories:
        return {}
    if len(directories) != 1:
        raise RuntimeError(f"Expected one fresh decoder run: {output}")
    result_dir = directories[0]
    timings = [read_json(p) for p in sorted(result_dir.glob("timing_epoch_*.json"))]
    timings = [value for value in timings if value is not None]
    return {
        "run_id": result_dir.name,
        "results": str(result_dir),
        "completed_epochs": max((item["epoch"] for item in timings), default=0),
        "mean_epoch_seconds": (sum(item["total_seconds"] for item in timings) / len(timings)
                               if timings else None),
        "progress": read_json(result_dir / "progress.json"),
        "best": read_json(result_dir / "best.json"),
        "best_checkpoint": str(output / "checkpoints" / result_dir.name / "best.pt"),
        "last_checkpoint": str(output / "checkpoints" / result_dir.name / "last.pt"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    location = parser.add_mutually_exclusive_group(required=True)
    location.add_argument("--allocation-id")
    location.add_argument("--local", action="store_true")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=["reward"])
    parser.add_argument("--embeddings", choices=[CACHE_PRESET, *COLLECTIONS])
    parser.add_argument("--embedding-cache", type=Path, help="IBL cache produced by extract_zen_ibl.py")
    parser.add_argument("--schema", choices=("bwb_v0.1.0", "zen"), default="bwb_v0.1.0")
    parser.add_argument("--collection-id", help="Override the preset's frozen embedding collection")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--num-workers", type=int, default=25)
    args = parser.parse_args()
    if len(set(args.tasks)) != len(args.tasks):
        parser.error("Each task can appear only once")
    if not args.local and (os.environ.get("SLURM_JOB_ID") != args.allocation_id
            or not os.environ.get("SLURM_STEP_ID")):
        parser.error("Requires a step in the specified existing allocation")
    if not args.local and int(os.environ.get("SLURM_CPUS_PER_TASK", "0")) < 28:
        parser.error("This queue requires the existing 28-CPU allocation")
    if args.num_workers < 0:
        parser.error("num-workers must be nonnegative")
    if args.embeddings is None:
        args.embeddings = "zen_nuclr_ibl_e10" if args.collection_id else CACHE_PRESET
    use_cache = args.embeddings == CACHE_PRESET
    if use_cache != bool(args.embedding_cache) or (args.embedding_cache and args.collection_id):
        parser.error("Use --embedding-cache PATH for zen_ibl_cache, or specify a historical preset alone")
    if args.collection_id and args.embeddings == "zen_reference":
        parser.error("The reference cache cannot be replaced with a collection")
    cache = REFERENCE_CACHE if args.embeddings == "zen_reference" else None
    if use_cache:
        cache = args.embedding_cache.expanduser().resolve(strict=True)
        if not cache.is_file():
            parser.error("--embedding-cache must be a file")
    collection_id = args.collection_id or COLLECTIONS.get(args.embeddings)
    preflight_tasks = [task for task in args.tasks if args.local or args.collection_id
                       or task != "reward" or args.embeddings != "zen_nuclr_ibl_e10"]

    root = working_path(args.root, root=args.artifact_root)
    runtime = Path(__file__).resolve().parents[1]
    os.chdir(runtime)
    sys.path.insert(0, str(runtime))
    if args.local:
        from src.utils.run_resources import require_idle_gpu, check_free_storage
        require_idle_gpu(os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
        check_free_storage(root, 15)
    root.mkdir(parents=True, exist_ok=True)
    state = {
        "state": "starting", "started_at": now(),
        "job_id": args.allocation_id, "step_id": os.environ.get("SLURM_STEP_ID"),
        "execution": "local" if args.local else "slurm",
        "embedding_collection": collection_id, "unit_encoder": args.embeddings,
        "embedding_cache": str(cache) if cache else None,
        "zen_reference_behavior": use_cache, "data_schema": args.schema,
        "batch_size": 512, "num_workers": args.num_workers, "seed": 42,
        "num_epochs": 30, "early_stopping": {"enable": True, "patience": 10,
                                              "min_epochs": None, "ties_reset_patience": True},
        "runs": {task: {"state": "pending", "output": str(root / task)} for task in args.tasks},
    }

    def publish(**updates):
        state.update(updates, updated_at=now())
        write_json(root / "queue-status.json", state)

    def verify_source():
        result = subprocess.run(["sha256sum", "--check", "--quiet", "source.sha256"],
                                capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError("Frozen runtime changed: " + result.stdout + result.stderr)

    def execute(command, log_path, *, task=None):
        verify_source()
        print(json.dumps({"started_at": now(), "command": command, "log": str(log_path)}), flush=True)
        with log_path.open("x") as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            publish(child_pid=child.pid, current_log=str(log_path))
            while True:
                try:
                    code = child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    code = None
                if task is not None:
                    state["runs"][task].update(run_summary(root / task))
                publish()
                if code is not None:
                    break
        verify_source()
        if code:
            raise RuntimeError(f"Command exited {code}; see {log_path}")

    try:
        if any((root / task).exists() for task in args.tasks):
            raise RuntimeError("Fresh queue requires unused task output directories")
        publish(state="testing", current="reference_protocol_and_decoder_tests")
        execute([sys.executable, "-m", "unittest", "discover", "-s", "tests",
                 "-p", "test_zen*.py", "-v"], root / "tests.log")

        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
        reference = json.loads((runtime / "configs/references/zen_ibl_may01.json").read_text())
        commands = {}
        for task in args.tasks:
            overrides = [
                f"task={task}", f"unit_encoder={args.embeddings}",
                f"zen_reference_behavior={str(use_cache).lower()}", f"dataset.schema={args.schema}",
                path_override("artifact_root", args.artifact_root.resolve()), path_override("output_dir", root / task),
                "stop_after_epochs=null", "ckpt.load_from=null", "early_stopping.enable=true",
                "early_stopping.patience=10", "num_epochs=30", "batch_size=512",
                f"num_workers={args.num_workers}",
                "seed=42",
                f"wandb.name={root.name if args.collection_id or use_cache else args.embeddings}-{task}-seed42-full",
                "disable_pbar=true",
            ]
            if use_cache:
                overrides.append(path_override("unit_encoder.embs_path", cache))
            if args.collection_id:
                overrides.append(f"unit_encoder.collection_id={args.collection_id}")
            if args.data_root:
                overrides.append(path_override("data_root", args.data_root.resolve()))
            with initialize_config_dir(config_dir=str(runtime / "configs"), version_base="1.2"):
                cfg = compose(config_name="train_zen_ibl", overrides=overrides)
            resolved = OmegaConf.to_container(cfg, resolve=True)
            for key, value in reference["runs"][task]["config"].items():
                if key in {"unit_encoder", "num_workers", "data_root"}:
                    continue
                actual = resolved[key]
                if key == "dataset":
                    actual = {name: actual[name] for name in value}
                if actual != value:
                    raise ValueError(f"Reference mismatch for {task}.{key}")
            if cache:
                if (Path(cfg.unit_encoder.embs_path).resolve(strict=True) != cache.resolve(strict=True)
                        or cfg.unit_encoder.missing_policy != "zero"):
                    raise ValueError("Unexpected ZEN cache or missing-unit policy")
            elif cfg.unit_encoder.collection_id != collection_id:
                raise ValueError("Unexpected embedding collection")
            if (cfg.unit_encoder_train.enable or cfg.stop_after_epochs is not None or cfg.ckpt.load_from is not None
                    or not cfg.ckpt.enable):
                raise ValueError("Unexpected embedding or checkpoint configuration")
            OmegaConf.save(cfg, root / f"{task}.yaml", resolve=True)
            commands[task] = [sys.executable, "-u", "train.py", "--config-name", "train_zen_ibl", *overrides]
        write_json(root / "plan.json", {"created_at": now(), "tasks": args.tasks,
                    "commands": commands, "reference": reference,
                    "unit_encoder": args.embeddings, "embedding_collection": collection_id,
                    "embedding_cache": state["embedding_cache"], "zen_reference_behavior": use_cache,
                    "data_schema": args.schema,
                    "preflight_tasks": preflight_tasks,
                    "encoder_exposure": "Check the encoder split and the specific embedding extraction record",
                    "source_manifest": str(runtime / "source.sha256")})

        for task in preflight_tasks:
            publish(state="validating", current=task)
            output = root / "validation" / task
            validation_command = [sys.executable, "-u", "scripts/validate_zen_decoder.py", "--task", task,
                     "--embeddings", args.embeddings, "--batch-size", "512",
                     "--artifact-root", str(args.artifact_root.resolve()), "--output", str(output)]
            if args.local:
                validation_command.append("--local")
            validation_command.extend(["--schema", args.schema])
            if use_cache:
                validation_command.extend(["--embedding-cache", str(cache)])
            if args.collection_id:
                validation_command.extend(["--collection-id", args.collection_id])
            if args.data_root:
                validation_command.extend(["--data-root", str(args.data_root.resolve())])
            execute(validation_command, root / f"validate-{task}.log")
            report = read_json(output / "validation.json")
            if not report or report.get("status") != "passed":
                raise RuntimeError(f"Missing successful {task} validation")
            if use_cache and (not report.get("zen_reference_behavior")
                              or report["embedding_source"].get("missing_policy") != "zero"
                              or report["embedding_source"].get("path") != str(cache)):
                raise RuntimeError(f"Validated a different IBL cache or evaluation mode for {task}")
            state["runs"][task]["validation"] = str(output / "validation.json")
            state["runs"][task]["embedding_coverage"] = report["embedding_source"].get("coverage", {})
            state["runs"][task]["embedding_dimension"] = report["embedding_source"]["dimension"]
            state["runs"][task]["embedding_sha256"] = report["embedding_source"].get("sha256")
            publish()

        for task in args.tasks:
            state["runs"][task].update(state="running", started_at=now())
            publish(state="running", current=task)
            execute(commands[task], root / f"{task}.log", task=task)
            summary = run_summary(root / task)
            if not summary.get("best") or not summary.get("completed_epochs"):
                raise RuntimeError(f"Run exited without complete validation/checkpoint results: {task}")
            if not all(Path(summary[key]).is_file() for key in ("best_checkpoint", "last_checkpoint")):
                raise RuntimeError(f"Missing decoder checkpoints: {task}")
            n_epochs = summary["completed_epochs"]
            best_epoch = summary["best"]["best_epoch_1based"]
            if n_epochs < 30 and n_epochs < best_epoch + 10:
                raise RuntimeError(f"Run ended without reaching cap or patience: {task}")
            state["runs"][task].update(summary, state="complete", finished_at=now(),
                                       stop_reason="epoch_cap" if n_epochs == 30 else "early_stopping")
            publish()
        publish(state="complete", current=None, child_pid=None, finished_at=now())
        write_json(root / "summary.json", state)
    except BaseException as error:
        publish(state="failed", error=f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    main()
