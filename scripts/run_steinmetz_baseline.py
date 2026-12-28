"""Run Steinmetz-only training and use the final encoder for both anatomical tasks."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


REFERENCE_SHA = "f87014086ab613806b466be1e6639270943f7ae123704925a7d80d953c7e555c"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def publish_evaluation(output):
    """Keep all training receipts, adding only results that the evaluator finished."""
    manifest = output / "eden-artifacts.json"
    train = read_json(manifest)
    evaluation_dir = output / "evaluation"
    evaluation = read_json(evaluation_dir / manifest.name)
    final = read_json(output / "summary.json")["checkpoint_id"]
    known = {(item["collectionId"], item["versionId"]) for item in train["inputs"]}
    checkpoint = ("nuclr-steinmetz-only-s42-50k-checkpoints", final)
    published = {(item.get("collectionId"), item["versionId"]) for item in train["outputs"]}
    inputs = {(item["collectionId"], item["versionId"]) for item in evaluation["inputs"]}
    if checkpoint not in published or inputs != known | {checkpoint}:
        raise ValueError("Evaluation inputs disagree with the training receipts")
    if len(evaluation["outputs"]) != 4:
        raise ValueError("Expected four evaluation outputs")
    for item in evaluation["outputs"]:
        path = (evaluation_dir / item["path"]).resolve(strict=True)
        train["outputs"].append({**item, "path": "evaluation/" + path.relative_to(evaluation_dir).as_posix()})
    pending = manifest.with_suffix(".tmp")
    pending.write_text(json.dumps(train, indent=2) + "\n", encoding="utf-8")
    pending.replace(manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--joint-predictions", required=True, type=Path)
    parser.add_argument("--target-steps", type=int, default=50000)
    parser.add_argument("--micro-batch-size", type=int, default=7)
    parser.add_argument("--minutes", type=int, required=True, help="Slurm step duration")
    args = parser.parse_args()
    if args.minutes <= 65:
        parser.error("Allow time for training, evaluation and shutdown")
    if hashlib.sha256(args.joint_predictions.read_bytes()).hexdigest() != REFERENCE_SHA:
        raise ValueError("Joint seed 42 E14 reference predictions changed")
    output = Path(os.environ["EDEN_OUTPUT_DIR"]).resolve()
    # Reserve one hour for readouts and five minutes for Slurm startup and shutdown.
    deadline = int(time.time()) + 60 * (args.minutes - 65)
    subprocess.run([
        sys.executable, "-m", "scripts.run_steinmetz_pretraining",
        "--root", str(args.root), "--artifact-root", str(args.artifact_root),
        "--deadline-unix", str(deadline), "--target-steps", str(args.target_steps),
        "--micro-batch-size", str(args.micro_batch_size),
    ], check=True)
    summary = output / "summary.json"
    state = read_json(summary)["state"]
    if state == "time_limit":
        print("Training reached its time budget. No final readouts were fitted.", flush=True)
        return
    if state != "complete":
        raise ValueError(f"Unexpected training state: {state}")
    # Starting a new process frees all training allocations, including CUDA caches.
    subprocess.run([
        sys.executable, "-m", "scripts.evaluate_steinmetz_only", "--summary", str(summary),
        "--processed", str(args.root), "--store", str(args.artifact_root),
        "--joint-predictions", str(args.joint_predictions), "--workers", "4",
    ], check=True, env={**os.environ, "EDEN_OUTPUT_DIR": str(output / "evaluation"),
                        "WANDB_MODE": "disabled"})
    publish_evaluation(output)
    print("Completed training and verified baseline readouts", flush=True)


if __name__ == "__main__":
    main()
