"""Launch one full CCF reward decoder from a frozen snapshot in an existing job."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts.lifecycle import resolve_path, working_path

from run_zen_ibl_queue import COLLECTIONS, now, run_summary, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allocation-id", required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--embeddings", choices=COLLECTIONS, default="zen_nuclr_ibl_e10")
    parser.add_argument("--disable-early-stopping", action="store_true",
                        help="Complete all 30 epochs while retaining validation-selected best.pt")
    args = parser.parse_args()
    if (os.environ.get("SLURM_JOB_ID") != args.allocation_id
            or not os.environ.get("SLURM_STEP_ID")):
        parser.error("Requires a step inside the specified existing allocation")
    runtime = Path(__file__).resolve().parents[1]
    os.chdir(runtime)
    subprocess.run(["sha256sum", "--check", "--quiet", "source.sha256"], check=True)
    validation = json.loads(resolve_path(args.validation, root=args.artifact_root).read_text())
    if validation["state"] != "passed" or validation["checks"].get("with_ccf_batch512") != "passed":
        raise ValueError("Requires successful CCF validation including batch size 512")
    if validation["baseline"]["unit_encoder"] != args.embeddings:
        raise ValueError("Validated embedding preset differs from the requested full run")
    root = working_path(args.root, root=args.artifact_root)
    output = root / "reward"
    if output.exists():
        raise ValueError("Full run requires a fresh reward output directory")
    root.mkdir(parents=True, exist_ok=True)
    artifact_id = Path(validation["coordinate_artifact"]).name
    early_stopping = not args.disable_early_stopping
    command = [sys.executable, "-u", "train.py", "--config-name", "train_zen_ibl_ccf",
               "task=reward", "zen_reference_behavior=false",
               f"unit_encoder={args.embeddings}", f"ccf.artifact_id={artifact_id}",
               f"artifact_root={args.artifact_root.resolve()}", f"output_dir={output}",
               "batch_size=512", "num_workers=25", "num_epochs=30", "seed=42",
               "stop_after_epochs=null", "ckpt.load_from=null", f"early_stopping.enable={str(early_stopping).lower()}",
               "early_stopping.patience=10",
               f"wandb.name={args.embeddings}-reward-ccf-seed42-full", "disable_pbar=true"]
    state = {"state": "starting", "started_at": now(), "job_id": args.allocation_id,
             "step_id": os.environ["SLURM_STEP_ID"], "command": command,
             "coordinate_artifact": artifact_id, "baseline": validation["baseline"],
             "unit_encoder": args.embeddings, "embedding_collection": COLLECTIONS[args.embeddings],
             "batch_size": 512, "num_workers": 25, "early_stopping": {"enable": early_stopping, "patience": 10},
             "num_epochs": 30, "seed": 42, "validation": str(args.validation.resolve()),
             "runtime": str(runtime), "runs": {"reward": {"state": "starting", "output": str(output)}}}

    def publish():
        state["updated_at"] = now()
        write_json(root / "summary.json", state)

    publish()
    try:
        with (root / "reward.log").open("x") as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            state.update(state="running", child_pid=child.pid)
            state["runs"]["reward"]["state"] = "running"
            publish()
            while True:
                try:
                    code = child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    code = None
                state["runs"]["reward"].update(run_summary(output))
                publish()
                if code is not None:
                    break
        if code:
            raise RuntimeError(f"Decoder exited {code}; see {root / 'reward.log'}")
        if args.disable_early_stopping and state["runs"]["reward"].get("completed_epochs") != 30:
            raise RuntimeError("Expected all 30 epochs to complete with early stopping disabled")
        subprocess.run(["sha256sum", "--check", "--quiet", "source.sha256"], check=True)
        state.update(state="complete", finished_at=now())
        state["runs"]["reward"]["state"] = "complete"
        publish()
    except Exception as error:
        state.update(state="failed", error=f"{type(error).__name__}: {error}", finished_at=now())
        state["runs"]["reward"]["state"] = "failed"
        publish()
        raise


if __name__ == "__main__":
    main()
