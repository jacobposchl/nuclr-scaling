"""Pretrain a 10M Steinmetz-only encoder on the published seven-mouse split."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from scripts.extract_steinmetz import PLAN, check, make_registry
from src.artifacts.lifecycle import atomic_json
from src.artifacts.store import ArtifactStore, file_digest, write_json
from src.datasets.steinmetz_training import DATASET, inventory, pretraining_split


PROJECT = Path(__file__).resolve().parents[1]
PRESET = "train_nuclr_steinmetz_inductive_50k"
SOURCE = "nuclr-artifact-steinmetz-2019-sorted-v2"
CHECKPOINTS = "nuclr-steinmetz-only-s42-50k-checkpoints"


def schedule(pairs, micro, target):
    # The single-GPU baseline drops only a final incomplete microbatch.
    if micro <= 0 or 84 % micro:
        raise ValueError("Microbatch must divide the effective batch of 84")
    passes = 84 // micro
    steps = (pairs // micro + passes - 1) // passes
    if steps == 0 or target < 2 * steps:
        raise ValueError("Need at least two epochs for warmup and cosine decay")
    epochs = (target + steps // 2) // steps
    keep = sorted({max(1, round(epochs * n / 5)) for n in range(1, 6)})
    return dict(target_steps=target, steps_per_epoch=steps, target_epochs=epochs,
                scheduled_steps=steps * epochs, keep_epochs=keep)


def build_command(args, run, output, plan):
    cmd = [sys.executable, "-u", "-m", "scripts.run_allen_pretraining",
           "--config", PRESET, "--artifact-root", str(args.artifact_root),
           "--output", str(run), "--deadline-unix", str(args.deadline_unix),
           "--min-free-gib", "5"]
    if args.resume_run:
        previous = json.loads((run / "status.json").read_text())
        last = Path(previous["last_completed_checkpoint"])
        check(previous["state"] != "complete" and last.is_file()
              and last.resolve().is_relative_to(run.resolve() / "checkpoints"), "Invalid resume checkpoint")
        for filename in ("split_manifest.json", "registry.json"):
            check(json.loads((run / filename).read_text()) == json.loads((output / filename).read_text()),
                  f"Changed training inputs: {filename}")
        check(previous["target_epochs"] == plan["target_epochs"]
              and previous["micro_batch_size"] == args.micro_batch_size
              and previous["steps_per_epoch"] == plan["steps_per_epoch"],
              "Schedule mismatch on resume")
        return cmd + ["--resume", str(last)]
    overrides = [
        f"dataset.registry={output / 'registry.json'}",
        f"dataset.split_manifest={output / 'split_manifest.json'}",
        f"data_root={args.root}", f"micro_batch_size={args.micro_batch_size}",
        f"num_epochs={plan['target_epochs']}", f"pairs_per_epoch={plan['pairs_per_epoch']}",
        f"expected_steps_per_epoch={plan['steps_per_epoch']}",
        f"keep_epochs={json.dumps(plan['keep_epochs'], separators=(',', ':'))}",
    ]
    for value in overrides:
        cmd.extend(["--override", value])
    return cmd


def finish(store, run, output, plan):
    status = json.loads((run / "status.json").read_text())
    epoch = status["completed_epochs"]
    step = epoch * plan["steps_per_epoch"]
    last = Path(status["last_completed_checkpoint"])
    check(status["state"] == ("complete" if epoch == plan["target_epochs"] else "time_limit")
          and status["sessions"] == {DATASET: 63} and status["steps_per_epoch"] == plan["steps_per_epoch"]
          and status["last_epoch"]["train_step"] == step and last.is_file(),
          "Missing rolling checkpoint or unexpected schedule")
    inventory_path = Path(status["checkpoint_inventory"])
    records = json.loads(inventory_path.read_text())["checkpoints"] if inventory_path.exists() else {}
    ids, receipts = {}, []
    for number in plan["keep_epochs"]:
        if number > epoch:
            break
        cid = records[f"epoch:{number}"]["artifact_id"]
        path = store.checkpoint_path(cid)
        train = store.read("checkpoints", cid, verify=False)["recipe"]["training"]
        cfg = train["config"]
        check(train["completed_epochs"] == number
              and train["train_step"] == number * plan["steps_per_epoch"]
              and cfg["data_provenance"]["split_manifest"] == plan["split"]
              and cfg["seed"] == 42 and cfg["batch_size"] == 84
              and cfg["loss"]["weighting"] == "positive_matches"
              and cfg["triton_kernels"] == "temporal", f"Wrong checkpoint E{number}")
        ids[str(number)] = cid
        name = f"steinmetz-s42-e{number}.json"
        write_json(output / name, dict(seed=42, run_id=train["run_id"], epoch=number,
                                        train_step=train["train_step"], checkpoint_id=cid,
                                        checkpoint=str(path)))
        receipts.append(dict(collectionId=CHECKPOINTS, kind="checkpoint", versionId=cid,
                             path=name, epoch=number, step=train["train_step"], seed=42))
    current = ids.get(str(epoch))
    check(status["state"] != "complete" or current, "Missing final immutable version")
    summary = dict(plan, state=status["state"], epoch=epoch, step=step, train_step=step,
                   run_id=status["run_id"], checkpoint_ids=ids, checkpoint_id=current,
                   checkpoint=str(store.checkpoint_path(current, verify=False)) if current else None,
                   last_completed_checkpoint=str(last), last_epoch=status["last_epoch"])
    atomic_json(output / "eden-artifacts.json", {
        "inputs": [dict(collectionId=SOURCE, versionId=plan["split"]["manifest_sha256"])],
        "outputs": receipts,
    })
    atomic_json(output / "summary.json", summary)
    print("STEINMETZ", status["state"], "epoch", epoch, "step", step, "checkpoint", current, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Processed Steinmetz directory")
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--deadline-unix", type=int, required=True, help="End of the authorized step")
    parser.add_argument("--target-steps", type=int, default=50000)
    parser.add_argument("--micro-batch-size", type=int, choices=(3, 4, 6, 7), default=7)
    parser.add_argument("--resume-run", type=Path, help="Original .working/pretraining directory")
    args = parser.parse_args()
    job = os.environ["EDEN_JOB_ID"]
    check(re.fullmatch("[0-9a-f]{32}", job) and os.environ.get("SLURM_STEP_ID", "").isdecimal()
          and os.environ.get("SLURM_JOB_PARTITION") == "b200-mig45"
          and int(os.environ.get("SLURM_CPUS_PER_TASK", "0")) >= 6,
          "Requires an authorized 6-CPU Betty MIG45 step")
    args.deadline_unix = min(args.deadline_unix, int(os.environ.get("SLURM_JOB_END_TIME", args.deadline_unix)))
    output = Path(os.environ["EDEN_OUTPUT_DIR"]).resolve(strict=True)
    args.root = args.root.resolve(strict=True)
    args.artifact_root = args.artifact_root.resolve(strict=True)
    store = ArtifactStore(args.artifact_root)
    parent = store.root / ".working/pretraining"
    run = args.resume_run.resolve(strict=True) if args.resume_run else parent / f"steinmetz-s42-{job}"
    check(run.parent == parent and run.name.startswith("steinmetz-s42-"), "Wrong training directory")
    sha = json.loads(PLAN.read_text())["manifest_sha256"]
    path = args.root / "manifest.json"
    check(file_digest(path) == sha, "Unexpected Steinmetz release")
    mice = json.loads((PROJECT / "configs/analyses/steinmetz_regions.json").read_text())["test_mice"]
    split = pretraining_split(json.loads(path.read_text())["records"], mice, sha)
    write_json(output / "split_manifest.json", split)
    registry = make_registry(args.root, output / "registry.json")
    counts = inventory(registry, split)
    budget = schedule(counts["pairs_per_epoch"], args.micro_batch_size, args.target_steps)
    plan = dict(seed=42, split=split, run=str(run), batch_size=84, micro_batch_size=args.micro_batch_size,
                **counts, **budget)
    atomic_json(output / "summary.json", dict(plan, state="starting"))
    print("STEINMETZ", counts, budget, "run", run, flush=True)
    cmd = build_command(args, run, output, plan)
    check(args.deadline_unix - time.time() > 180, "Too little time to start training")
    with tempfile.TemporaryDirectory(prefix="stz-", dir="/tmp") as tmp:
        env = dict(os.environ, TMPDIR=tmp, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", TORCHINDUCTOR_COMPILE_THREADS="1")
        subprocess.run(cmd, cwd=PROJECT, env=env, check=True)
    finish(store, run, output, plan)


if __name__ == "__main__":
    main()
