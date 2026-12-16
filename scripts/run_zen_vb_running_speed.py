"""Validate and train one seed-42 ZEN VB running-speed decoder from the paper cache."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from omegaconf import OmegaConf

from scripts.run_zen_vb_ccf import paper_cache, stage_environment
from scripts.run_zen_vb_epoch_queue import publish_selected_checkpoint
from src.artifacts.lifecycle import atomic_json, working_path
from src.artifacts.store import ArtifactStore


def reference_inputs(store, reference):
    """Resolve the frozen cache and dataset from the verified no-CCF control."""
    folder = store.path("analyses", reference)
    recipe = store.read("analyses", reference)["recipe"]
    config = OmegaConf.to_container(OmegaConf.load(folder / "config.yaml"), resolve=True)
    embedding = json.loads((folder / "embeddings.json").read_text())
    if (recipe["task"] != "reward" or config["dataset"]["task"] != "reward"
            or config["dataset"]["reward_protocol"] != "change_aligned"
            or config["dataset"]["context_window"] != .8 or not config["zen_reference_behavior"]):
        raise ValueError("Expected the original 0.8 s VB reward reference")
    published = dict(id=reference, path=str(folder), run_id=recipe["run_id"])
    cache = paper_cache(store, reference, published, config, embedding)
    return cache, embedding["sha256"], config["data_root"]


def check_validation(report, digest):
    expected = dict(status="passed", task="running_speed", dataset="vb", ccf=None,
                    zen_reference_behavior=True, context_window=.8, batch_size=128,
                    num_workers=25, persistent_workers=True,
                    split_counts={"train": 73, "val": 15, "test": 15})
    if any(report[k] != value for k, value in expected.items()):
        raise ValueError("Invalid running-speed decoder settings")
    source = report["embedding_source"]
    if source["sha256"] != digest or source["dimension"] != 256:
        raise ValueError("Unexpected reference cache")
    for split, windows in (("train", 19974), ("val", 4520), ("test", 1596)):
        audit = report["running_speed_audit"][split]
        batch = report["batches"][split]
        if (source["coverage"][split]["missing_units"] or audit["windows"] != windows
                or audit["recordings"] != expected["split_counts"][split]
                or batch["queries"] <= batch["samples"]):
            raise ValueError(f"Invalid {split} coverage, windows or speed targets")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", required=True, help="Authorized workstation GPU")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--paper-reference", required=True, help="Original seed-42 reward analysis ID")
    args = parser.parse_args()
    store = ArtifactStore(args.artifact_root)
    root = working_path(args.root, store.root)
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < 2 * 2**30:
        raise RuntimeError("Less than 2 GiB free for decoder outputs")
    cache, digest, data = reference_inputs(store, args.paper_reference)
    state = dict(paper_reference=args.paper_reference, cache_sha256=digest, task="running_speed",
                 seed=42, ccf=False, selection="mean validation R2")

    def stage(name, *command):
        with (root / f"{name}.log").open("x") as log, stage_environment() as env:
            env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
            env["WANDB_MODE"] = "disabled"
            atomic_json(root / "run-status.json", dict(state, state=name))
            print(f"Starting {name}", flush=True)
            subprocess.run([sys.executable, "-u", *command], cwd=PROJECT, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)

    with (root / "request.json").open("x") as handle:
        json.dump(state, handle, indent=2)
    try:
        stage("validation", "scripts/validate_zen_decoder.py", "--local", "--dataset", "vb",
              "--task", "running_speed", "--embeddings", "zen_vb_paper", "--embedding-cache", cache,
              "--data-root", data, "--artifact-root", str(store.root), "--batch-size", "128",
              "--num-workers", "25", "--output", str(root / "validation"))
        check_validation(json.loads((root / "validation/validation.json").read_text()), digest)
        stage("training", "train.py", "--config-name", "train_zen_vb", "task=running_speed",
              "unit_encoder=zen_vb_paper", f"unit_encoder.embs_path={cache}", f"data_root={data}",
              f"artifact_root={store.root}", f"output_dir={root}", "seed=42", "batch_size=128",
              "num_workers=25", "persistent_workers=true", "zen_reference_behavior=true",
              "disable_pbar=true", "ckpt.every_n_epochs=null", "ckpt.publish_best=false",
              "wandb.tags=[zen,decoding,vb,running_speed]", "wandb.name=zen-vb-running-speed-paper42")
        state.update(publish_selected_checkpoint(root, str(store.root),
                     label="ZEN VB running speed, seed-42 reference, selected by validation R2"))
        state["state"] = "complete"
        (root / "exit_code").write_text("0\n")
        print(json.dumps(state, indent=2), flush=True)
    except BaseException as error:
        state.update(state="failed", error=str(error))
        raise
    finally:
        atomic_json(root / "run-status.json", state)


if __name__ == "__main__":
    main()
