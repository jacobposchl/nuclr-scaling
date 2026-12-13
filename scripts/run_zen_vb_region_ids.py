"""Build categorical region codes and train a matched seed-42 ZEN reward control."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.artifacts.lifecycle import atomic_json
from scripts.run_zen_vb_epoch_queue import publish_selected_checkpoint
from scripts.run_zen_vb_region_queue import verify_component_baseline, verify_validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--region-baseline", type=Path, required=True)
    parser.add_argument("--atlas-directory", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    if not args.local and (not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURM_STEP_ID")):
        parser.error("Requires an authorized compute step or --local")
    os.environ["WANDB_MODE"] = "disabled"
    root, baseline, region_baseline = args.root.resolve(), args.baseline.resolve(), args.region_baseline.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / "run-status.json").exists():
            raise ValueError("Run already has status; inspect before restarting")
        state = dict(state="preparing", pid=os.getpid(), runtime=str(PROJECT), baseline=str(baseline),
                     region_baseline=str(region_baseline), seed=42, batch_size=128, ccf=None)

        def update():
            state["updated_at"] = datetime.now(timezone.utc).isoformat()
            atomic_json(root / "run-status.json", state)

        def run_stage(stage, command):
            state.update(state=stage, command=command)
            print(stage, flush=True)
            with (root / f"{stage}.log").open("x") as log:
                child = subprocess.Popen(command, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
                state["child_pid"] = child.pid
                update()
                code = child.wait()
            state["child_pid"] = None
            (root / f"{stage}_exit_code").write_text(f"{code}\n")
            if code:
                raise RuntimeError(f"{stage} exited {code}; see {root / f'{stage}.log'}")

        update()
        try:
            from hydra import compose, initialize_config_dir
            from omegaconf import OmegaConf
            from src.artifacts.store import ArtifactStore
            from src.artifacts.zen_region_ids import build_region_id_collection
            from src.decoding.vb_epoch_comparison import write_comparison

            subprocess.run(["sha256sum", "--check", "--quiet", "source.sha256"], cwd=PROJECT, check=True)
            for folder in (baseline, region_baseline):
                if (folder / "exit_code").read_text().strip() != "0":
                    raise ValueError(f"Baseline did not complete: {folder}")
            results = Path(json.loads((baseline / "published_results.json").read_text())["path"])
            region_results = Path(json.loads((region_baseline / "published_results.json").read_text())["path"])
            previous = OmegaConf.to_container(OmegaConf.load(results / "config.yaml"), resolve=True)
            region_cfg = OmegaConf.to_container(OmegaConf.load(region_results / "config.yaml"), resolve=True)
            verify_component_baseline(previous, region_cfg)
            embedding = json.loads((results / "embeddings.json").read_text())
            protocol = json.loads((results / "protocol.json").read_text())
            if json.loads((region_results / "protocol.json").read_text()) != protocol:
                raise ValueError("Region-subspace baseline uses a different decoder protocol")
            artifact_root, data_root = previous["artifact_root"], previous["data_root"]
            output = root / "decoder"
            if output.exists() or shutil.disk_usage(artifact_root).free < 2 * 2**30:
                raise ValueError("Output already exists or less than 2 GiB free")
            store = ArtifactStore(artifact_root)
            region_collection = region_cfg["unit_encoder"]["collection_id"]
            region_recipe = store.read("collections", region_collection)["recipe"]
            if (region_recipe.get("component") != "region"
                    or region_recipe.get("parent_collection") != embedding["collection_id"]):
                raise ValueError("Region-subspace baseline has different source embeddings")
            projection = store.read("analyses", region_recipe["projection_analysis"])["recipe"]
            print("Building training-only region vocabulary", flush=True)
            produced = build_region_id_collection(store, results, args.atlas_directory)
            atomic_json(root / "region_features.json", produced)
            collection = produced["collection_id"]
            recipe = store.read("collections", collection)["recipe"]
            if recipe["atlas_files"] != projection["atlas_files"] or recipe["dimension"] != 256:
                raise ValueError("Region atlas or decoder input dimension differs from baseline")
            state.update(collection_id=collection, summary=produced["summary"], output=str(output),
                         nuclr_values_used=False, num_workers=25)
            update()
            overrides = ["unit_encoder=zen_vb_collection", f"unit_encoder.collection_id={collection}",
                f"data_root={data_root}", f"artifact_root={artifact_root}", f"output_dir={output}",
                "seed=42", "batch_size=128", "micro_batch_size=null", "num_workers=25",
                "persistent_workers=true", "zen_reference_behavior=true", "dataset.reward_protocol=change_aligned",
                "dataset.context_window=0.8", "disable_pbar=true", "progress_every_n_batches=10",
                "wandb.mode=disabled", "wandb.name=zen-vb-region-id-seed42-reference",
                "ckpt.every_n_epochs=null", "ckpt.publish_best=false"]
            with initialize_config_dir(version_base="1.2", config_dir=str(PROJECT / "configs")):
                cfg = compose(config_name="train_zen_vb", overrides=overrides)
            verify_component_baseline(previous, OmegaConf.to_container(cfg, resolve=True))
            run_stage("validation", [sys.executable, "-u", "scripts/validate_zen_decoder.py",
                "--dataset", "vb", "--task", "reward", "--collection-id", collection,
                "--data-root", data_root, "--artifact-root", artifact_root, "--batch-size", "128",
                "--num-workers", "25", "--output", str(root / "validation"),
                *(["--local"] if args.local else [])])
            validation = json.loads((root / "validation/validation.json").read_text())
            verify_validation(validation, protocol, embedding, collection, recipe)
            run_stage("training", [sys.executable, "-u", "train.py", "--config-name", "train_zen_vb", *overrides])
            state.update(publish_selected_checkpoint(output, artifact_root, label="ZEN VB region-ID selected decoder"))
            if json.loads((Path(state["results"]) / "protocol.json").read_text()) != protocol:
                raise ValueError("Completed run protocol differs from baseline")
            (output / "exit_code").write_text("0\n")
            state["state"] = "plotting"
            update()
            comparison = dict(artifact_root=artifact_root, comparison_output=str(root / "comparison"), runs=[
                dict(epoch=20, label="Full NuCLR E20", collection_id=embedding["collection_id"], output=str(baseline)),
                dict(epoch=20, label="Region subspace", collection_id=region_collection, output=str(region_baseline)),
                dict(epoch=20, label="Region ID only", collection_id=collection, output=str(output))])
            atomic_json(root / "comparison_config.json", comparison)
            state["comparison"] = write_comparison(comparison)
            subprocess.run(["sha256sum", "--check", "--quiet", "source.sha256"], cwd=PROJECT, check=True)
            state["state"] = "complete"
            (root / "exit_code").write_text("0\n")
        except BaseException as error:
            state.update(state="failed", error=str(error))
            (root / "exit_code").write_text("1\n")
            raise
        finally:
            update()


if __name__ == "__main__":
    main()
