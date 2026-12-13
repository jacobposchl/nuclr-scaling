"""Validate and train region/residual ZEN variants sequentially from a frozen runtime."""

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
from src.decoding.vb_epoch_comparison import SCIENCE_KEYS
from scripts.run_zen_vb_epoch_queue import publish_selected_checkpoint


def verify_component_baseline(baseline, current):
    for key in (*SCIENCE_KEYS, "data_root", "ccf"):
        if baseline.get(key) != current.get(key):
            raise ValueError(f"Region variant differs from baseline: {key}")
    if current.get("ccf") is not None:
        raise ValueError("Region variants require CCF off")
    encoders = [{k: v for k, v in cfg["unit_encoder"].items() if k != "collection_id"}
                for cfg in (baseline, current)]
    if encoders[0] != encoders[1]:
        raise ValueError("Region variant changes the embedding loader")


def verify_validation(validation, baseline_protocol, baseline_embedding, collection, recipe):
    expected = dict(status="passed", zen_reference_behavior=True, reward_protocol="change_aligned",
                    context_window=.8, batch_size=128, num_workers=25, persistent_workers=True, ccf=None)
    embedding = validation["embedding_source"]
    if (any(validation.get(key) != value for key, value in expected.items())
            or embedding["collection_id"] != collection or embedding["recipe"] != recipe
            or embedding["coverage"] != baseline_embedding["coverage"]
            or validation["split_counts"] != baseline_protocol["recording_counts"]):
        raise ValueError("Validation differs from the paired baseline or projected collection")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--components", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    if not args.local and (not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURM_STEP_ID")):
        parser.error("Requires an authorized compute step or --local")
    os.environ["WANDB_MODE"] = "disabled"
    root, baseline = args.root.resolve(), args.baseline.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / "queue-status.json").exists():
            raise ValueError("Queue already has status; inspect it before restarting")
        state = dict(state="preparing", pid=os.getpid(), baseline=str(baseline), runtime=str(PROJECT),
                     runs={name: dict(state="pending") for name in ("region", "residual")})

        def update():
            state["updated_at"] = datetime.now(timezone.utc).isoformat()
            atomic_json(root / "queue-status.json", state)

        update()
        try:
            from hydra import compose, initialize_config_dir
            from omegaconf import OmegaConf
            from src.artifacts.store import ArtifactStore
            from src.decoding.vb_epoch_comparison import write_comparison

            subprocess.run(["sha256sum", "--check", "--quiet", "source.sha256"], cwd=PROJECT, check=True)
            if (baseline / "exit_code").read_text().strip() != "0":
                raise ValueError("Baseline did not finish successfully")
            results = Path(json.loads((baseline / "published_results.json").read_text())["path"])
            previous = OmegaConf.to_container(OmegaConf.load(results / "config.yaml"), resolve=True)
            embedding = json.loads((results / "embeddings.json").read_text())
            protocol = json.loads((results / "protocol.json").read_text())
            components = json.loads(args.components.read_text())
            if components["source_collection"] != embedding["collection_id"]:
                raise ValueError("Projection is not derived from the baseline embeddings")
            artifact_root, data_root = previous["artifact_root"], previous["data_root"]
            store = ArtifactStore(artifact_root)
            analysis_id = components["projection_analysis"]
            store.read("analyses", analysis_id)
            if json.loads((store.path("analyses", analysis_id) / "decoder_protocol.json").read_text()) != protocol:
                raise ValueError("Projection fitted using a different decoder split")
            checkpoint = store.read("checkpoints", embedding["recipe"]["checkpoint_id"])
            epoch = checkpoint["recipe"]["training"]["completed_epochs"]
            comparison = dict(artifact_root=artifact_root, comparison_output=str(root / "comparison"),
                runs=[dict(epoch=epoch, label="Full NuCLR", collection_id=embedding["collection_id"], output=str(baseline))])
            state.update(state="running", projection_analysis=analysis_id)
            for name in ("region", "residual"):
                collection = components["collections"][name]
                recipe = store.read("collections", collection)["recipe"]
                if (recipe["parent_collection"] != embedding["collection_id"] or recipe["component"] != name
                        or recipe["projection_analysis"] != analysis_id):
                    raise ValueError("Collection projection lineage differs")
                folder = root / name / f"e{epoch}"
                if folder.exists():
                    raise ValueError(f"Refusing to overwrite {folder}")
                if shutil.disk_usage(artifact_root).free < 4 * 2**30:
                    raise RuntimeError("Less than 4 GiB free for decoder outputs")
                folder.mkdir(parents=True)
                record = state["runs"][name]
                record.update(collection_id=collection, output=str(folder))
                state["current_component"] = name

                def run_stage(stage, command):
                    record.update(state=stage, command=command)
                    print(f"{name}: {stage}", flush=True)
                    with (folder / f"{stage}.log").open("x") as log:
                        child = subprocess.Popen(command, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
                        state["child_pid"] = child.pid
                        update()
                        code = child.wait()
                    state["child_pid"] = None
                    (folder / f"{stage}_exit_code").write_text(f"{code}\n")
                    if code:
                        record["state"] = "failed"
                        raise RuntimeError(f"{name} {stage} exited {code}; see {folder}")

                overrides = ["unit_encoder=zen_vb_collection", f"unit_encoder.collection_id={collection}",
                    f"data_root={data_root}", f"artifact_root={artifact_root}", f"output_dir={folder}",
                    "seed=42", "batch_size=128", "micro_batch_size=null", "num_workers=25",
                    "persistent_workers=true", "zen_reference_behavior=true", "dataset.reward_protocol=change_aligned",
                    "dataset.context_window=0.8", "disable_pbar=true", "progress_every_n_batches=10",
                    "wandb.mode=disabled", f"wandb.name=zen-vb-e{epoch}-{name}-seed42-reference",
                    "ckpt.every_n_epochs=null", "ckpt.publish_best=false"]
                with initialize_config_dir(version_base="1.2", config_dir=str(PROJECT / "configs")):
                    cfg = compose(config_name="train_zen_vb", overrides=overrides)
                verify_component_baseline(previous, OmegaConf.to_container(cfg, resolve=True))
                run_stage("validation", [sys.executable, "-u", "scripts/validate_zen_decoder.py",
                    "--dataset", "vb", "--task", "reward", "--collection-id", collection,
                    "--data-root", data_root, "--artifact-root", artifact_root, "--batch-size", "128",
                    "--num-workers", "25", "--output", str(folder / "validation"),
                    *(["--local"] if args.local else [])])
                validation = json.loads((folder / "validation/validation.json").read_text())
                verify_validation(validation, protocol, embedding, collection, recipe)
                run_stage("training", [sys.executable, "-u", "train.py", "--config-name", "train_zen_vb", *overrides])
                record.update(publish_selected_checkpoint(folder, artifact_root,
                    label=f"ZEN VB E{epoch} {name} selected decoder"))
                if json.loads((Path(record["results"]) / "protocol.json").read_text()) != protocol:
                    raise ValueError("Completed run protocol differs from baseline")
                (folder / "exit_code").write_text("0\n")
                record["state"] = "complete"
                update()
                comparison["runs"].append(dict(epoch=epoch, label="Region subspace" if name == "region" else "Residual",
                    collection_id=collection, output=str(folder)))
                subprocess.run(["sha256sum", "--check", "--quiet", "source.sha256"], cwd=PROJECT, check=True)
            state["state"] = "plotting"
            update()
            atomic_json(root / "comparison_config.json", comparison)
            state["comparison"] = write_comparison(comparison)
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
