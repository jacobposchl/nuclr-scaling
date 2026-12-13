"""Extract rate summaries, then train a seed-42 ZEN rate-plus-CCF control."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.artifacts.lifecycle import atomic_json
from src.decoding.vb_epoch_comparison import SCIENCE_KEYS
from scripts.run_zen_vb_epoch_queue import publish_selected_checkpoint


def verify_rate_ccf_baseline(baseline, current):
    """The existing NuCLR+CCF control may change only its fixed feature collection."""
    if not baseline.get("ccf"):
        raise ValueError("Expected the completed NuCLR+CCF baseline")
    for key in (*SCIENCE_KEYS, "ccf", "data_root"):
        if baseline.get(key) != current.get(key):
            raise ValueError(f"Rate-plus-CCF run differs from baseline: {key}")
    encoders = [{k: v for k, v in cfg["unit_encoder"].items() if k != "collection_id"}
                for cfg in (baseline, current)]
    if encoders[0] != encoders[1]:
        raise ValueError("Rate feature loader settings differ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ccf", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--after-status", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    if not args.local and (not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURM_STEP_ID")):
        parser.error("Requires an authorized compute step or --local")
    os.environ["WANDB_MODE"] = "disabled"
    root, baseline = args.root.resolve(), args.baseline_ccf.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / "run-status.json").exists():
            raise ValueError("Run already has status; inspect before restarting")
        state = dict(state="preparing", pid=os.getpid(), baseline_ccf=str(baseline), runtime=str(PROJECT),
                     after_status=str(args.after_status.resolve()))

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
            from src.decoding.vb_epoch_comparison import write_comparison

            subprocess.run(["sha256sum", "--check", "--quiet", "source.sha256"], cwd=PROJECT, check=True)
            if (baseline / "exit_code").read_text().strip() != "0":
                raise ValueError("NuCLR+CCF baseline did not complete")
            results = Path(json.loads((baseline / "published_results.json").read_text())["path"])
            previous = OmegaConf.to_container(OmegaConf.load(results / "config.yaml"), resolve=True)
            embedding = json.loads((results / "embeddings.json").read_text())
            protocol = json.loads((results / "protocol.json").read_text())
            artifact_root, data_root = previous["artifact_root"], previous["data_root"]
            ccf_id = previous["ccf"]["artifact_id"]
            output = root / "decoder"
            if output.exists() or shutil.disk_usage(artifact_root).free < 2 * 2**30:
                raise ValueError("Output already exists or less than 2 GiB free")
            state.update(output=str(output), ccf_artifact=ccf_id, seed=42, batch_size=128,
                         num_workers=25, extraction_workers=args.workers, nuclr_values_used=False)
            run_stage("extraction", [sys.executable, "-u", "scripts/build_zen_rate_statistics.py",
                "--baseline-results", str(results), "--artifact-root", artifact_root,
                "--workers", str(args.workers), "--output", str(root / "rate_features.json")])
            produced = json.loads((root / "rate_features.json").read_text())
            store = ArtifactStore(artifact_root)
            collection = produced["collection_id"]
            recipe = store.read("collections", collection)["recipe"]
            if (recipe["operation"] != "zen_rate_feature_table_v1" or recipe["nuclr_values_used"] is not False
                    or recipe["sampling_reference_collection"] != embedding["collection_id"]):
                raise ValueError("Rate collection is not the requested NuCLR-free replacement")
            analysis = store.path("analyses", recipe["statistics_analysis"])
            store.read("analyses", recipe["statistics_analysis"])
            if json.loads((analysis / "decoder_protocol.json").read_text()) != protocol:
                raise ValueError("Rate features use a different decoder protocol")
            state.update(collection_id=collection, statistics_analysis=recipe["statistics_analysis"],
                         features=produced["features"], state="waiting_for_region")
            update()
            while True:
                dependency = json.loads(args.after_status.read_text())
                if dependency["state"] == "complete":
                    break
                if dependency["state"] == "failed":
                    raise RuntimeError("Preceding region run failed; inspect before GPU work")
                os.kill(dependency["pid"], 0)
                time.sleep(10)
            overrides = ["unit_encoder=zen_vb_collection", f"unit_encoder.collection_id={collection}",
                f"data_root={data_root}", f"artifact_root={artifact_root}", f"output_dir={output}",
                f"ccf.artifact_id={ccf_id}", "seed=42", "batch_size=128", "micro_batch_size=null",
                "num_workers=25", "persistent_workers=true", "zen_reference_behavior=true",
                "dataset.reward_protocol=change_aligned", "dataset.context_window=0.8", "disable_pbar=true",
                "progress_every_n_batches=10", "wandb.mode=disabled", "wandb.name=zen-vb-rate-ccf-seed42-reference",
                "ckpt.every_n_epochs=null", "ckpt.publish_best=false"]
            with initialize_config_dir(version_base="1.2", config_dir=str(PROJECT / "configs")):
                cfg = compose(config_name="train_zen_vb_ccf", overrides=overrides)
            verify_rate_ccf_baseline(previous, OmegaConf.to_container(cfg, resolve=True))
            run_stage("validation", [sys.executable, "-u", "scripts/validate_zen_decoder.py",
                "--dataset", "vb", "--task", "reward", "--collection-id", collection, "--ccf-artifact", ccf_id,
                "--data-root", data_root, "--artifact-root", artifact_root, "--batch-size", "128",
                "--num-workers", "25", "--output", str(root / "validation"), *(["--local"] if args.local else [])])
            validation = json.loads((root / "validation/validation.json").read_text())
            expected = dict(status="passed", zen_reference_behavior=True, reward_protocol="change_aligned",
                context_window=.8, batch_size=128, num_workers=25, persistent_workers=True)
            if (any(validation.get(key) != value for key, value in expected.items())
                    or validation["embedding_source"]["collection_id"] != collection
                    or validation["embedding_source"]["recipe"] != recipe
                    or validation["embedding_source"]["coverage"] != embedding["coverage"]
                    or validation["ccf"]["artifact_id"] != ccf_id
                    or validation["split_counts"] != protocol["recording_counts"]
                    or not validation.get("rate_readin_gradients_verified")):
                raise ValueError("Validation differs from the requested rate-plus-CCF control")
            run_stage("training", [sys.executable, "-u", "train.py", "--config-name", "train_zen_vb_ccf", *overrides])
            state.update(publish_selected_checkpoint(output, artifact_root, label="ZEN VB rate statistics plus CCF selected decoder"))
            if json.loads((Path(state["results"]) / "protocol.json").read_text()) != protocol:
                raise ValueError("Completed run protocol differs from baseline")
            (output / "exit_code").write_text("0\n")
            state["state"] = "plotting"
            update()
            comparison = dict(artifact_root=artifact_root, comparison_output=str(root / "comparison"), runs=[
                dict(epoch=20, label="NuCLR E20 + CCF", collection_id=embedding["collection_id"], output=str(baseline)),
                dict(epoch=20, label="Rate statistics + CCF", collection_id=collection, output=str(output))])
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
