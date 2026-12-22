"""Run the fixed VB reward comparison sequentially, then render saved-score figures."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.artifacts.lifecycle import atomic_json


def publish_selected_checkpoint(folder, artifact_root, label=None, *, link_selected=False):
    import torch
    from omegaconf import OmegaConf
    from src.artifacts.store import ArtifactStore

    published = json.loads((folder / "published_results.json").read_text())
    results = Path(published["path"])
    best = json.loads((results / "best.json").read_text())
    source = folder / "checkpoints" / published["run_id"] / "best.pt"
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    if checkpoint["epoch"] + 1 != best["best_epoch_1based"]:
        raise ValueError("Selected model and validation-selected scores disagree")
    config = OmegaConf.to_container(OmegaConf.create(checkpoint["cfg"]), resolve=True)
    collection = config["unit_encoder"].get("collection_id")
    embedding = checkpoint["embedding_provenance"]
    parents = []
    if collection:
        parents.append(dict(kind="collections", id=collection))
    elif (embedding.get("kind") != "zen_cache" or not embedding.get("sha256")
          or not config["unit_encoder"].get("embs_path")):
        raise ValueError("Selected decoder lacks a collection or verified ZEN cache")
    provenance = dict(run_id=published["run_id"], model="zen", family="ZEN",
        run_directory=str(folder), completed_epochs=checkpoint["epoch"] + 1,
        train_step=checkpoint["train_step"], checkpoint_role="best", config=config,
        dataset=config["dataset"], embedding=embedding,
        decoder_protocol=checkpoint["decoder_protocol"], parents=parents)
    ccf = checkpoint.get("ccf_provenance")
    if ccf is not None:
        provenance["ccf"] = ccf
        provenance["parents"].append(dict(kind="analyses", id=ccf["artifact_id"]))
    if link_selected:
        # The training subprocess has exited. Finalize its selected weights
        # before linking them. The rolling last.pt is always independent.
        if source.is_symlink() or source.stat().st_nlink != 1:
            raise ValueError("Expected newly written decoder weights")
        source.chmod(source.stat().st_mode & ~0o222)
    artifact_id = ArtifactStore(artifact_root).publish_checkpoint(
        source, provenance, label=label or f"ZEN VB E{folder.name[1:]}{' + CCF' if ccf else ''} selected decoder", remove_source=False,
        link_finalized=link_selected,
        provenance_files=[source.parent / name for name in ("commit_id.txt", "diff.patch")
                          if (source.parent / name).exists()])
    metric = "r2" if config.get("task") == "running_speed" else "balanced_accuracy"
    return {"results": str(results), "run_id": published["run_id"],
            "selected_checkpoint": artifact_id, "selected_decoder_epoch": best["best_epoch_1based"],
            f"validation_{metric}": best["best_val_metric"], f"test_{metric}": best["best_test_metric"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    root, runtime = Path(config["queue_directory"]), Path(config["runtime"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / "queue-status.json").exists():
            raise ValueError("This queue already has status; inspect it before restarting")
        state = dict(state="waiting_for_paper", pid=os.getpid(),
                     after_run=config["after_run"],
                     pytorch_allocator=os.environ.get("PYTORCH_ALLOC_CONF"), runs={str(r["epoch"]):
                     dict(state="pending", **r) for r in config["runs"]})

        def update():
            state["updated_at"] = datetime.now(timezone.utc).isoformat()
            atomic_json(root / "queue-status.json", state)

        update()
        try:
            dependency = Path(config["after_run"])
            while True:
                status = json.loads(dependency.read_text())
                if status["state"] == "complete":
                    break
                if status["state"] == "failed":
                    raise RuntimeError(f"Paper control failed: {dependency}")
                try:
                    os.kill(status["pid"], 0)
                except ProcessLookupError as error:
                    raise RuntimeError("Paper supervisor exited without completing") from error
                time.sleep(15)
            state["state"] = "running"
            update()
            for run in config["runs"]:
                epoch, folder = run["epoch"], Path(run["output"])
                if folder.exists():
                    raise ValueError(f"Refusing to overwrite {folder}")
                if shutil.disk_usage(config["artifact_root"]).free < 2 * 2**30:
                    raise RuntimeError("Less than 2 GiB free; stopping before the next decoder")
                subprocess.run(["sha256sum", "--check", "--quiet", "source.sha256"],
                               cwd=runtime, check=True)
                folder.mkdir(parents=True)
                record = state["runs"][str(epoch)]
                state["current_epoch"] = epoch

                def run_stage(stage, command):
                    record.update(state=stage, command=command)
                    print(f"Encoder E{epoch}: {stage}", flush=True)
                    with (folder / f"{stage}.log").open("x") as log:
                        child = subprocess.Popen(command, cwd=runtime, stdout=log, stderr=subprocess.STDOUT)
                        state["child_pid"] = child.pid
                        update()
                        code = child.wait()
                    state["child_pid"] = None
                    (folder / f"{stage}_exit_code").write_text(f"{code}\n")
                    if code:
                        record["state"] = "failed"
                        raise RuntimeError(f"E{epoch} {stage} exited {code}; see {folder / f'{stage}.log'}")

                extraction_path = folder / "extraction_config.json"
                atomic_json(extraction_path, run["extraction"])
                run_stage("extract", [sys.executable, "-u", "scripts/extract_zen_vb_reward.py",
                    "--config", str(extraction_path), "--local", "--workers", "4",
                    "--batch-windows", "8", "--max-batch-units", "6000", "--gpu-memory-fraction", ".9"])
                extraction_root = Path(run["extraction"]["work_directory"])
                produced = json.loads((extraction_root / "collections.json").read_text())
                verified = json.loads((extraction_root / "verification.json").read_text())
                if (len(produced) != 1 or produced[0]["epoch"] != epoch
                        or verified["collection_id"] != produced[0]["collection_id"]
                        or verified["missing_units"] or verified["minimum_test_gap_seconds"] < 20 - 1e-7):
                    raise ValueError("Extracted collection failed the reference held-out guard audit")
                collection = produced[0]["collection_id"]
                run["collection_id"] = record["collection_id"] = collection
                run_stage("validate", [sys.executable, "-u", "scripts/validate_zen_decoder.py",
                    "--dataset", "vb", "--task", "reward", "--local", "--collection-id", collection,
                    "--data-root", config["data_root"], "--artifact-root", config["artifact_root"],
                    "--batch-size", "128", "--num-workers", "25", "--output", str(folder / "validation")])
                validation = json.loads((folder / "validation/validation.json").read_text())
                expected = dict(zen_reference_behavior=True, reward_protocol="change_aligned",
                                context_window=.8, batch_size=128, num_workers=25, persistent_workers=True)
                if (validation["status"] != "passed"
                        or validation["embedding_source"]["collection_id"] != collection
                        or any(validation.get(k) != v for k, v in expected.items())
                        or any(c["missing_units"] for c in validation["embedding_source"]["coverage"].values())):
                    raise ValueError("Missing or incompatible reference decoder validation")
                overrides = ["unit_encoder=zen_vb_collection", f"unit_encoder.collection_id={collection}",
                    f"data_root={config['data_root']}", f"artifact_root={config['artifact_root']}",
                    f"output_dir={folder}", "seed=42", "batch_size=128", "micro_batch_size=null",
                    "num_workers=25", "persistent_workers=true", "disable_pbar=true",
                    "zen_reference_behavior=true", "dataset.reward_protocol=change_aligned",
                    "dataset.context_window=0.8",
                    "progress_every_n_batches=10",
                    f"wandb.name=zen-vb-reward-e{epoch}-0.8s-seed42-reference",
                    "ckpt.every_n_epochs=null", "ckpt.publish_best=false"]
                command = [sys.executable, "-u", "train.py", "--config-name", "train_zen_vb", *overrides]
                run_stage("train", command)
                (folder / "exit_code").write_text("0\n")
                record.update(publish_selected_checkpoint(folder, config["artifact_root"]), state="complete")
                update()
                print(f"E{epoch} complete: test balanced accuracy {record['test_balanced_accuracy']:.6f}", flush=True)
            state.update(state="plotting", child_pid=None)
            update()
            comparison = root / "comparison_config.json"
            atomic_json(comparison, config)
            subprocess.run([sys.executable, str(PROJECT / "scripts/plot_zen_vb_epochs.py"),
                            "--config", str(comparison)], cwd=PROJECT, check=True)
            state.update(state="complete", comparison_output=config["comparison_output"])
            (root / "exit_code").write_text("0\n")
        except BaseException as error:
            state.update(state="failed", error=str(error))
            (root / "exit_code").write_text("1\n")
            raise
        finally:
            update()


if __name__ == "__main__":
    main()
