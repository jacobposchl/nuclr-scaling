"""Run the seed-42 paper-cache control and retain its validation-selected model."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "output", "cache", "data-root", "artifact-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    root, runtime = args.output.resolve(), args.runtime.resolve()
    sys.path.insert(0, str(runtime))
    from src.artifacts.lifecycle import atomic_json
    from src.artifacts.store import ArtifactStore, file_digest

    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / "run-status.json").exists():
            raise ValueError("Run already has status; inspect it before restarting")
        state = dict(state="starting", pid=os.getpid(),
                     pytorch_allocator=os.environ.get("PYTORCH_ALLOC_CONF"))

        def update():
            state["updated_at"] = datetime.now(timezone.utc).isoformat()
            atomic_json(root / "run-status.json", state)

        update()
        try:
            subprocess.run(["sha256sum", "--check", "--quiet", "source.sha256"], cwd=runtime, check=True)
            subprocess.run(["sha256sum", "--check", "--quiet", "input.sha256"], cwd=root, check=True)
            validation = json.loads((root / "validation/validation.json").read_text())
            if (validation["status"] != "passed"
                    or validation["embedding_source"]["sha256"] != file_digest(args.cache)
                    or any(c["missing_units"] for c in validation["embedding_source"]["coverage"].values())):
                raise ValueError("Missing or incompatible paper-cache validation")
            expected = dict(zen_reference_behavior=True, reward_protocol="change_aligned",
                            context_window=.8, batch_size=128, num_workers=25,
                            persistent_workers=True)
            if any(validation.get(key) != value for key, value in expected.items()):
                raise ValueError("Paper control requires validation of the original ZEN settings")
            if shutil.disk_usage(args.artifact_root).free < 2 * 2**30:
                raise RuntimeError("Less than 2 GiB free for decoder outputs")
            overrides = ["unit_encoder=zen_vb_paper", f"unit_encoder.embs_path={args.cache.resolve()}",
                f"data_root={args.data_root.resolve()}", f"artifact_root={args.artifact_root.resolve()}",
                f"output_dir={root}", "seed=42", "batch_size=128", "micro_batch_size=null",
                "num_workers=25", "persistent_workers=true", "zen_reference_behavior=true",
                "dataset.reward_protocol=change_aligned", "dataset.context_window=0.8", "disable_pbar=true",
                "progress_every_n_batches=10", "wandb.mode=disabled",
                "wandb.name=zen-vb-reward-paper42-0.8s-seed42-reference",
                "ckpt.every_n_epochs=null", "ckpt.publish_best=false"]
            command = [sys.executable, "-u", "train.py", "--config-name", "train_zen_vb", *overrides]
            with (root / "train.log").open("x") as log:
                child = subprocess.Popen(command, cwd=runtime, stdout=log, stderr=subprocess.STDOUT)
                state.update(state="training", child_pid=child.pid, command=command)
                update()
                code = child.wait()
            (root / "training_exit_code").write_text(f"{code}\n")
            if code:
                raise RuntimeError(f"Decoder exited {code}; see {root / 'train.log'}")
            state.update(state="retaining_selected_checkpoint", child_pid=None)
            update()

            import torch
            from omegaconf import OmegaConf

            published = json.loads((root / "published_results.json").read_text())
            results = Path(published["path"])
            best = json.loads((results / "best.json").read_text())
            source = root / "checkpoints" / published["run_id"] / "best.pt"
            checkpoint = torch.load(source, map_location="cpu", weights_only=False)
            if checkpoint["epoch"] + 1 != best["best_epoch_1based"]:
                raise ValueError("Selected checkpoint and validation-selected scores disagree")
            config = OmegaConf.to_container(OmegaConf.create(checkpoint["cfg"]), resolve=True)
            provenance = dict(run_id=published["run_id"], model="zen", family="ZEN",
                run_directory=str(root), completed_epochs=checkpoint["epoch"] + 1,
                train_step=checkpoint["train_step"], checkpoint_role="best", config=config,
                dataset=config["dataset"], embedding=checkpoint["embedding_provenance"],
                decoder_protocol=checkpoint["decoder_protocol"])
            identifier = ArtifactStore(args.artifact_root).publish_checkpoint(
                source, provenance, label="ZEN VB paper seed-42 selected decoder", remove_source=False,
                provenance_files=[runtime / "source.sha256", root / "input.sha256"])
            state.update(state="complete", run_id=published["run_id"], results=str(results),
                selected_checkpoint=identifier, selected_decoder_epoch=best["best_epoch_1based"],
                validation_balanced_accuracy=best["best_val_metric"],
                test_balanced_accuracy=best["best_test_metric"])
            (root / "exit_code").write_text("0\n")
            print(json.dumps(state, indent=2), flush=True)
        except BaseException as error:
            state.update(state="failed", error=str(error))
            (root / "exit_code").write_text("1\n")
            raise
        finally:
            update()


if __name__ == "__main__":
    main()
