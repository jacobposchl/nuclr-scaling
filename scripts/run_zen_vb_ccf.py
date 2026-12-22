"""Validate and train paired VB CCF decoders from a frozen snapshot or pinned Eden checkout."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.artifacts.lifecycle import atomic_json
from src.artifacts.store import ArtifactStore, file_digest
from scripts.run_zen_vb_epoch_queue import publish_selected_checkpoint


@contextmanager
def stage_environment():
    """Keep DataLoader sockets below the Linux AF_UNIX path limit in deep job folders."""
    # Multiprocessing adds /pymp-XXXXXXXX/listener-XXXXXXXX to the temporary path.
    if len(os.fsencode(os.environ.get("TMPDIR", ""))) + len("/pymp-XXXXXXXX/listener-XXXXXXXX") < 108:
        yield os.environ.copy()
        return
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="zen-") as tmp:
        yield dict(os.environ, TMPDIR=tmp)


def verify_source(commit):
    if commit is None:
        subprocess.run(["sha256sum", "--check", "--quiet", "source.sha256"], cwd=PROJECT, check=True)
    else:
        # Eden creates a fresh checkout at the requested commit instead of a source archive.
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip()
        if head != commit or subprocess.check_output(["git", "status", "--porcelain"], cwd=PROJECT):
            raise RuntimeError("The pinned decoder checkout changed")


def paper_cache(store, analysis, published, config, embedding):
    """Check the original seed-42 run and frozen cache before either GPU stage."""
    if (published["id"] != analysis or Path(published["path"]) != store.path("analyses", analysis)):
        raise ValueError("Unexpected paper reference analysis")
    recipe = store.read("analyses", analysis)["recipe"]
    encoder = config["unit_encoder"]
    if (recipe["operation"] != "zen_decoder_training" or recipe["run_id"] != published["run_id"]
            or recipe["embedding"] != embedding or embedding.get("kind") != "zen_cache"
            or encoder.get("collection_id") or not encoder.get("embs_path")
            or config["seed"] != 42 or config.get("ccf") is not None):
        raise ValueError("Expected the paired seed-42 ZEN cache baseline")
    path = store.resolve_path(encoder["embs_path"]).resolve(strict=True)
    if str(path) != embedding["path"] or file_digest(path) != embedding["sha256"]:
        raise ValueError("Paper embedding cache differs from the recorded baseline")
    return str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Completed no-CCF run or parent of eN runs")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--epochs", nargs="+", type=int, help="Pair these encoder epochs in order")
    source.add_argument("--paper-reference", metavar="ANALYSIS_ID",
                        help="Use the imported cache of this completed no-CCF reference analysis")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ccf-artifact", required=True)
    parser.add_argument("--local", action="store_true", help="Use an explicitly authorized local GPU")
    args = parser.parse_args()
    if not args.local and (not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURM_STEP_ID")):
        parser.error("Requires an authorized compute step or --local")
    root, baseline = args.root.resolve(), args.baseline.resolve()
    if args.epochs and (min(args.epochs) < 1 or len(set(args.epochs)) != len(args.epochs)):
        parser.error("Expected distinct positive encoder epochs")
    commit = None
    if os.environ.get("EDEN_JOB_ID") and not (PROJECT / "source.sha256").exists():
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip()
    if not args.epochs:
        run_pair(args, root, baseline, commit)
        return

    pairs = [dict(epoch=e, baseline=str(baseline / f"e{e}")) for e in args.epochs]
    for pair in pairs:
        previous = Path(pair["baseline"])
        if (previous / "exit_code").read_text().strip() != "0":
            raise ValueError(f"Unfinished baseline: {previous}")
        pair["analysis"] = json.loads((previous / "published_results.json").read_text())["id"]
    root.mkdir(parents=True, exist_ok=True)
    with (root / "queue.json").open("x") as stream:
        json.dump(dict(commit=commit, ccf_artifact=args.ccf_artifact, pairs=pairs), stream, indent=2)
    completed = []
    for pair in pairs:
        epoch = pair["epoch"]
        print(f"Validating and training CCF for encoder E{epoch}", flush=True)
        result = run_pair(args, root / f"pair-e{epoch}", Path(pair["baseline"]), commit, epoch, pair["analysis"])
        metric = "r2" if result.get("task") == "running_speed" else "balanced_accuracy"
        completed.append({key: result[key] for key in (
            "encoder_epoch", "collection_id", "run_id", "results", "selected_checkpoint",
            "selected_decoder_epoch", f"validation_{metric}", f"test_{metric}")})
        atomic_json(root / "completed.json", completed)


def run_pair(args, root, baseline, commit, expected_epoch=None, expected_analysis=None,
             wandb_name=None, label=None):
    """Validate and train one CCF decoder paired with a completed no-CCF baseline.

    ``args.ccf_wavelengths`` (optional) pins the CCF grid; it is then enforced in the
    composed configuration, the validation report and the completed run's config.
    """
    paper = getattr(args, "paper_reference", None)
    wavelengths = getattr(args, "ccf_wavelengths", None)
    wavelengths = [float(w) for w in wavelengths] if wavelengths else None
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / "run-status.json").exists():
            raise ValueError("Run already has status; inspect it before restarting")
        state = dict(state="preparing", pid=os.getpid(), baseline=str(baseline),
                     runtime=str(PROJECT), git_commit=commit, ccf_artifact=args.ccf_artifact)

        def update():
            state["updated_at"] = datetime.now(timezone.utc).isoformat()
            atomic_json(root / "run-status.json", state)

        def run_stage(stage, command):
            state.update(state=stage, command=command)
            with stage_environment() as env, (root / f"{stage}.log").open("x") as log:
                if paper or task == "running_speed":
                    env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
                if task == "running_speed":
                    env["WANDB_MODE"] = "disabled"
                child = subprocess.Popen(command, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT,
                                         env=env)
                state["child_pid"] = child.pid
                update()
                code = child.wait()
            state["child_pid"] = None
            (root / f"{stage}_exit_code").write_text(f"{code}\n")
            if code:
                raise RuntimeError(f"{stage} exited {code}; see {root / f'{stage}.log'}")

        update()
        try:
            verify_source(commit)
            if (baseline / "exit_code").read_text().strip() != "0":
                raise ValueError("Requires a successfully completed no-CCF baseline")
            published = json.loads((baseline / "published_results.json").read_text())
            results = Path(published["path"])
            if expected_analysis and (published["id"] != expected_analysis or results.name != expected_analysis):
                raise ValueError("Paired baseline changed since the queue started")
            from hydra import compose, initialize_config_dir
            from omegaconf import OmegaConf
            from src.decoding.ccf import verify_ccf_baseline

            previous = OmegaConf.to_container(OmegaConf.load(results / "config.yaml"), resolve=True)
            task = previous["task"]
            if task not in {"reward", "running_speed"} or previous["dataset"]["task"] != task:
                raise ValueError("Expected a VB reward or running-speed baseline")
            artifact_root, data_root = previous["artifact_root"], previous["data_root"]
            embedding = json.loads((results / "embeddings.json").read_text())
            store = ArtifactStore(artifact_root)
            if paper:
                cache = paper_cache(store, paper, published, previous, embedding)
                name = "paper42"
                encoder_args = ["unit_encoder=zen_vb_paper", f"unit_encoder.embs_path={cache}"]
                validation_args = ["--embeddings", "zen_vb_paper", "--embedding-cache", cache]
                state.update(baseline_analysis=paper, baseline_run_id=published["run_id"],
                             embedding_cache=cache, embedding_sha256=embedding["sha256"])
            else:
                collection = previous["unit_encoder"]["collection_id"]
                encoder = store.read("checkpoints", embedding["recipe"]["checkpoint_id"])
                encoder_epoch = encoder["recipe"]["training"]["completed_epochs"]
                if expected_epoch is not None and encoder_epoch != expected_epoch:
                    raise ValueError(f"Expected encoder E{expected_epoch}, found E{encoder_epoch}")
                name = f"e{encoder_epoch}"
                encoder_args = ["unit_encoder=zen_vb_collection", f"unit_encoder.collection_id={collection}"]
                validation_args = ["--collection-id", collection]
                state.update(collection_id=collection, encoder_epoch=encoder_epoch)
            output = root / name
            if output.exists():
                raise ValueError(f"Refusing to overwrite {output}")
            overrides = [*encoder_args, f"task={task}",
                f"data_root={data_root}", f"artifact_root={artifact_root}", f"output_dir={output}",
                f"ccf.artifact_id={args.ccf_artifact}", "seed=42", "batch_size=128", "micro_batch_size=null",
                "num_workers=25", "persistent_workers=true", "zen_reference_behavior=true",
                "dataset.reward_protocol=change_aligned", "dataset.context_window=0.8", "disable_pbar=true",
                "progress_every_n_batches=10",
                f"wandb.name={wandb_name or f'zen-vb-{task}-{name}-ccf-seed42-reference'}",
                f"wandb.tags=[zen,decoding,vb,{task},ccf]",
                "ckpt.every_n_epochs=null", "ckpt.publish_best=false"]
            if wavelengths:
                from scripts.validate_zen_decoder import wavelength_override
                overrides.append(wavelength_override(wavelengths))
            with initialize_config_dir(version_base="1.2", config_dir=str(PROJECT / "configs")):
                cfg = compose(config_name="train_zen_vb_ccf", overrides=overrides)
            if wavelengths:
                resolved = [float(w) for w in cfg.decoder.ccf_wavelengths_um]
                if resolved != wavelengths:
                    raise ValueError(f"Resolved CCF wavelengths {resolved} differ from {wavelengths}")
                state["ccf_wavelengths_um"] = resolved
            verify_ccf_baseline(previous, OmegaConf.to_container(cfg, resolve=True))
            if shutil.disk_usage(artifact_root).free < 2 * 2**30:
                raise RuntimeError("Less than 2 GiB free for decoder outputs")
            state.update(output=str(output), baseline_results=str(results), task=task,
                         seed=42, batch_size=128, num_workers=25)
            run_stage("validation", [sys.executable, "-u", "scripts/validate_zen_decoder.py",
                "--dataset", "vb", "--task", task, *validation_args,
                "--ccf-artifact", args.ccf_artifact, "--data-root", data_root, "--artifact-root", artifact_root,
                "--batch-size", "128", "--num-workers", "25", "--output", str(root / "validation"),
                *(["--ccf-wavelengths", *map(repr, wavelengths)] if wavelengths else []),
                *(["--local"] if args.local else [])])
            validation = json.loads((root / "validation/validation.json").read_text())
            if wavelengths and validation.get("ccf_wavelengths_um") != wavelengths:
                raise ValueError("Validation used a different CCF wavelength grid")
            expected = dict(task=task, zen_reference_behavior=True, reward_protocol="change_aligned",
                            context_window=.8, batch_size=128, num_workers=25, persistent_workers=True)
            if (validation["status"] != "passed" or validation["embedding_source"] != embedding
                    or validation["ccf"]["artifact_id"] != args.ccf_artifact
                    or any(validation.get(key) != value for key, value in expected.items())
                    or validation["split_counts"] != json.loads((results / "protocol.json").read_text())["recording_counts"]):
                raise ValueError("Validation does not match the paired baseline and CCF source")
            if task == "running_speed":
                for phase in ("train", "val", "test"):
                    info = validation["batches"][phase]
                    if info["queries"] <= info["samples"]:
                        raise ValueError(f"Missing continuous running-speed targets for {phase}")
            state["ccf_coverage"] = validation["ccf"]["coverage"]
            run_stage("training", [sys.executable, "-u", "train.py", "--config-name", "train_zen_vb_ccf", *overrides])
            state.update(state="retaining_selected_checkpoint")
            update()
            current_results = Path(json.loads((output / "published_results.json").read_text())["path"])
            if (json.loads((current_results / "embeddings.json").read_text()) != embedding
                    or json.loads((current_results / "ccf.json").read_text()) != validation["ccf"]):
                raise ValueError("Completed run differs from the validated embeddings or CCF source")
            if json.loads((current_results / "protocol.json").read_text()) != json.loads((results / "protocol.json").read_text()):
                raise ValueError("Completed run protocol differs from baseline")
            if wavelengths:
                trained = OmegaConf.load(current_results / "config.yaml")
                if [float(w) for w in trained.decoder.ccf_wavelengths_um] != wavelengths:
                    raise ValueError("Completed run used a different CCF wavelength grid")
            verify_source(commit)
            if label is None:
                label = f"ZEN VB {task} paper seed-42 + CCF selected decoder" if paper else None
            if label is None and task == "running_speed":
                label = f"ZEN VB running speed E{encoder_epoch} + CCF selected decoder"
            state.update(publish_selected_checkpoint(output, artifact_root, label=label,
                                                      link_selected=getattr(args, "link_selected", False)))
            (output / "exit_code").write_text("0\n")
            state.update(state="complete")
            (root / "exit_code").write_text("0\n")
            print(json.dumps(state, indent=2), flush=True)
            return state
        except BaseException as error:
            state.update(state="failed", error=str(error))
            (root / "exit_code").write_text("1\n")
            raise
        finally:
            update()


if __name__ == "__main__":
    main()
