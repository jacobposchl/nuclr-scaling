"""Extract guarded VB means and run reference ZEN fits on a single GPU.

One output directory per invocation. Keep collection inputs and recording-level
scores in a private store, referencing verified source weights without copying.
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
TASKS = {"reward": "binary_bacc", "running_speed": "r2"}
SCHEDULE = {
    "init-s42": ("nuclr-init-s42", 0, 0),
    "vb-e55": ("8zqz0ko7", 55, 24640),
    "vb-e85": ("8zqz0ko7", 85, 38080),
    "joint-e10": ("gy8rikh7", 10, 36580),
    "joint-e20": ("gy8rikh7", 20, 73160),
    "joint-e31": ("gy8rikh7", 31, 113398),
}
BANDS = [32000, 16000, 8000, 4000, 2000, 1000, 500]
DATASET = "allen_visual_behavior"
WINDOWS = {"train": 19974, "val": 4520, "test": 1596}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "artifact-root", "data-root"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--ccf-artifact", required=True)
    parser.add_argument("--tasks", choices=TASKS, nargs="+", default=list(TASKS))
    parser.add_argument("--checkpoint", action="append", nargs=4, required=True,
                        metavar=("LABEL", "ID", "PATH", "SHA256"))
    args = parser.parse_args(argv)
    labels, ids, _, hashes = zip(*args.checkpoint)
    if len(set(labels)) != len(labels) or not set(labels) <= set(SCHEDULE):
        parser.error(f"Use unique checkpoint labels from {list(SCHEDULE)}")
    if len(set(ids)) != len(ids) or any(not re.fullmatch("[0-9a-f]{64}", h)
                                         for h in (*ids, *hashes, args.ccf_artifact)):
        parser.error("Expected distinct checkpoints and full SHA256 identities")
    if len(set(args.tasks)) != len(args.tasks):
        parser.error("Duplicate tasks")
    return args


def read(path):
    return json.loads(path.read_text())


def check_schedule(label, training):
    run, epoch, step = SCHEDULE[label]
    if ((training["run_id"], training["completed_epochs"], training["train_step"]) != (run, epoch, step)
            or training["config"]["seed"] != 42
            or (training.get("checkpoint_role") == "synthetic_initialization") != (epoch == 0)):
        raise ValueError(f"Unexpected pretraining schedule for {label}")


def prepare_inputs(args, store, root):
    from src.artifacts.lifecycle import atomic_json
    from src.artifacts.store import ArtifactStore, file_digest
    from src.artifacts.zen_vb_extraction import check_encoder_split
    from src.decoding.vb_protocol import recording_splits

    splits, _ = recording_splits()
    registry = read(PROJECT / "configs/registries/zen_vb_reward.json")
    registry["root"] = str(args.data_root)
    atomic_json(root / "registry.json", registry)
    source = ArtifactStore(args.artifact_root)
    aid = args.ccf_artifact
    anatomy = source.read("analyses", aid)
    # Preserve the exact input ID and files without editing an existing store.
    with store.build("analyses", anatomy["recipe"], anatomy["label"], anatomy["parents"]) as (stage, new):
        if new != aid or stage is None:
            raise ValueError("Unexpected CCF identity or nonempty destination")
        for relative in anatomy["files"]:
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source.path("analyses", aid) / relative, target)
    if store.read("analyses", aid)["files"] != anatomy["files"]:
        raise ValueError("Copied CCF payload differs")
    entries = {}
    for label, cid, raw, sha in args.checkpoint:
        path = Path(raw).expanduser().resolve(strict=True)
        if path.parent.name != cid or path.parent.parent.name != "checkpoints":
            raise ValueError(f"Expected checkpoint artifact directory for {label}")
        original = ArtifactStore(path.parents[2])
        recipe = original.read("checkpoints", cid, verify=False)["recipe"]
        training = recipe["training"]
        check_schedule(label, training)
        if sha != recipe["checkpoint_sha256"] or file_digest(path) != sha:
            raise ValueError(f"Checkpoint hash mismatch for {label}")
        cohort = "joint_inductive" if label.startswith("joint-") else "vb_only"
        check_encoder_split(training["config"]["data_provenance"]["split_manifest"]["partitions"],
                            splits, cohort)
        if store.register_checkpoint(path, training, label) != cid:
            raise ValueError(f"Checkpoint identity changed for {label}")
        entries[label] = dict(checkpoint_id=cid, checkpoint_sha256=sha, path=str(path),
                              epoch=training["completed_epochs"], train_step=training["train_step"],
                              encoder_cohort=cohort, encoder_run_id=training["run_id"])
    return entries


def verify_extraction(store, work, entry):
    [record] = read(work / "collections.json")
    audit = read(work / "verification.json")
    cid = record["collection_id"]
    manifest = store.read("collections", cid)
    recipe = manifest["recipe"]
    protocol = recipe["sampling"]["protocol"]
    if (manifest["parents"] != [{"kind": "checkpoints", "id": entry["checkpoint_id"]}]
            or recipe["checkpoint_id"] != entry["checkpoint_id"] or record["epoch"] != entry["epoch"]
            or protocol["encoder_train_step"] != entry["train_step"]
            or protocol["name"] != "zen_vbn_reward_change_aligned_pretest_v1"
            or protocol["reward_window"] != [0., .8] or protocol["guard_seconds"] != 20
            or audit["collection_id"] != cid or audit["missing_units"] != 0
            or not audit["all_finite"] or not audit["verified_payload_hashes"]
            or (audit["sessions"], audit["held_out_sessions"], audit["units"], audit["dimension"])
            != (103, 15, 72370, 256)
            or audit["neuron_window_observations"] != 24462330
            or not audit["minimum_test_gap_seconds"] >= 20 - 1e-7):
        raise ValueError(f"Guarded extraction failed for {cid}")
    return audit


def train_command(store, args, collection, task, ccf, folder):
    def path(key, value):
        return f"{key}={json.dumps(value.as_posix())}"

    cmd = ["train.py", "--config-name", "train_zen_vb_ccf" if ccf else "train_zen_vb",
           f"task={task}", "unit_encoder=zen_vb_collection", f"unit_encoder.collection_id={collection}",
           path("artifact_root", store.root), path("data_root", args.data_root), path("output_dir", folder),
           "zen_reference_behavior=true", "dataset.reward_protocol=change_aligned", "dataset.context_window=0.8",
           "seed=42", "batch_size=128", "micro_batch_size=null", "num_workers=25", "persistent_workers=true",
           "num_epochs=30", "early_stopping.patience=10", "disable_pbar=true", "ckpt.every_n_epochs=null",
           "ckpt.publish_best=false", "ckpt.save_last=false", "+ckpt.metrics_only=true",
           "wandb.mode=disabled", f"wandb.name=zen-vb-{folder.name}-seed42"]
    if ccf:
        cmd.append(f"ccf.artifact_id={args.ccf_artifact}")
    return cmd


def verify_selection(result, splits, task, completed):
    """Recompute validation selection from every recording, using the latest tied max."""
    best = read(result / "best.json")
    selected = best["best_epoch_1based"]
    if not 1 <= selected <= completed == min(30, selected + 10):
        raise ValueError("Incomplete VB fit")
    metric = TASKS[task]
    val_curve = {}
    for epoch in range(1, completed + 1):
        for split in ("val", "test"):
            report = read(result / f"{split}_epoch_{epoch:03d}.json")
            scores = report["per_recording"][metric]
            if (report["epoch"] != epoch or report["split"] != split or set(scores) != set(splits[split])
                    or len(scores) != 15 or not all(math.isfinite(s) for s in scores.values())):
                raise ValueError(f"Invalid {split} recording scores at epoch {epoch}")
            mean = math.fsum(scores.values()) / len(scores)
            logged = report["means"][f"{split}/avg_{metric}"]
            if not math.isclose(logged, mean, rel_tol=0, abs_tol=1e-10):
                raise ValueError(f"Invalid {split} mean at epoch {epoch}")
            if epoch == selected and not math.isclose(best[f"best_{split}_metric"], mean,
                                                      rel_tol=0, abs_tol=1e-10):
                raise ValueError(f"Incorrect selected {split} score")
            if split == "val":
                val_curve[epoch] = logged
    if max(val_curve, key=lambda e: (val_curve[e], e)) != selected:
        raise ValueError("Decoder was not selected by validation")
    return best


def verify_result(store, folder, entry, task, ccf_id, baseline=None):
    from omegaconf import OmegaConf
    from src.decoding.ccf import verify_ccf_baseline
    from src.decoding.vb_protocol import recording_splits

    published = read(folder / "published_results.json")
    rid, aid = published["run_id"], published["id"]
    result = store.path("analyses", aid)
    manifest = store.read("analyses", aid)
    recipe = manifest["recipe"]
    source = recipe["embedding"]
    cid = entry["collection_id"]
    splits, hashes = recording_splits()
    if (recipe["operation"] != "zen_decoder_training" or recipe["task"] != task or recipe["run_id"] != rid
            or source["collection_id"] != cid or source["recipe"]["checkpoint_id"] != entry["checkpoint_id"]
            or source["dataset_id"] != DATASET or source["dimension"] != 256
            or source != read(result / "embeddings.json")
            or manifest["parents"] != [{"kind": "collections", "id": cid}]
            or any(source["coverage"][split]["missing_units"] for split in splits)):
        raise ValueError("VB decoder input or coverage mismatch")
    cfg = OmegaConf.to_container(OmegaConf.load(result / "config.yaml"), resolve=True)
    protocol = read(result / "protocol.json")
    if (cfg["task"] != task or cfg["seed"] != 42 or cfg["batch_size"] != 128
            or not cfg["zen_reference_behavior"] or not cfg["ckpt"]["metrics_only"]
            or cfg["unit_encoder_train"]["enable"] or cfg["unit_encoder"]["collection_id"] != cid
            or protocol["task"] != task or protocol["recording_ids"] != splits
            or protocol["split_files_sha256"] != hashes or protocol["context_window_seconds"] != .8
            or protocol["data_schema"] != "allen_vb_change_aligned"
            or any(protocol["counts_before_context_and_inactive_unit_rejection"][k]["windows"] != n
                   for k, n in WINDOWS.items())):
        raise ValueError("VB decoder recording protocol mismatch")
    if (result / "ccf.json").exists() != bool(ccf_id):
        raise ValueError("Unexpected CCF mode")
    if ccf_id:
        ccf = read(result / "ccf.json")
        if (ccf["artifact_id"] != ccf_id or ccf["wavelengths_um"] != BANDS
                or ccf["dataset_id"] != DATASET or not ccf["include_warnings"]
                or ccf["coordinates_sha256"] != store.read("analyses", ccf_id)["files"]["coordinates.h5"]):
            raise ValueError("CCF input mismatch")
        reference = store.path("analyses", baseline["analysis_id"])
        if source != read(reference / "embeddings.json") or protocol != read(reference / "protocol.json"):
            raise ValueError("The CCF pair used different recordings or embeddings")
        verify_ccf_baseline(OmegaConf.to_container(OmegaConf.load(reference / "config.yaml"), resolve=True), cfg)
    completed = recipe["completed_epochs"]
    best = verify_selection(result, splits, task, completed)
    return dict(run_id=rid, analysis_id=aid, results=str(result), completed_epochs=completed,
                best=best, metric=TASKS[task], collection_id=cid,
                unit_means_sha256=source["consumed_unit_means_sha256"])


def run(args):
    from src.artifacts.lifecycle import atomic_json, working_path
    from src.artifacts.store import ArtifactStore
    from src.utils.run_resources import check_free_storage

    root = working_path(args.output_dir.resolve() / "sweep", root=args.artifact_root)
    root.mkdir(parents=True, exist_ok=False)
    store = ArtifactStore(root / "artifacts")
    state = dict(state="running", started=datetime.now(timezone.utc).isoformat(),
                 completed=[], caches={}, total=len(args.checkpoint) * len(args.tasks) * 2,
                 artifact_root=str(store.root), ccf_artifact=args.ccf_artifact)

    def update(**changes):
        state.update(updated=datetime.now(timezone.utc).isoformat(), **changes)
        atomic_json(root / "queue-status.json", state)

    def execute(name, command):
        update(current=name, command=command)
        print(f"{name}: {len(state['completed'])}/{state['total']} fits complete", flush=True)
        check_free_storage(root, 2)
        with (root / f"{name}.log").open("x") as log, tempfile.TemporaryDirectory(
                dir="/tmp" if sys.platform == "linux" else None, prefix="vb-") as tmp:
            env = dict(os.environ, TMPDIR=tmp, WANDB_MODE="disabled",
                       PYTORCH_ALLOC_CONF="expandable_segments:True")
            if name.startswith("extract-"):
                # Triton and torch.compile need development headers on the workstation.
                if not (Path(sysconfig.get_path("include")) / "Python.h").exists():
                    version = f"{sys.version_info.major}.{sys.version_info.minor}"
                    headers = sorted((Path.home() / "miniconda3/pkgs").glob(
                        f"python-{version}.*-*/include/python{version}/Python.h"))
                    if headers:
                        env["CPATH"] = os.pathsep.join(filter(None, (str(headers[-1].parent), env.get("CPATH"))))
            subprocess.run([sys.executable, "-u", *command], cwd=PROJECT, check=True, env=env,
                           stdout=log, stderr=subprocess.STDOUT)

    try:
        update(current="checking inputs")
        args.data_root = args.data_root.resolve(strict=True)
        check_free_storage(root, 2)
        entries = prepare_inputs(args, store, root)
        update(checkpoints=entries)
        for label, entry in entries.items():
            work = root / "extraction" / label
            config = root / f"{label}.json"
            atomic_json(config, dict(registry=str(root / "registry.json"), store=str(store.root),
                                     work_directory=str(work), reward_protocol="change_aligned",
                                     label=label, checkpoint_id=entry["checkpoint_id"],
                                     epoch=entry["epoch"], encoder_cohort=entry["encoder_cohort"]))
            execute(f"extract-{label}", ["scripts/extract_zen_vb_reward.py", "--config", str(config),
                    "--local", "--workers", "4", "--batch-windows", "8", "--max-batch-units", "6000",
                    "--gpu-memory-fraction", ".9"])
            cache = dict(**entry, **verify_extraction(store, work, entry))
            state["caches"][label] = cache
            update(current=None, command=None)
            for task in args.tasks:
                baseline = None
                for ccf in (False, True):
                    name = f"{label}-{'ccf7' if ccf else 'plain'}-{task}"
                    folder = root / "fits" / name
                    folder.mkdir(parents=True, exist_ok=False)
                    execute(name, train_command(store, args, cache["collection_id"], task, ccf, folder))
                    result = verify_result(store, folder, cache, task, args.ccf_artifact if ccf else None, baseline)
                    if not ccf:
                        baseline = result
                    state["completed"].append(dict(label=label, task=task, ccf=ccf, **result))
                    update(current=None, command=None)
        update(state="completed", current=None)
    except BaseException as exc:
        update(state="failed", error=repr(exc))
        raise


if __name__ == "__main__":
    run(parse_args())
