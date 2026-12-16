"""Run VB speed regression on the exact frozen embeddings used by reward decoders."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from omegaconf import OmegaConf

from scripts.run_zen_vb_ccf import run_pair, verify_source
from scripts.run_zen_vb_running_speed import run_speed
from src.artifacts.lifecycle import atomic_json, working_path
from src.artifacts.store import ArtifactStore


def reward_source(store, analysis, *, ccf):
    folder = store.path("analyses", analysis)
    record = store.read("analyses", analysis)
    recipe = record["recipe"]
    cfg = OmegaConf.to_container(OmegaConf.load(folder / "config.yaml"), resolve=True)
    embedding = recipe["embedding"]
    if (recipe["operation"] != "zen_decoder_training" or recipe["task"] != "reward"
            or cfg["task"] != "reward" or cfg["dataset"]["task"] != "reward"
            or cfg["dataset"]["reward_protocol"] != "change_aligned"
            or cfg["dataset"]["context_window"] != .8 or not cfg["zen_reference_behavior"]
            or cfg["seed"] != 42 or cfg["unit_encoder_train"]["enable"]
            or embedding["kind"] != "collection" or embedding["dimension"] != 256
            or embedding["dataset_id"] != "allen_visual_behavior"
            or cfg["unit_encoder"]["collection_id"] != embedding["collection_id"]
            or embedding != json.loads((folder / "embeddings.json").read_text())
            or ("ccf.json" in record["files"]) != ccf or bool(cfg.get("ccf")) != ccf):
        raise ValueError(f"Expected a matching frozen VB reward run (CCF={ccf}): {analysis}")
    coords = None
    if ccf:
        coords = json.loads((folder / "ccf.json").read_text())["artifact_id"]
        if coords != cfg["ccf"]["artifact_id"]:
            raise ValueError("CCF configuration and saved source differ")
    return embedding, cfg["data_root"], coords


def prepare(store, family, run, epoch, plain, paired=None):
    embedding, data, _ = reward_source(store, plain, ccf=False)
    collection = embedding["collection_id"]
    recipe = store.read("collections", collection, verify=False)["recipe"]
    checkpoint = recipe["checkpoint_id"]
    training = store.read("checkpoints", checkpoint, verify=False)["recipe"]["training"]
    protocol = recipe["sampling"]["protocol"]
    if (recipe != embedding["recipe"] or training["run_id"] != run
            or training["completed_epochs"] != epoch or epoch < 1
            or training["train_step"] != protocol["encoder_train_step"]
            or protocol["name"] != "zen_vbn_reward_change_aligned_pretest_v1"):
        raise ValueError(f"Wrong encoder or sampling protocol for {family} E{epoch}")
    coords = None
    if paired:
        other, other_data, coords = reward_source(store, paired, ccf=True)
        if other != embedding or other_data != data:
            raise ValueError("Reward pair used different embeddings or datasets")
        store.read("analyses", coords, verify=False)
    return dict(family=family, encoder_run=run, encoder_epoch=epoch, steps=training["train_step"],
                checkpoint=checkpoint, collection_id=collection, data_root=data, reward=plain,
                reward_ccf=paired, ccf_artifact=coords)


def plan(store, args):
    entries = []
    for family in ("vb", "joint"):
        run = getattr(args, family + "_run")
        for spec in getattr(args, family):
            if not run or len(spec) not in (2, 3):
                raise ValueError(f"Supply --{family}-run and --{family} EPOCH REWARD_ID [CCF_REWARD_ID]")
            entries.append(prepare(store, family, run, int(spec[0]), *spec[1:]))
    if not entries:
        raise ValueError("No reward checkpoints specified")
    if (len({(x["family"], x["encoder_epoch"]) for x in entries}) != len(entries)
            or len({x["checkpoint"] for x in entries}) != len(entries)
            or len({x["data_root"] for x in entries}) != 1
            or len({x["ccf_artifact"] for x in entries if x["reward_ccf"]}) > 1):
        raise ValueError("Duplicate checkpoint or inconsistent data/coordinate sources")
    return entries


def execute(root, store, entries, commit):
    status = dict(state="running", completed=[], total=sum(1 + bool(x["reward_ccf"]) for x in entries))

    def update(**fields):
        status.update(fields)
        atomic_json(root / "queue-status.json", status)

    def record(entry, result, ccf):
        summary = {key: result[key] for key in ("run_id", "results", "selected_checkpoint",
                   "selected_decoder_epoch", "validation_r2", "test_r2")}
        status["completed"].append(dict(**entry, ccf=ccf, **summary))
        update(current=None)

    try:
        for entry in entries:
            epoch = entry["encoder_epoch"]
            name = f"{entry['family']}-e{epoch}"
            baseline = root / name
            update(current=name)
            verify_source(commit)
            embedding, data, _ = reward_source(store, entry["reward"], ccf=False)
            result = run_speed(baseline, store, data, entry["reward"], embedding=embedding, name=name)
            record(entry, result, False)
            if entry["reward_ccf"]:
                update(current=name + "-ccf")
                options = SimpleNamespace(local=True, ccf_artifact=entry["ccf_artifact"])
                result = run_pair(options, root / (name + "-ccf"), baseline, commit,
                                  expected_epoch=epoch, expected_analysis=Path(result["results"]).name)
                record(entry, result, True)
        update(state="complete")
    except BaseException as error:
        update(state="failed", error=str(error))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--local", action="store_true", help="Authorized workstation GPU")
    mode.add_argument("--check-only", action="store_true", help="Only verify saved input records")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--artifact-root", required=True, type=Path)
    for family in ("vb", "joint"):
        parser.add_argument(f"--{family}-run", help="Encoder training run ID")
        parser.add_argument(f"--{family}", nargs="+", action="append", default=[],
                            help="EPOCH REWARD_ID [CCF_REWARD_ID], repeat for each checkpoint")
    args = parser.parse_args()
    store = ArtifactStore(args.artifact_root)
    root = working_path(args.root, store.root)
    root.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip()
    verify_source(commit)
    entries = plan(store, args)
    with (root / "queue.json").open("x") as stream:
        json.dump(dict(commit=commit, task="running_speed", seed=42, entries=entries), stream, indent=2)
    print(f"Verified {len(entries)} collections and {sum(bool(x['reward_ccf']) for x in entries)} CCF pairs",
          flush=True)
    if args.local:
        execute(root, store, entries, commit)


if __name__ == "__main__":
    main()
