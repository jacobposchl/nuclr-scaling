"""Verify a pinned historical no-CCF E112 result before pairing new VB fits."""
from pathlib import Path

from omegaconf import OmegaConf

from src.decoding.vb_protocol import recording_splits


def verify_existing_reward(store, entry, analysis_id):
    """Audit the original immutable publication and its guarded NuCLR collection."""
    from scripts.run_zen_vb_progress import DATASET, WINDOWS, read, verify_selection

    if (entry["epoch"], entry["train_step"]) != (112, 50176):
        raise ValueError("Only VB E112 baselines can be reused")
    manifest = store.read("analyses", analysis_id, verify=True)
    result = Path(store.path("analyses", analysis_id)).resolve()
    recipe = manifest["recipe"]
    source = recipe["embedding"]
    cid = source["collection_id"]
    collection = store.read("collections", cid, verify=True)
    checkpoint = entry["checkpoint_id"]
    splits, hashes = recording_splits()
    if (recipe["operation"] != "zen_decoder_training" or recipe["task"] != "reward"
            or recipe["files"] != manifest["files"]
            or manifest["parents"] != [{"kind": "collections", "id": cid}]
            or collection["parents"] != [{"kind": "checkpoints", "id": checkpoint}]
            or collection["recipe"]["checkpoint_id"] != checkpoint
            or source != read(result / "embeddings.json") or source["recipe"] != collection["recipe"]
            or source["dataset_id"] != DATASET or source["dimension"] != 256
            or any(source["coverage"][s]["missing_units"] for s in splits)):
        raise ValueError("Mismatched historical VB inputs")

    cfg = OmegaConf.to_container(OmegaConf.load(result / "config.yaml"), resolve=True)
    settings = dict(task="reward", zen_reference_behavior=True, seed=42, batch_size=128,
                    micro_batch_size=None, num_workers=25, persistent_workers=True,
                    num_epochs=30, precision="bf16", ccf=None)
    if (any(cfg.get(k) != v for k, v in settings.items()) or (result / "ccf.json").exists()
            or cfg["unit_encoder_train"]["enable"] or cfg["unit_encoder"]["collection_id"] != cid
            or cfg["dataset"]["reward_protocol"] != "change_aligned"
            or cfg["dataset"]["context_window"] != .8 or not cfg["model_ema"]["enable"]
            or not cfg["early_stopping"]["enable"] or cfg["early_stopping"]["patience"] != 10):
        raise ValueError("Expected a plain reference reward decoder")

    protocol = read(result / "protocol.json")
    sampling = source["recipe"]["sampling"]["protocol"]
    if (protocol["task"] != "reward" or protocol["data_schema"] != "allen_vb_change_aligned"
            or protocol["recording_ids"] != splits or protocol["split_files_sha256"] != hashes
            or protocol["context_window_seconds"] != .8
            or any(protocol["counts_before_context_and_inactive_unit_rejection"][s]["windows"] != n
                   for s, n in WINDOWS.items())
            or sampling["name"] != "zen_vbn_reward_change_aligned_pretest_v1"
            or sampling["checkpoint_id"] != checkpoint or sampling["encoder_train_step"] != entry["train_step"]
            or sampling["reward_window"] != [0., .8] or sampling["guard_seconds"] != 20
            or sampling["window_seconds"] != 20 or sampling["step_seconds"] != 10):
        raise ValueError("Historical VB reward protocol mismatch")
    sessions = {s["session_id"]: s for s in sampling["sessions"]}
    if len(sessions) != len(sampling["sessions"]) or set(sessions) != set().union(*splits.values()):
        raise ValueError("Historical VB collection recording mismatch")
    for split, ids in splits.items():
        for rid in ids:
            session = sessions[rid]
            record = protocol["recordings"][split][rid]
            if (session["decoder_split"] != split
                    or session["trial_metadata_sha256"] != record["trial_metadata_sha256"]
                    or (split == "test" and not session["first_test_start"] - session["last_embedding_end"]
                        >= 20 - 1e-7)):
                raise ValueError(f"Historical VB trials or test guard mismatch for {rid}")

    best = verify_selection(result, splits, "reward", recipe["completed_epochs"])
    return dict(analysis_id=analysis_id, results=str(result), collection_id=cid, best=best,
                unit_means_sha256=source["consumed_unit_means_sha256"])
