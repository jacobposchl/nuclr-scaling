"""Fixed ZEN IBL split audit and explicit IBL/VB protocol dispatch."""

import ast
import csv
import hashlib
from pathlib import Path


SPLIT_SHA256 = "c528f239aa4bb9b381069c7247559c81aa49c731b4f71805e30f2c6ba06534db"
IBL_SOURCE = Path(__file__).resolve().parents[1] / "datasets" / "ibl_benchmark"
IBL_TARGET = "src.datasets.ibl_benchmark.IBLBrainWideBench2026"


def recording_splits():
    path = IBL_SOURCE / "zs_behavior_rid_split.py"
    # Git can check out the same pinned split with CRLF on Windows.
    if hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != SPLIT_SHA256:
        raise ValueError("IBL recording splits changed from the reference ZEN protocol")
    values = {node.targets[0].id: ast.literal_eval(node.value)
              for node in ast.parse(path.read_text()).body if isinstance(node, ast.Assign)}
    return {split: values[f"ZS_{split.upper()}_RIDS"] for split in ("train", "val", "test")}


def split_manifest(data_root=None):
    splits = recording_splits()
    with (IBL_SOURCE / "bwm_qc.csv").open() as stream:
        subjects_by_rid = {}
        for row in csv.DictReader(stream):
            subjects_by_rid.setdefault(row["eid"], set()).add(row["subject_id"])
    subjects = {}
    for split, rids in splits.items():
        if len(set(rids)) != len(rids):
            raise ValueError(f"Duplicate {split} recording")
        if any(len(subjects_by_rid.get(rid, ())) != 1 for rid in rids):
            raise ValueError(f"Missing/ambiguous {split} recording subject metadata")
        subjects[split] = sorted({next(iter(subjects_by_rid[rid])) for rid in rids})
        if data_root is not None:
            regime = "eval" if split == "test" else "pretrain"
            folder = Path(data_root) / "ibl_brain_wide_bench_2026" / regime
            missing = [rid for rid in rids if not (folder / f"{rid}.h5").is_file()]
            if missing:
                raise FileNotFoundError(f"{split}: {len(missing)} missing recordings under {folder}")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if set(splits[a]) & set(splits[b]) or set(subjects[a]) & set(subjects[b]):
            raise ValueError(f"Overlapping {a}/{b} recordings or subjects")
    return {"split_sha256": SPLIT_SHA256, "recording_ids": splits, "subjects": subjects,
            "data_root": str(Path(data_root).expanduser().resolve()) if data_root is not None else None,
            "recording_counts": {key: len(value) for key, value in splits.items()},
            "subject_counts": {key: len(value) for key, value in subjects.items()},
            "decoder_selection": "mean validation recording metric; never test-selected",
            "encoder_exposure": "record separately for each embedding source"}


def decoder_protocol(cfg):
    """Dispatch explicit dataset protocols without changing saved IBL manifests."""
    target = cfg.dataset.get("_target_")
    if target == IBL_TARGET:
        if cfg.dataset.get("recording_level_qc") != "behavior":
            raise ValueError("ZEN IBL decoding requires recording_level_qc=behavior")
        if (cfg.dataset.get("pretrain_subject_factor") is not None
                or cfg.dataset.get("train_trial_factor") is not None):
            raise ValueError("Reference ZEN decoding uses all recordings/trials in each split")
        protocol = split_manifest(cfg.data_root)
        protocol["data_schema"] = cfg.dataset.get("schema", "zen")
        protocol["evaluation_domain"] = (
            "ts1_test_domain" if protocol["data_schema"] == "bwb_v0.1.0" else "test_domain")
        return protocol
    if target == "src.datasets.allen_vb_benchmark.AllenVisualBehaviorBenchmark":
        from src.decoding.vb_protocol import split_manifest as vb_split_manifest
        task = cfg.dataset.get("task")
        if task not in {"reward", "running_speed"} or task != cfg.get("task", task):
            raise ValueError("Expected matching ZEN VB reward or running_speed tasks")
        if cfg.dataset.get("split_pretrain_across_trials", False):
            raise ValueError("ZEN VB requires the reference recording splits")
        mode = cfg.dataset.get("reward_protocol", "change_aligned")
        if task == "running_speed" and mode != "change_aligned":
            raise ValueError("VB running_speed requires the change-aligned domain")
        duration = .7 if mode == "filtered_0.7s" else .8
        if float(cfg.dataset.get("context_window", .8)) != duration:
            raise ValueError(f"VB {mode} {task} window must be {duration} seconds")
        if cfg.dataset.get("recording_ids") is not None or cfg.dataset.get("exclude_blocks"):
            raise ValueError("ZEN VB uses all reference recordings and active change windows")
        if cfg.unit_encoder.get("dataset_id") != "allen_visual_behavior":
            raise ValueError("ZEN VB requires VB embedding rows")
        if task == "running_speed":
            from src.decoding.vb_protocol import running_speed_manifest
            protocol = running_speed_manifest(cfg.data_root, cfg.dataset.dirname)
        else:
            protocol = vb_split_manifest(cfg.data_root, cfg.dataset.dirname, reward_protocol=mode)
        if cfg.unit_encoder.get("embs_path") is not None:
            from src.decoding.vb_protocol import audit_paper_embedding_cache
            protocol["embedding_extraction"] = audit_paper_embedding_cache(
                cfg.unit_encoder.embs_path, protocol["recording_ids"], cfg.artifact_root)
        else:
            from src.artifacts.store import ArtifactStore
            manifest = ArtifactStore(cfg.artifact_root).read("collections", cfg.unit_encoder.collection_id)
            sampling = manifest["recipe"].get("sampling", {}).get("protocol", {})
            filtered = mode == "filtered_0.7s"
            name = "zen_vbn_reward_0.7s_pretest_v1" if filtered else "zen_vbn_reward_change_aligned_pretest_v1"
            if (sampling.get("name") != name
                    or sampling.get("reward_window") != ([-.45, .25] if filtered else [0., .8])
                    or sampling.get("guard_seconds") != 20.0
                    or sampling.get("window_seconds") != 20.0
                    or sampling.get("step_seconds") != 10.0):
                raise ValueError("VB reward requires the audited pre-test embedding collection for its trial protocol")
            sessions = {s["session_id"]: s for s in sampling["sessions"]}
            for split, records in protocol["recordings"].items():
                for rid, record in records.items():
                    source = sessions.get(rid, {})
                    if (source.get("decoder_split") != split or source.get("trial_metadata_sha256")
                            != record["trial_metadata_sha256"]):
                        raise ValueError(f"Embedding and decoder reward protocol differ for {rid}")
                    if split == "test":
                        from src.decoding.vb_protocol import reward_metadata
                        first = float(reward_metadata(Path(cfg.data_root) / cfg.dataset.dirname / f"{rid}.h5",
                                                      "test", mode)["starts"][0])
                        last = source.get("last_embedding_end", float("inf"))
                        if not first - last >= 20.0 - 1e-7:
                            raise ValueError(f"Embedding contexts violate the held-out guard for {rid}")
        return protocol
    raise ValueError(f"Unsupported ZEN dataset protocol: {target}")
