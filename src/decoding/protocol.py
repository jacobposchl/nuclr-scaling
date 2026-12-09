"""Fixed ZEN IBL split audit and explicit IBL/VB protocol dispatch."""

import ast
import csv
import hashlib
from pathlib import Path


SPLIT_SHA256 = "c528f239aa4bb9b381069c7247559c81aa49c731b4f71805e30f2c6ba06534db"
IBL_SOURCE = Path(__file__).resolve().parents[1] / "datasets" / "ibl_benchmark"


def recording_splits():
    path = IBL_SOURCE / "zs_behavior_rid_split.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != SPLIT_SHA256:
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
    if target == "src.datasets.ibl_benchmark.IBLBrainWideBench2026":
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
        if cfg.dataset.get("task") != "reward":
            raise ValueError("The ZEN VB port currently supports reward only")
        if cfg.dataset.get("split_pretrain_across_trials", False):
            raise ValueError("ZEN VB requires the reference recording splits")
        if float(cfg.dataset.get("context_window", .8)) != .8:
            raise ValueError("The reference VB reward window is 0.8 seconds")
        if cfg.dataset.get("recording_ids") is not None or cfg.dataset.get("exclude_blocks"):
            raise ValueError("ZEN VB uses all reference recordings and active change windows")
        if cfg.unit_encoder.get("dataset_id") != "allen_visual_behavior":
            raise ValueError("ZEN VB requires VB embedding rows")
        return vb_split_manifest(cfg.data_root, cfg.dataset.dirname)
    raise ValueError(f"Unsupported ZEN dataset protocol: {target}")
