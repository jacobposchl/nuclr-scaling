"""Reference ZEN VB reward splits and metadata checks; no spike reads here.

Recording/target audits run inside the decoder's compute step. This module does
not allocate resources, select embeddings, or start training.
"""

import hashlib
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
VB_SOURCE = PROJECT / "src/datasets/allen_vb_benchmark"
REFERENCE = PROJECT / "configs/references/zen_vb_reward.json"
SPLIT_FILES = {"train": "pretrain_train_ids.txt", "val": "pretrain_val_ids.txt",
               "test": "eval_ids.txt"}


def recording_splits():
    reference = json.loads(REFERENCE.read_text())
    splits, hashes = {}, {}
    for split, name in SPLIT_FILES.items():
        raw = (VB_SOURCE / name).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != reference["source_files_sha256"][f"src/datasets/allen_vb_benchmark/{name}"]:
            raise ValueError(f"VB {split} recordings changed from the reference ZEN split")
        splits[split] = raw.decode().split()
        hashes[name] = digest
        if (len(splits[split]) != reference["recipe"]["recording_counts"][split]
                or len(set(splits[split])) != len(splits[split])):
            raise ValueError(f"Unexpected/duplicate VB {split} recordings")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if set(splits[a]) & set(splits[b]):
            raise ValueError(f"Overlapping VB {a}/{b} recordings")
    return splits, hashes


def reward_metadata(path, split):
    """Independently describe reference change windows using small HDF5 fields."""
    import h5py
    import numpy as np

    if split not in SPLIT_FILES:
        raise ValueError(f"Unknown VB split: {split}")
    path = Path(path)
    with h5py.File(path, "r") as handle:
        def text(value):
            return value.decode() if isinstance(value, bytes) else str(value)

        session = text(handle["session"].attrs["id"])
        subject = text(handle["subject"].attrs["id"])
        if session != path.stem or not subject or subject.lower() in {"none", "nan"}:
            raise ValueError(f"Invalid VB recording/animal identity: {path}")
        changes = handle["behavior/trials/change_time"][:]
        rewards = handle["behavior/trials/reward_time"][:]
        active_start = handle["intervals/blocks/active/start"][:]
        active_end = handle["intervals/blocks/active/end"][:]
        units = len(handle["units/id"])
    if changes.shape != rewards.shape or changes.ndim != 1:
        raise ValueError(f"Misaligned VB trial fields: {session}")
    if (active_start.shape != active_end.shape or not len(active_start)
            or not np.isfinite(active_start).all() or not np.isfinite(active_end).all()
            or np.any(active_end <= active_start)):
        raise ValueError(f"Invalid VB active blocks: {session}")
    eligible = np.isfinite(changes)
    contained = np.zeros(len(changes), dtype=bool)
    intersecting = np.zeros(len(changes), dtype=bool)
    for start, end in zip(active_start, active_end):
        contained |= (changes >= start) & (changes + .8 <= end)
        intersecting |= (changes < end) & (changes + .8 > start)
    if np.any(eligible & intersecting & ~contained):
        raise ValueError(f"VB change window crosses an active-block boundary: {session}")
    starts = changes[eligible & contained].astype(np.float64)
    labels = np.isfinite(rewards[eligible & contained])
    if np.any(np.diff(starts) < .8):
        raise ValueError(f"Overlapping/unsorted VB reward windows: {session}")
    all_windows = len(starts)
    if split == "test":
        n_test = int(.4 * all_windows)
        if n_test == 0:
            raise ValueError(f"No held-out VB reward trials: {session}")
        starts, labels = starts[-n_test:], labels[-n_test:]
    if not len(starts) or not units:
        raise ValueError(f"Empty VB reward recording: {session}")
    digest = hashlib.sha256()
    for values in (changes, rewards, active_start, active_end):
        digest.update(np.asarray(values, dtype="<f8").tobytes())
    return {"session": session, "subject": subject, "starts": starts, "labels": labels,
            "all_windows": all_windows, "source_units": units,
            "trial_metadata_sha256": digest.hexdigest()}


def split_manifest(data_root, dirname):
    """Verify fixed recording splits and animal separation against actual files."""
    splits, hashes = recording_splits()
    folder = (Path(data_root).expanduser() / dirname).resolve(strict=True)
    records, subjects, counts = {}, {}, {}
    for split, rids in splits.items():
        records[split], animals = {}, set()
        counts[split] = {"windows": 0, "rewarded": 0, "unrewarded": 0}
        for rid in rids:
            path = folder / f"{rid}.h5"
            metadata = reward_metadata(path, split)
            animals.add(metadata["subject"])
            windows, rewarded = len(metadata["starts"]), int(metadata["labels"].sum())
            counts[split]["windows"] += windows
            counts[split]["rewarded"] += rewarded
            counts[split]["unrewarded"] += windows - rewarded
            stat = path.stat()
            records[split][rid] = {
                "subject": metadata["subject"], "windows": windows, "rewarded": rewarded,
                "source_units": metadata["source_units"],
                "trial_metadata_sha256": metadata["trial_metadata_sha256"],
                "file_size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            }
        subjects[split] = sorted(animals)
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if set(subjects[a]) & set(subjects[b]):
            raise ValueError(f"Overlapping VB {a}/{b} animals")
    return {
        "dataset_id": "allen_visual_behavior", "task": "reward",
        "split_sha256": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
        "split_files_sha256": hashes, "recording_ids": splits, "subjects": subjects,
        "recording_counts": {split: len(rids) for split, rids in splits.items()},
        "subject_counts": {split: len(ids) for split, ids in subjects.items()},
        "data_root": str(Path(data_root).expanduser().resolve()), "dirname": dirname,
        "data_schema": "allen_vb_change_aligned", "context_window_seconds": .8,
        "evaluation_domain": "final_floor_40_percent_of_active_finite_change_trials",
        "training_domain": "all_active_finite_change_trials_in_training_recordings",
        "validation_domain": "all_active_finite_change_trials_in_validation_recordings",
        "reward_label": "finite_trial_reward_time", "query_offset_seconds": .4,
        "population": "all_source_retained_regions; drop qc_neural FAIL if field exists",
        "counts_before_context_and_inactive_unit_rejection": counts,
        "recordings": records,
        "dataset_implementation_sha256": hashlib.sha256(
            (VB_SOURCE / "allen_vb_benchmark.py").read_bytes()).hexdigest(),
        "reference_sha256": hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),
        "decoder_selection": "mean validation recording metric; never test-selected",
        "encoder_exposure": "record separately for each embedding source",
    }


def audit_dataset_targets(dataset, data_root, dirname):
    """Check every sampling interval and representative sliced labels per recording.

    Labels are checked at first/last windows and the first example of each class.
    This reads trial metadata only; spike tensors are left lazy.
    """
    import numpy as np
    from torch_brain.batching import collate

    report = {"recordings": 0, "windows": 0, "target_checks": 0}
    intervals = dataset.get_sampling_intervals()
    for rid in dataset.recording_ids:
        metadata = reward_metadata(Path(data_root) / dirname / f"{rid}.h5", dataset.split)
        actual = intervals[rid]
        np.testing.assert_allclose(actual.start, metadata["starts"], rtol=0, atol=1e-8)
        np.testing.assert_allclose(actual.end, metadata["starts"] + .8, rtol=0, atol=1e-8)
        indices = {0, len(actual) - 1}
        for label in (False, True):
            matches = np.flatnonzero(metadata["labels"] == label)
            if len(matches):
                indices.add(int(matches[0]))
        recording = dataset.get_recording(rid)
        for index in sorted(indices):
            target = collate([dataset.get_target(recording.slice(actual.start[index], actual.end[index]))])
            values = target["values"].reshape(-1)
            if len(values) != 1 or float(values[0]) != float(metadata["labels"][index]):
                raise ValueError(f"VB reward target alignment mismatch: {rid}, window {index}")
            np.testing.assert_allclose(target["ts"], [.4], rtol=0, atol=1e-6)
            report["target_checks"] += 1
        report["recordings"] += 1
        report["windows"] += len(actual)
    return report
