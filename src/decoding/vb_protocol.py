"""Reference ZEN VB behavior splits and metadata checks; no spike reads here.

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


def audit_paper_embedding_cache(path, splits, artifact_root):
    """Validate the paper cache without claiming identical extraction timestamps."""
    import torch
    from src.artifacts.lifecycle import resolve_path
    from src.artifacts.store import file_digest

    path = resolve_path(path, root=artifact_root).resolve(strict=True)
    cache = torch.load(path, map_location="cpu", weights_only=False)
    metadata = cache.get("meta", {})
    expected = {"dataset": "AllenVisualBehaviorBenchmark", "guard": 20.0,
                "window_length": 20.0, "step": 10.0,
                "domains": "active block, cut before the test block in eval recordings"}
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError("Paper VB cache extraction metadata differs from the expected protocol")
    all_ids = set()
    for prefix, recordings in (("train", splits["train"] + splits["val"]),
                               ("eval", splits["test"])):
        ids = [str(uid) for uid in cache[f"{prefix}_uids"]]
        values = cache[f"{prefix}_embs"]
        if len(ids) != len(set(ids)) or all_ids.intersection(ids):
            raise ValueError("Duplicate neuron IDs in paper VB cache")
        if {uid.split("/")[0] for uid in ids} != set(recordings):
            raise ValueError(f"Paper VB cache {prefix} recording split differs from the decoder")
        if values.shape != (len(ids), 256) or not torch.isfinite(values).all():
            raise ValueError("Invalid or nonfinite paper VB cache embeddings")
        all_ids.update(ids)
    return {"kind": "paper_cache", "sha256": file_digest(path), "metadata": metadata,
            "exact_extraction_timestamps_verified": False,
            "limitation": "Cache records the broad extraction protocol, but no per-session "
                          "windows or trial-metadata hashes; exact decoder-domain agreement is unverified."}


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


def reward_metadata(path, split, reward_protocol="change_aligned"):
    """Independently describe reference change windows using small HDF5 fields."""
    import h5py
    import numpy as np

    if split not in SPLIT_FILES:
        raise ValueError(f"Unknown VB split: {split}")
    path = Path(path)
    if reward_protocol == "filtered_0.7s":
        from src.artifacts.zen_vb_extraction import reward_trials
        audited = reward_trials(path)
        with h5py.File(path, "r") as handle:
            group = handle["intervals/benchmark/reward/" + ("test" if split == "test" else "all")]
            return {"session": audited["session_id"], "subject": audited["subject_id"],
                    "starts": group["start"][:], "labels": group["target"][:].astype(bool),
                    "all_windows": audited["all_trials"], "source_units": audited["units"],
                    "trial_metadata_sha256": audited["trial_metadata_sha256"]}
    if reward_protocol != "change_aligned":
        raise ValueError(f"Unknown reward protocol: {reward_protocol}")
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


def split_manifest(data_root, dirname, reward_protocol="change_aligned"):
    """Verify fixed recording splits and animal separation against actual files."""
    splits, hashes = recording_splits()
    folder = (Path(data_root).expanduser() / dirname).resolve(strict=True)
    records, subjects, counts = {}, {}, {}
    for split, rids in splits.items():
        records[split], animals = {}, set()
        counts[split] = {"windows": 0, "rewarded": 0, "unrewarded": 0}
        for rid in rids:
            path = folder / f"{rid}.h5"
            metadata = reward_metadata(path, split, reward_protocol)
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
    filtered = reward_protocol == "filtered_0.7s"
    return {
        "dataset_id": "allen_visual_behavior", "task": "reward",
        "split_sha256": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
        "split_files_sha256": hashes, "recording_ids": splits, "subjects": subjects,
        "recording_counts": {split: len(rids) for split, rids in splits.items()},
        "subject_counts": {split: len(ids) for split, ids in subjects.items()},
        "data_root": str(Path(data_root).expanduser().resolve()), "dirname": dirname,
        "data_schema": "allen_vb_filtered_reward_0.7s" if filtered else "allen_vb_change_aligned",
        "context_window_seconds": .7 if filtered else .8,
        "evaluation_domain": "stored_filtered_reward_test_40_percent" if filtered else "final_floor_40_percent_of_active_finite_change_trials",
        "training_domain": "all_filtered_reward_trials_in_training_recordings" if filtered else "all_active_finite_change_trials_in_training_recordings",
        "validation_domain": "all_filtered_reward_trials_in_validation_recordings" if filtered else "all_active_finite_change_trials_in_validation_recordings",
        "reward_label": "hit" if filtered else "finite_trial_reward_time",
        "query_offset_seconds": .45 if filtered else .4,
        "population": "all_source_retained_regions; drop qc_neural FAIL if field exists",
        "counts_before_context_and_inactive_unit_rejection": counts,
        "recordings": records,
        "dataset_implementation_sha256": hashlib.sha256(
            (VB_SOURCE / "allen_vb_benchmark.py").read_bytes()).hexdigest(),
        "reference_sha256": hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),
        "decoder_selection": "mean validation recording metric; never test-selected",
        "encoder_exposure": "record separately for each embedding source",
    }


def running_speed_manifest(data_root, dirname):
    """Reuse the exact VB change windows, with continuous targets at native timestamps."""
    manifest = split_manifest(data_root, dirname, reward_protocol="change_aligned")
    del manifest["reward_label"], manifest["query_offset_seconds"]
    for counts in manifest["counts_before_context_and_inactive_unit_rejection"].values():
        del counts["rewarded"], counts["unrewarded"]
    for group in manifest["recordings"].values():
        for record in group.values():
            del record["rewarded"]
    manifest.update(
        task="running_speed", target="behavior.running_speed.speed",
        query_timestamps="behavior.running_speed.timestamps", loss="mse",
        normalization="per recording z-score over all pretrain windows or first floor(40%) of eval windows",
        decoder_selection="mean validation recording R2; never test-selected",
    )
    return manifest


def audit_speed_targets(dataset, data_root, dirname):
    """Check trial membership, evaluation calibration and sliced continuous queries."""
    import numpy as np
    from torch_brain.batching import collate

    if dataset.task != "running_speed" or dataset.loss_name != "mse" or dataset.metric_names[0] != "r2":
        raise ValueError("Expected running-speed regression selected by R2")
    report = dict(recordings=0, windows=0, target_checks=0)
    intervals = dataset.get_sampling_intervals()
    for rid in dataset.recording_ids:
        path = Path(data_root) / dirname / f"{rid}.h5"
        starts = reward_metadata(path, "train")["starts"]
        n = int(.4 * len(starts))
        if dataset.split == "test" and not n:
            raise ValueError(f"No held-out trials for {rid}")
        expected = starts[-n:] if dataset.split == "test" else starts
        actual = intervals[rid]
        np.testing.assert_allclose(actual.start, expected, rtol=0, atol=1e-8)
        np.testing.assert_allclose(actual.end, expected + .8, rtol=0, atol=1e-8)
        rec = dataset.get_recording(rid)
        mean, std = dataset.normalization_coeffs[rid]
        if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
            raise ValueError(f"Invalid running-speed normalization in {rid}")
        if dataset.split == "test":
            calibration = np.concatenate([rec.slice(s, s + .8).behavior.running_speed.speed
                                          for s in starts[:n]])
            np.testing.assert_allclose([mean, std], [calibration.mean(), calibration.std()], rtol=1e-5)
        for index in (0, len(expected) - 1):
            window = rec.slice(actual.start[index], actual.end[index])
            speed = window.behavior.running_speed
            target = collate([dataset.get_target(window)])
            values, times = np.asarray(target["values"]), np.asarray(target["ts"])
            if (times.ndim != 1 or not len(times) or values.shape != (len(times), 1)
                    or not np.isfinite(values).all() or not np.isfinite(times).all()
                    or times.min() < -1e-6 or times.max() > .8 + 1e-6):
                raise ValueError(f"Invalid running-speed queries for {rid} window {index}")
            np.testing.assert_allclose(times, speed.timestamps, atol=1e-6)
            np.testing.assert_allclose(values[:, 0], (speed.speed - mean) / std, atol=1e-6)
            report["target_checks"] += 1
        report["recordings"] += 1
        report["windows"] += len(actual)
    return report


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
        mode = dataset.reward_protocol
        duration, query = (.7, .45) if mode == "filtered_0.7s" else (.8, .4)
        metadata = reward_metadata(Path(data_root) / dirname / f"{rid}.h5", dataset.split, mode)
        actual = intervals[rid]
        np.testing.assert_allclose(actual.start, metadata["starts"], rtol=0, atol=1e-8)
        np.testing.assert_allclose(actual.end, metadata["starts"] + duration, rtol=0, atol=1e-8)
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
            np.testing.assert_allclose(target["ts"], [query], rtol=0, atol=1e-6)
            report["target_checks"] += 1
        report["recordings"] += 1
        report["windows"] += len(actual)
    return report
