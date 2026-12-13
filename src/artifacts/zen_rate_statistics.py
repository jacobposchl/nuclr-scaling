"""Compact rate features from exactly the existing ZEN extraction windows."""

from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import shutil

import h5py
import numpy as np

from src.datasets.allen_sessions import lower_bound, text
from .store import file_digest, implementation_stamp, write_json
from .zen_region_components import split_indices


FEATURES = ["mean_rate_hz", "window_rate_std_hz", "fano_1s", "silent_fraction_1s", "lag1_correlation_1s"]
MISSING_COLUMNS = [2, 4]


def rate_statistics(timestamps, bounds):
    """Weight overlapping 20-second windows equally, as in the NuCLR unit means."""
    timestamps, bounds = np.asarray(timestamps), np.asarray(bounds, dtype=float)
    if (bounds.ndim != 2 or bounds.shape[1] != 2 or not len(bounds)
            or not np.isfinite(bounds).all() or not np.allclose(bounds[:, 1] - bounds[:, 0], 20., rtol=0, atol=1e-7)
            or np.any(np.diff(bounds[:, 0]) < 0)):
        raise ValueError("Expected ordered 20-second extraction windows")
    if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) < 0):
        raise ValueError("Spike timestamps must be finite and sorted")
    edges = bounds[:, :1] + np.arange(21)
    edges[:, -1] = bounds[:, 1]
    counts = np.diff(np.searchsorted(timestamps, edges, side="left"), axis=1)
    mean = counts.mean()
    left, right = counts[:, :-1].ravel().astype(float), counts[:, 1:].ravel().astype(float)
    left -= left.mean()
    right -= right.mean()
    norm = np.sqrt((left @ left) * (right @ right))
    return np.array([mean, (counts.sum(axis=1) / 20.).std(),
                     counts.var() / mean if mean > 0 else np.nan,
                     np.mean(counts == 0), (left @ right) / norm if norm > 0 else np.nan])


def fit_rate_transform(raw, train_indices):
    """Fit log transforms, median imputation and scaling on training neurons only."""
    train = np.asarray(raw, dtype=float)[train_indices].copy()
    if not len(train) or train.shape[1] != len(FEATURES):
        raise ValueError("Missing training rate statistics")
    if np.any(train[:, :3] < 0):
        raise ValueError("Rates, variability and Fano factors cannot be negative")
    train[:, :3] = np.log1p(train[:, :3])
    medians = np.array([np.median(column[np.isfinite(column)]) if np.isfinite(column).any() else 0.
                        for column in train.T])
    train = np.where(np.isfinite(train), train, medians)
    scale = train.std(axis=0)
    scale[scale < 1e-12] = 1.
    return dict(features=FEATURES, log1p_columns=[0, 1, 2], missing_indicator_columns=MISSING_COLUMNS,
                median=medians.tolist(), mean=train.mean(axis=0).tolist(), scale=scale.tolist(),
                training_neurons=len(train))


def transform_rates(raw, fitted):
    values = np.array(raw, dtype=float, copy=True)
    if (values.ndim != 2 or values.shape[1] != len(FEATURES) or np.isinf(values).any()
            or not np.isfinite(values[:, [0, 1, 3]]).all() or np.any(values[:, :3] < 0)):
        raise ValueError("Invalid rate statistics")
    missing = ~np.isfinite(values[:, MISSING_COLUMNS])
    values[:, :3] = np.log1p(values[:, :3])
    values = np.where(np.isfinite(values), values, fitted["median"])
    values = (values - fitted["mean"]) / fitted["scale"]
    return np.column_stack((values, missing)).astype(np.float32)


def extract_session(task):
    source_folder, session, data_folder, expected = task
    shard = Path(source_folder) / session["shard"]
    rows = json.loads((shard / "units.json").read_text())
    windows = json.loads((shard / "windows.json").read_text())
    bounds = np.array([[window["start"], window["end"]] for window in windows])
    if (len(bounds) != expected["embedding_windows"]
            or not np.isclose(bounds[-1, 1], expected["last_embedding_end"], rtol=0, atol=1e-7)):
        raise ValueError("Extraction windows differ from the audited protocol")
    if expected["decoder_split"] == "test" and expected["first_test_start"] - bounds[:, 1].max() < 20. - 1e-7:
        raise ValueError("Rate features would access held-out decoding windows")
    path = Path(data_folder) / f"{session['session_id']}.h5"
    before = path.stat()
    with h5py.File(path) as handle:
        ids = [text(value) for value in handle["units/id"][:]]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate source neuron IDs")
        lookup = {uid: index for index, uid in enumerate(ids)}
        a, b = lower_bound(handle["spikes/timestamps"], bounds[0, 0]), lower_bound(handle["spikes/timestamps"], bounds[-1, 1])
        timestamps = handle["spikes/timestamps"][a:b]
        units = handle["spikes/unit_index"][a:b]
    consumed = hashlib.sha256(timestamps.tobytes())
    consumed.update(units.tobytes())
    if not len(timestamps) or units.min() < 0 or units.max() >= len(ids):
        raise ValueError("Invalid source spike/unit arrays")
    order = np.argsort(units, kind="stable")
    timestamps = timestamps[order]
    offsets = np.r_[0, np.cumsum(np.bincount(units, minlength=len(ids)))]
    values = []
    for row in rows:
        index = lookup[row["unit_id"]]
        values.append(rate_statistics(timestamps[offsets[index]:offsets[index + 1]], bounds))
    values = np.asarray(values)
    np.testing.assert_allclose(values[:, 0], [row["firing_rate_hz"] for row in rows], rtol=1e-10, atol=1e-12)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Source recording changed during extraction")
    provenance = dict(session_id=session["session_id"], source_path=str(path), source_size=before.st_size,
        source_mtime_ns=before.st_mtime_ns, consumed_spikes_sha256=consumed.hexdigest(),
        windows_sha256=file_digest(shard / "windows.json"), units_sha256=file_digest(shard / "units.json"),
        neurons=len(rows), windows=len(bounds))
    print(f"Rate statistics: {session['session_id']}, {len(rows)} neurons; mean rates verified", flush=True)
    return values, provenance


def build_rate_collection(store, baseline_results, workers=4):
    baseline = Path(baseline_results)
    embedding = json.loads((baseline / "embeddings.json").read_text())
    protocol = json.loads((baseline / "protocol.json").read_text())
    if protocol["dataset_id"] != "allen_visual_behavior" or protocol["task"] != "reward":
        raise ValueError("Expected the completed VB reward baseline")
    source_id = embedding["collection_id"]
    parent = store.read("collections", source_id)
    source = store.path("collections", source_id)
    index = json.loads((source / "index.json").read_text())
    rows = [row for session in index["sessions"]
            for row in json.loads((source / session["shard"] / "units.json").read_text())]
    splits = split_indices(rows, protocol)
    sampling = copy.deepcopy(parent["recipe"]["sampling"])
    records = {record["session_id"]: record for record in sampling["protocol"]["sessions"]}
    data_folder = Path(protocol["data_root"]) / protocol["dirname"]
    tasks = [(str(source), session, str(data_folder), records[session["session_id"]]) for session in index["sessions"]]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        extracted = list(pool.map(extract_session, tasks))
    raw = np.concatenate([values for values, _ in extracted])
    fitted = fit_rate_transform(raw, splits["train"])
    values = transform_rates(raw, fitted)
    recipe = dict(operation="zen_compact_rate_statistics_v1", sampling_reference_collection=source_id,
        features=FEATURES, windows="Equal-weight original overlapping 20s windows; 1s bins anchored at each window start",
        variability="Population standard deviation of the per-window mean firing rates",
        fano="Population variance / mean of pooled 1s counts across windows",
        silence="Fraction of pooled 1s bins with zero spikes",
        autocorrelation="Pearson correlation of adjacent 1s bins within each window; no cross-window pairs",
        undefined="Training-median imputation plus Fano/autocorrelation missing indicators",
        normalization=fitted, fit_recordings=protocol["recording_ids"]["train"],
        fit_subjects=protocol["subjects"]["train"], baseline_protocol_sha256=file_digest(baseline / "protocol.json"),
        sources=[provenance for _, provenance in extracted], implementation=implementation_stamp(),
        nuclr_values_used=False)
    with store.build("analyses", recipe, "ZEN compact rate statistics", [dict(kind="collections", id=source_id)]) as (stage, analysis_id):
        if stage is not None:
            np.savez(stage / "raw_features.npz", values=raw, unit_uid=np.array([row["unit_uid"] for row in rows]))
            write_json(stage / "normalization.json", fitted)
            write_json(stage / "decoder_protocol.json", protocol)
            write_json(stage / "summary.json", dict(neurons=len(rows), sessions=len(index["sessions"]),
                input_dimensions=values.shape[1], features=FEATURES, mean_rates_match_source=True,
                missing_by_split={split: dict(zip(FEATURES, np.isnan(raw[indices]).sum(axis=0).tolist()))
                                  for split, indices in splits.items()},
                minimum_test_gap_seconds=min(record["first_test_start"] - record["last_embedding_end"]
                    for record in records.values() if record["decoder_split"] == "test")))
    collection_recipe = dict(operation="zen_rate_feature_table_v1", statistics_analysis=analysis_id,
        sampling_reference_collection=source_id, sampling=sampling, nuclr_values_used=False,
        features=FEATURES + ["fano_missing", "autocorrelation_missing"], output="unit_mean",
        normalization=fitted, representation="standardized_fixed_rate_statistics", implementation=implementation_stamp())
    with store.build("collections", collection_recipe, "ZEN rate features without NuCLR",
                     [dict(kind="analyses", id=analysis_id), dict(kind="collections", id=source_id)]) as (stage, collection_id):
        if stage is not None:
            offset = 0
            for session in index["sessions"]:
                src, dest = source / session["shard"], stage / session["shard"]
                dest.mkdir()
                for name in ("units.json", "windows.json"):
                    shutil.copyfile(src / name, dest / name)
                end = offset + session["units"]
                with h5py.File(dest / "embeddings.h5", "w") as handle:
                    handle["unit_mean"] = values[offset:end]
                    handle["observation_count"] = np.full(session["units"], session["windows"], dtype=np.int64)
                offset = end
            write_json(stage / "index.json", dict(index, dimension=values.shape[1]))
    return dict(collection_id=collection_id, statistics_analysis=analysis_id,
                sampling_reference_collection=source_id, features=FEATURES, dimensions=values.shape[1],
                neurons=len(rows), sessions=len(index["sessions"]), nuclr_values_used=False)
