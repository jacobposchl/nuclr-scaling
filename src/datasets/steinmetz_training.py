"""Training-only Steinmetz probe selection and read-only spike cache."""

import json
from pathlib import Path

import h5py
import numpy as np

from src.artifacts.store import file_digest
from src.datasets.allen_sessions import windows


DATASET = "steinmetz_2019_probes"
TRAIN_MICE = {"lederberg", "moniz", "muller", "radnitz", "richards", "tatum", "theiler"}
TEST_MICE = {"cori", "forssmann", "hench"}


def pretraining_split(records, test_mice, manifest_sha256):
    """Keep the held-out probes out of even the training loader's metadata scan."""
    if set(test_mice) != TEST_MICE:
        raise ValueError("Wrong published Steinmetz held-out mice")
    probes, sessions, mice = [], set(), set()
    for record in records:
        session = record["session"]
        mouse = session.split("_")[0]
        if mouse in TEST_MICE:
            continue
        if mouse not in TRAIN_MICE or session in sessions:
            raise ValueError(f"Unexpected recording: {session}")
        sessions.add(session)
        mice.add(mouse)
        for i, filename in enumerate(record["probe_files"]):
            if filename != f"{session}_p{i}.h5":
                raise ValueError(f"Unexpected probe file: {filename}")
            probes.append(Path(filename).stem)
    if mice != TRAIN_MICE or len(sessions) != 28 or len(set(probes)) != 63:
        raise ValueError("Expected 28 sessions and 63 distinct training probes in seven mice")
    return dict(schema_version=1, manifest_sha256=manifest_sha256,
                train_mice=sorted(mice), test_mice=sorted(TEST_MICE),
                partitions={"pretrain": [dict(dataset_id=DATASET, sessions=sorted(probes))],
                            "eval": []})


def inventory(registry, split):
    """Compute the sampler size on complete intervals, never across a gap."""
    root = registry.root
    manifest = root / "manifest.json"
    if file_digest(manifest) != split["manifest_sha256"]:
        raise ValueError("Unexpected Steinmetz release")
    hashes = {key.replace("\\", "/"): value
              for key, value in json.loads(manifest.read_text())["sha256"].items()}
    units = pairs = chunks = short = 0
    for probe in split["partitions"]["pretrain"][0]["sessions"]:
        path = registry.path(DATASET, probe)
        if file_digest(path) != hashes[path.relative_to(root).as_posix()]:
            raise ValueError(f"Incorrect training HDF5: {probe}")
        desc = registry.describe(DATASET, probe)
        if desc["subject_id"] != probe.split("_")[0] or desc["subject_id"] not in TRAIN_MICE:
            raise ValueError(f"Unexpected training mouse: {probe}")
        rows = desc["rows"]
        if len(rows) < 2 or len({r["probe_id"] for r in rows}) != 1:
            raise ValueError(f"Invalid population: {probe}")
        bounds = list(windows(desc["intervals"], 20., 20.))
        if not bounds:
            raise ValueError(f"No valid 20-second window: {probe}")
        units += len(rows)
        pairs += len(bounds)
        chunks += len(desc["intervals"])
        short += sum(float(b - a) < 20 for a, b in desc["intervals"])
    if units != 33164:
        raise ValueError(f"Unexpected Steinmetz training population: {units}")
    return dict(units=units, pairs_per_epoch=pairs, intervals=chunks, short_intervals=short)


def preload(dataset, budget=12 * 2**30):
    """Read the training arrays once before loader workers fork. Preserve the disk dtype."""
    used = events = verified = 0
    for name, probe, desc in dataset._recordings.values():
        if name != DATASET or desc["subject_id"] not in TRAIN_MICE:
            raise ValueError(f"Unexpected pretraining record: {probe}")
        first = next(windows(desc["intervals"], 20., 20.))
        expected = dataset.registry.window(name, probe, *first, desc)
        with h5py.File(dataset.registry.path(name, probe), "r") as source:
            ts, idx = source["spikes/timestamps"], source["spikes/unit_index"]
            if ts.shape != (desc["num_spikes"],) or idx.shape != ts.shape or idx.dtype.kind not in "iu":
                raise ValueError(f"Unexpected spike arrays: {probe}")
            used += ts.nbytes + idx.nbytes
            if used > budget:
                raise MemoryError("Steinmetz spike cache exceeds budget")
            times, ids = ts[:], idx[:]
        if (not np.isfinite(times).all() or (times[1:] < times[:-1]).any()
                or ids.min() < 0 or ids.max() >= desc["source_unit_count"]):
            raise ValueError(f"Invalid timestamps or unit indices: {probe}")
        times.flags.writeable = ids.flags.writeable = False
        desc["_spike_cache"] = (times, ids)
        actual = dataset.registry.window(name, probe, *first, desc)
        np.testing.assert_array_equal(actual.spikes.timestamps, expected.spikes.timestamps)
        np.testing.assert_array_equal(actual.spikes.unit_index, expected.spikes.unit_index)
        events += len(times)
        verified += 1
    return dict(bytes=used, events=events, verified_windows=verified)
