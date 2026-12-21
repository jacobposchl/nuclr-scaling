"""Read-only check of VC source timestamps, unit counts and saved joint means."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from scripts.allen_stimulus_cosine import PARENT, SHARED
from scripts.audit_allen_embedding_domains import REGISTRY
from src.artifacts.store import ArtifactStore, file_digest, write_json
from src.datasets.allen_sessions import AllenRegistry, lower_bound

DATASET = "allen_visual_coding"


def inspect_source(f, bounds):
    ts, idx = f["spikes/timestamps"], f["spikes/unit_index"]
    counts = f["units/count"][:].astype(np.int64)
    offsets = f["spikes/timestamp_indices_1s"][:]
    start = float(f["spikes/domain/start"][0])
    end = float(f["spikes/domain/end"][-1])
    assert len(ts) == len(idx)
    bins = np.zeros(len(counts), dtype=np.int64)
    nonzero = in_range = nonfinite = drops = 0
    previous = low = np.inf
    high = -np.inf
    for i in range(0, len(ts), 1000000):
        x, u = ts[i:i+1000000], idx[i:i+1000000]
        bins += np.bincount(u.astype(np.int64), minlength=len(bins))
        nonzero += int(np.count_nonzero(x))
        in_range += int(np.count_nonzero((x >= start) & (x <= end)))
        nonfinite += int(np.count_nonzero(~np.isfinite(x)))
        drops += int((i > 0 and previous > x[0])) + int(np.count_nonzero(np.diff(x) < 0))
        low, high, previous = min(low, x.min()), max(high, x.max()), x[-1]
    limits = {t: lower_bound(ts, t) for pair in bounds for t in pair}
    windows = [limits[b] - limits[a] for a, b in bounds]
    return dict(rows=len(ts), nonzero=nonzero, nonfinite=nonfinite, decreases=drops,
                range_seconds=[float(low), float(high)], domain_seconds=[start, end],
                in_domain=in_range, windows=len(windows), first_start=bounds[0][0],
                nonempty_windows=int(np.count_nonzero(windows)), events_in_windows=sum(windows),
                unit_index_active=int(np.count_nonzero(bins)),
                unit_counts_total=int(counts.sum()), counts_agree=bool(np.array_equal(bins, counts)),
                time_index_endpoints=[int(offsets[0]), int(offsets[-1])],
                index_monotone=bool(np.all(offsets[1:] >= offsets[:-1])),
                index_nonempty_seconds=int(np.count_nonzero(np.diff(offsets)>0)))


def inspect_session(sid, store, manifest, registry):
    root = store.path("analyses", PARENT)
    h5 = root / f"VC-{sid}.h5"
    meta = h5.with_suffix(".json")
    for p in (h5, meta):
        if file_digest(p) != manifest["files"][p.name]:
            raise ValueError(f"Changed extraction file {p}")
    info = json.loads(meta.read_text())
    recipe = manifest["recipe"]
    saved = next(row for dataset in recipe["sources"] if dataset["dataset_id"] == DATASET
                 for row in dataset["files"] if str(row["session_id"]) == sid)
    actual = registry.fingerprint(DATASET, [sid])["files"][0]
    if actual != saved:
        raise ValueError("Source path, size or modification time changed since extraction")
    desc = registry.describe(DATASET, sid)
    assert [r["unit_uid"] for r in desc["rows"]] == [r["unit_uid"] for r in info["units"]]
    with h5py.File(registry.path(DATASET, sid), "r") as f:
        report = inspect_source(f, info["grid"])
    rate = np.asarray([u["firing_rate_hz"] for u in info["units"]])
    n = len(rate)
    report.update(units=n, positive_saved_rates=int(np.count_nonzero(rate>0)),
                  saved_rate_hz=[float(rate.min()), float(rate.max())])
    checks = {}
    for name in SHARED:
        positions = [i for i, label in enumerate(info["labels"]) if label == name]
        win = info["grid"][positions[0]]
        sample = registry.window(DATASET, sid, *win, description=desc)
        checks[name] = dict(windows=len(positions), first_window=win,
                            first_window_spikes=len(sample.spikes.timestamps))
    with h5py.File(h5, "r") as f:
        group = f["joint10"]
        blocks = {key: val[:] for key, val in group.items()}
        assert all(a.shape == (n, 256) and np.isfinite(a).all() for a in blocks.values())
        for key in SHARED:
            assert checks[key]["windows"] == group[key].attrs["windows"]
        report["shared"] = checks
        report["unique_vectors_per_block"] = {key: len(np.unique(x, axis=0)) for key, x in blocks.items()}
        report["unique_vectors_across_all_blocks"] = len(np.unique(np.concatenate(list(blocks.values())), axis=0))
        report["shared_repeats"] = int(np.all(np.stack([blocks[k] == blocks[SHARED[0]]
                                                        for k in SHARED]), axis=(0, 2)).sum())
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sessions", nargs="+", required=True)
    args = p.parse_args()
    store = ArtifactStore(args.store)
    meta = store.read("analyses", PARENT, verify=False)
    if file_digest(REGISTRY) != meta["recipe"]["registry"]:
        raise ValueError("Extraction registry changed")
    registry = AllenRegistry(REGISTRY)
    reports = {}
    for sid in args.sessions:
        if not sid.isdigit():
            raise ValueError("Expected numeric VC session ID")
        reports[sid] = inspect_session(sid, store, meta, registry)
        print(sid, json.dumps(reports[sid]), flush=True)
    args.output.mkdir(exist_ok=True, parents=True)
    path = args.output / "timing.json"
    write_json(path, dict(parent=PARENT, script=file_digest(__file__), sessions=reports))
    inputs = [dict(collectionId=PARENT, versionId=PARENT)]
    outputs = [dict(versionId=file_digest(path), path=path.name, kind="analysis")]
    try:
        from eden_compute.manifest import write_manifest
    except ImportError:
        write_json(args.output / "eden-artifacts.json", dict(inputs=inputs, outputs=outputs))
    else:
        write_manifest(inputs=inputs, outputs=outputs, output_dir=args.output)


if __name__ == "__main__":
    main()
