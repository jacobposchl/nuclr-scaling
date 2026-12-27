"""Build verified Steinmetz 2019 NuCLR inputs from Figshare release v2.

Run from the repository root as python -m scripts.prepare_steinmetz --root PATH.
No model fitting, visual-area pooling or unit quality selection is performed.
"""

import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import subprocess
import tempfile

import h5py
import numpy as np
import pandas as pd

from preprocess.steinmetz_2019 import archive
from preprocess.steinmetz_2019.prepare_data import prepare_session
from preprocess.steinmetz_2019.steinmetz_split_probes import split_session


SESSIONS = Path(__file__).resolve().parents[1] / "preprocess/steinmetz_2019/session_ids.txt"
UPSTREAM = "e46b3410ee019fd12a343868181c98fc8c32a578"
SESSION_DIR = "steinmetz_2019"
PROBE_DIR = "steinmetz_2019_probes"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_npy(folder, key):
    return np.load(folder / (key + ".npy"), allow_pickle=False).reshape(-1)


def check_spikes(folder, session):
    """Match event rows to upstream's sorted, half-open [0, max_time) slice."""
    times = read_npy(folder, "spikes.times").astype(np.float64, copy=False)
    indices = read_npy(folder, "spikes.clusters")
    check(len(times) == len(indices) and np.isfinite(times).all(), f"Invalid spikes {folder}")
    if np.any(times[1:] < times[:-1]):
        order = np.argsort(times)
        times, indices = times[order], indices[order]
    lo, hi = np.searchsorted(times, [0, times[-1]])
    check(np.array_equal(times[lo:hi], session["spikes/timestamps"][:]), "Spike time mismatch")
    check(np.array_equal(indices[lo:hi], session["spikes/unit_index"][:]), "Spike cluster mismatch")
    return len(times)


def verify_session(folder, path, probes, writer):
    """Check raw anatomy, spike membership, local indexing and sampling intervals."""
    peaks = read_npy(folder, "clusters.peakChannel").astype(int) - 1
    locations = pd.read_csv(folder / "channels.brainLocation.tsv", sep="\t")
    check(np.all((peaks >= 0) & (peaks < len(locations))), f"Invalid peak channel in {folder}")
    by_unit = locations.iloc[peaks]
    area = by_unit.allen_ontology.to_numpy(dtype=str)
    probe_ids = read_npy(folder, "clusters.probes").astype(int)
    check(len(probe_ids) == len(area), f"Cluster table mismatch: {folder}")
    quality = [""] * len(peaks)
    if (folder / "clusters._phy_annotation.npy").is_file():
        quality = read_npy(folder, "clusters._phy_annotation")
        check(len(quality) == len(peaks), "Quality label count mismatch")
    ids = np.array([f"{path.stem}_u{i}" for i in range(len(area))])
    probe_order = np.unique(probe_ids)
    check(len(probes) == len(probe_order), "Unexpected number of probes")
    with h5py.File(path, "r") as session:
        raw_events = check_spikes(folder, session)
        units = session["units"]
        for key, target in [("id", ids), ("brain_area", area)]:
            np.testing.assert_array_equal(units[key].asstr()[:], target)
        for key, target in [("channel", peaks), ("probe_id", probe_ids),
                            ("depths", read_npy(folder, "clusters.depths").astype(int))]:
            np.testing.assert_array_equal(units[key][:], target)
        for key in ("ccf_ap", "ccf_dv", "ccf_lr"):
            np.testing.assert_array_equal(units[key][:], by_unit[key].to_numpy())
        indices = session["spikes/unit_index"][:]
        times = session["spikes/timestamps"][:]
        check(indices.min() == 0 and indices.max() < len(ids), "Invalid unit indices")
        events = 0
        for pid, p in zip(probe_order, probes, strict=True):
            orig = np.flatnonzero(probe_ids == pid)
            selected = probe_ids[indices] == pid
            with h5py.File(p, "r") as f:
                for key in units:
                    np.testing.assert_array_equal(f["units"][key][:], units[key][:][orig])
                local = f["spikes/unit_index"][:]
                check(local.min() >= 0 and local.max() < len(orig), f"Invalid indices: {p}")
                check(np.array_equal(orig[local], indices[selected]), f"Wrong remapping: {p}")
                check(np.array_equal(f["spikes/timestamps"][:], times[selected]), f"Wrong times: {p}")
                events += len(local)
                start, end = f["domain/start"][:], f["domain/end"][:]
                check(len(start) and np.all(end > start) and np.all(start[1:] >= end[:-1]),
                      f"Invalid sampling intervals: {p}")
                np.testing.assert_array_equal(f["spikes/domain/start"][:], start)
                np.testing.assert_array_equal(f["spikes/domain/end"][:], end)
            for local_id, i in enumerate(orig):
                writer.writerow([path.stem, p.stem, local_id, ids[i], i, pid, peaks[i], area[i], quality[i]])
        check(events == len(indices), "Not all spikes assigned to probes")
    return {"session": path.stem, "units": len(ids), "raw_events": raw_events,
            "events": events, "areas": dict(Counter(area.tolist())),
            "probe_files": [p.name for p in probes]}


def build(root, raw, sessions, revision):
    final = root / "processed"
    check(not final.exists(), f"Will not overwrite {final}")
    stage = Path(tempfile.mkdtemp(dir=root, prefix=".processed-"))
    rows = []
    counts, subjects = Counter(), defaultdict(set)
    with (stage / "units.csv").open("x", newline="", encoding="utf-8") as table:
        writer = csv.writer(table)
        writer.writerow(["session", "probe", "local_unit", "unit_id", "cluster",
                         "source_probe", "channel_row", "brain_area", "phy_annotation"])
        for name in sessions:
            out = prepare_session(raw, stage / SESSION_DIR, name)
            probes = split_session(out, stage / PROBE_DIR)
            rec = verify_session(raw / name, out, probes, writer)
            rows.append(rec)
            counts.update(rec["areas"])
            for label in rec["areas"]:
                subjects[label].add(name.split("_")[0])
            print(f"Verified {len(rows)}/{len(sessions)} {name}: {rec['units']} clusters, "
                  f"{rec['events']} spikes, {len(probes)} probes", flush=True)
    check(len(set(p for rec in rows for p in rec["probe_files"])) ==
          sum(len(rec["probe_files"]) for rec in rows), "Duplicate probe filenames")
    check(len(list((stage / SESSION_DIR).glob("*.h5"))) == len(sessions), "Missing session")
    files = sorted(stage.glob("*/*.h5")) + [stage / "units.csv"]
    info = {
        "job_id": os.environ.get("EDEN_JOB_ID"), "commit": revision,
        "nuclr_commit": UPSTREAM, "source": archive.URL, "md5": archive.MD5,
        "sessions": len(rows), "mice": len({s.split("_")[0] for s in sessions}),
        "probes": sum(len(rec["probe_files"]) for rec in rows), "clusters": sum(counts.values()),
        "spikes": sum(rec["events"] for rec in rows), "quality_filter": None,
        "areas": {a: {"clusters": n, "mice": len(subjects[a])} for a, n in counts.items()},
        "records": rows, "sha256": {str(p.relative_to(stage)): archive.digest(p) for p in files},
    }
    (stage / "manifest.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
    stage.rename(final)
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    check(not (root / "processed").exists(), f"Will not overwrite {root / 'processed'}")
    sessions = SESSIONS.read_text().splitlines()
    check(len(sessions) == len(set(sessions)) == 39, "Expected 39 unique sessions")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    source = archive.fetch(root / "raw")
    raw = archive.extract(source, set(sessions))
    final = build(root, raw, sessions, revision)
    manifest = final / "manifest.json"
    info = json.loads(manifest.read_text())
    summary = {k: v for k, v in info.items() if k not in ("records", "sha256")}
    summary["manifest"] = str(manifest)
    summary["manifest_sha256"] = archive.digest(manifest)
    if output := os.environ.get("EDEN_OUTPUT_DIR"):
        (Path(output) / "steinmetz.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
