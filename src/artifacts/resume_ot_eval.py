"""Verify and adopt a stopped paired E41 extraction's complete session prefix."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import math
import os
from pathlib import Path
import re
import tempfile

import h5py
import numpy as np

from .store import ArtifactStore, canonical, file_digest


MIN_PAIRS = 161  # All VB and VC sessions in the original sorted selection.
PAYLOADS = ("embeddings.h5", "units.json", "windows.json")


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _pairs(old_plan, plan, selection, source_sha, driver_sha):
    """Compare content identities before using any ID as a path component."""
    store = ArtifactStore()
    for sha in (source_sha, driver_sha):
        _check(re.fullmatch("[0-9a-f]{64}", sha), "Invalid original code hash")
    for record in (old_plan, plan):
        entries = record["collections"]
        _check(set(record) == {"collections"} and [e["label"] for e in entries] == ["joint", "ot"]
               and len({e["checkpoint_id"] for e in entries}) == 2, "Expected paired Joint and OT plans")
        for e in entries:
            recipe = e["recipe"]
            _check(recipe["selection"] == selection and recipe["checkpoint_id"] == e["checkpoint_id"]
                   and e["collection_id"] == store.identity("collections", recipe),
                   "Invalid collection identity, checkpoint or selection")
    pairs = []
    for old, new in zip(old_plan["collections"], plan["collections"], strict=True):
        recipe = new["recipe"]
        # Only the two implementation fingerprints are allowed to change.
        expected = dict(recipe,
                        implementation=dict(recipe["implementation"], source_sha256=source_sha),
                        extra_means=dict(recipe["extra_means"], driver=driver_sha))
        _check(canonical(old) == canonical(dict(new, recipe=expected, collection_id=old["collection_id"])),
               "Extraction recipes or pinned implementation hashes differ")
        pairs.append((old["collection_id"], new["collection_id"]))
    return pairs


def _marker(folder):
    for name in (*PAYLOADS, "complete.json"):
        file = folder / name
        _check(not file.is_symlink() and file.is_file(), f"Missing or linked payload: {file}")
    marker = json.loads((folder / "complete.json").read_text())
    _check(set(marker) == {"files", "summary"} and set(marker["files"]) == set(PAYLOADS),
           f"Invalid completion marker: {folder}")
    for name in PAYLOADS:
        _check(file_digest(folder / name) == marker["files"][name], f"Checksum mismatch: {folder / name}")
    return marker


def _verify(task):
    item, name, folders, mixing = task
    first, second = map(_marker, folders)
    summary = first["summary"]
    n, count = summary["units"], summary["windows"]
    _check(type(n) is int and n >= 2 and type(count) is int and count > 0
           and summary == second["summary"] == dict(item, shard=name, units=n, windows=count)
           and all(first["files"][k] == second["files"][k] for k in ("units.json", "windows.json")),
           f"Unpaired or wrong session: {name}")
    rows = json.loads((folders[0] / "units.json").read_text())
    bounds = json.loads((folders[0] / "windows.json").read_text())
    _check(len(rows) == len({row["unit_uid"] for row in rows}) == n
           and all(row["unit_uid"] and row["subject_uid"]
                   and all(row[k] == item[k] for k in ("dataset_id", "session_id", "split"))
                   and 0 <= row["firing_rate_hz"] < math.inf for row in rows),
           f"Invalid unit identities: {name}")
    _check(len(bounds) == count and all(b["index"] == i and math.isfinite(b["start"])
           and math.isclose(b["end"] - b["start"], 20., rel_tol=0., abs_tol=1e-8)
           and (not i or b["start"] >= bounds[i-1]["end"] - 1e-8) for i, b in enumerate(bounds)),
           f"Invalid window grid: {name}")
    for folder in folders:
        with h5py.File(folder / "embeddings.h5", "r") as f:
            _check(f["unit_mean"].shape == (n, 256) and f["observation_count"].shape == (n,)
                   and np.all(f["observation_count"][:] == count), f"Invalid embedding shape/count: {folder}")
            if mixing:
                groups = f["mixing"]
                _check({"full", "gabors", "matched_spontaneous", "flashes"} <= set(groups)
                       and all(v.shape == (n, 256) and v.attrs["windows"] > 0 for v in groups.values()),
                       f"Invalid mixing means: {folder}")
    return summary


def adopt(old_root, new_root, plan, selection, original_source_sha, original_driver_sha):
    """Caller verifies the old job stopped and holds the new runner lock.

    Both roots must be distinct. Return paired summaries in extraction order.
    Leave a trailing one-sided or partial session for fresh paired extraction.
    """
    old, new = Path(old_root).resolve(strict=True), Path(new_root).resolve(strict=True)
    _check(not old.is_relative_to(new) and not new.is_relative_to(old), "Overlapping extraction roots")
    for name in ("runner.lock", "plan.json"):
        _check(not (old / name).is_symlink(), f"Linked original {name}")
    with (old / "runner.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        old_plan = json.loads((old / "plan.json").read_text())
        pairs = _pairs(old_plan, plan, selection, original_source_sha, original_driver_sha)
        sources = [old / src for src, _ in pairs]
        _check(all(p.is_dir() and not p.is_symlink() for p in sources), "Invalid source directories")
        _check(not any(os.path.lexists(new / dest) for _, dest in pairs), "Destination is not fresh")
        datasets = plan["collections"][0]["recipe"]["extra_means"]["datasets"]
        tasks = []
        for i, item in enumerate(selection):
            name = f"session-{i:05d}"
            folders = [p / name for p in sources]
            _check(not any(p.is_symlink() for p in folders), f"Linked session: {name}")
            if not all(p.is_dir() for p in folders):
                break
            tasks.append((item, name, folders, item["dataset_id"] in datasets))
        _check(len(tasks) >= MIN_PAIRS, f"Only {len(tasks)} complete paired sessions")
        with ThreadPoolExecutor(max_workers=8) as pool:
            summaries = list(pool.map(_verify, tasks))

        # No destination becomes visible before every pair passes validation.
        # The extractor treats completed directories as immutable. Never chmod
        # the links, which share inodes with the original job.
        with tempfile.TemporaryDirectory(prefix=".adopt-", dir=new) as tmp:
            for src, dest in pairs:
                stage = Path(tmp) / dest
                stage.mkdir()
                for summary in summaries:
                    shard = summary["shard"]
                    folder = stage / shard
                    folder.mkdir()
                    for file in (*PAYLOADS, "complete.json"):
                        os.link(old / src / shard / file, folder / file)
            for _, dest in pairs:
                (Path(tmp) / dest).rename(new / dest)
        return summaries
