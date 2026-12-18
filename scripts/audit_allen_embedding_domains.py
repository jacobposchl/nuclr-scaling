"""Inventory eligible Allen blocks for the inductive UMAP cohort without inference."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median

import h5py
import numpy as np

from src.artifacts.store import ArtifactStore, file_digest, write_json
from src.datasets.allen_sessions import AllenRegistry, text, windows


PARENT = "8d9c93c7bc0937f90e17837d7df8622fed88095af8087a7623288c8db8edf719"
REGISTRY = Path("configs/registries/allen_full_non_opto_ibl.json")


def periods(f, dataset):
    blocks = defaultdict(list)
    if dataset == "VB":
        for name, g in f["intervals/blocks"].items():
            if "start" in g and "end" in g:
                blocks[name].extend(zip(g["start"][:], g["end"][:], strict=True))
    else:
        g = f["stimulus_epochs"]
        for a, b, name in zip(g["start"][:], g["end"][:], g["type"][:], strict=True):
            blocks[text(name)].append((a, b))
    return blocks


def summarize(row, name, blocks, valid):
    intervals = sorted((max(a, x), min(b, y)) for a, b in blocks for x, y in valid
                       if max(a, x) < min(b, y))
    if any(b > c for (_, b), (c, _) in zip(intervals, intervals[1:])):
        raise ValueError(f"Overlapping periods for {name}")
    n = sum(1 for _ in windows(intervals, 20., 10., cover_end=True))
    return dict(row, domain=name, blocks=len(blocks), intervals=len(intervals),
                valid_bounds=json.dumps(intervals),
                scheduled_s=round(sum(b-a for a, b in blocks), 4),
                valid_s=round(sum(b-a for a, b in intervals), 4),
                eligible_s=round(sum(b-a for a, b in intervals if b-a >= 20), 4),
                windows_20_10=n)


def write_table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    source = ArtifactStore(args.store)
    registry = AllenRegistry(REGISTRY)
    entries = source.read("analyses", PARENT, verify=False)["recipe"]["entries"]
    config = dict(parent=PARENT, entries=entries, duration=20, step=10, cover_end=True,
                  registry=file_digest(REGISTRY), script=file_digest(__file__))
    write_json(args.output / "resolved.json", config)
    records = []
    for dataset, expected in (("VB", 103), ("VC", 58)):
        cid = entries[dataset]["collection_id"]
        manifest = source.read("collections", cid, verify=False)
        root = source.path("collections", cid)
        if file_digest(root/"index.json") != manifest["files"]["index.json"]:
            raise ValueError("Index mismatch")
        sessions = json.loads((root/"index.json").read_text())["sessions"]
        if len({s["session_id"] for s in sessions}) != len(sessions) or len(sessions) != expected:
            raise ValueError("Incorrect cohort")
        for i, s in enumerate(sessions):
            d, sid = s["dataset_id"], s["session_id"]
            desc = registry.describe(d, sid)
            valid = desc["intervals"]
            old = list(windows(valid, 20., 20.))
            relative = s["shard"] + "/windows.json"
            if file_digest(root/relative) != manifest["files"][relative]:
                raise ValueError("Window checksum mismatch")
            saved = json.loads((root/relative).read_text())
            np.testing.assert_allclose(old, [(r["start"], r["end"]) for r in saved], rtol=0, atol=1e-7)
            if len(desc["rows"]) != s["units"]:
                raise ValueError("Population changed")
            with h5py.File(registry.path(d, sid), "r") as f:
                blocks = periods(f, dataset)
                if i == 0:
                    print(dataset, list(f), list(blocks), flush=True)
                    if dataset == "VB":
                        print("VB intervals", list(f["intervals"]), list(f["intervals/blocks"]), flush=True)
            row = dict(dataset=dataset, session=sid, split=s["split"], units=s["units"],
                       animal=desc["subject_id"], original_session_windows=len(old))
            records.append(summarize(row, "full_non_opto", valid, valid))
            for name, spans in blocks.items():
                if name == "domain":
                    continue  # This group describes the union, not a stimulus.
                records.append(summarize(row, name, spans, valid))
            # A nominal spontaneous block may include scheduled mapping stimuli.
            remaining = list(blocks["spontaneous"])
            for name, spans in blocks.items():
                if name in ("domain", "spontaneous"):
                    continue
                for start, end in spans:
                    remaining = [(x, y) for a, b in remaining
                                 for x, y in ((a, min(b, start)), (max(a, end), b)) if x < y]
            records.append(summarize(row, "spontaneous_exclusive", remaining, valid))
            if dataset == "VB" and i == 0:
                print("Nominal VB block bounds", blocks, flush=True)
    write_table(args.output/"sessions.csv", records)
    totals = []
    for dataset, name in sorted({(r["dataset"], r["domain"]) for r in records}):
        group = [r for r in records if r["dataset"] == dataset and r["domain"] == name]
        usable = [r for r in group if r["windows_20_10"]]
        counts = [r["windows_20_10"] for r in usable] or [0]
        totals.append(dict(dataset=dataset, domain=name, present=len(group),
                           pretrain=sum(r["split"] == "pretrain" for r in usable),
                           eval=sum(r["split"] == "eval" for r in usable),
                           units=sum(r["units"] for r in usable),
                           median_minutes=round(median([r["eligible_s"] for r in usable] or [0])/60, 2),
                           min_windows=min(counts), median_windows=median(counts),
                           max_windows=max(counts), total_windows=sum(counts)))
    write_table(args.output/"domains.csv", totals)
    print((args.output/"domains.csv").read_text(), flush=True)


if __name__ == "__main__":
    main()
