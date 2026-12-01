#!/usr/bin/env python
"""Count eligible IBL decoder windows without loading spike/behavior arrays."""

import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="/vast/projects/dyer1/lab/shared/ibl-benchmark/data/processed/v0.1.0/selected_units")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURM_STEP_ID"):
        parser.error("Run only inside an existing authorized compute step")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.datasets.ibl_benchmark import IBLBrainWideBench2026
    from src.decoding.protocol import split_manifest

    output = {"protocol": split_manifest(args.data_root), "tasks": {}}
    for task in ("reward", "whisker", "wheel_speed"):
        output["tasks"][task] = {}
    for split in ("train", "val", "test"):
        dataset = IBLBrainWideBench2026(
            root=args.data_root, regime="eval" if split == "test" else "pretrain",
            split=split, task="reward", recording_level_qc="behavior", schema="bwb_v0.1.0")
        totals = {task: {"windows": 0, "seconds": 0., "recordings": 0,
                         "incompatible_recordings": []}
                  for task in output["tasks"]}
        for rid in dataset.recording_ids:
            recording = dataset.get_recording(rid)
            for task in totals:
                dataset.task = task
                try:
                    intervals = dataset._get_behavior_sampling_domain(recording, split)
                except AttributeError as error:
                    totals[task]["incompatible_recordings"].append({"recording": rid, "error": str(error)})
                    continue
                if intervals is None or not len(intervals):
                    continue
                totals[task]["recordings"] += 1
                totals[task]["windows"] += len(intervals)
                totals[task]["seconds"] += float((intervals.end - intervals.start).sum())
        for task, values in totals.items():
            values["nominal_target_values"] = values["windows"] if task == "reward" else round(values["seconds"] * 50)
            output["tasks"][task][split] = values
        print(json.dumps({"split": split, "tasks": {
            task: {**values, "incompatible_recordings": len(values["incompatible_recordings"])}
            for task, values in totals.items()}}), flush=True)
    output["notes"] = "Eligible intervals before context/inactive-neuron rejection. Continuous target counts are nominal at 50 Hz."
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
