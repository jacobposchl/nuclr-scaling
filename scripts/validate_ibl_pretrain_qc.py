"""Read-only data preflight; run inside an existing allocation, never train."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.datasets.allen_sessions import text, windows
from src.trainers.gradient_accumulation import pretraining_batch_settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run preflight in an authorized existing Slurm allocation")
    root = Path(__file__).resolve().parents[1]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    with initialize_config_dir(config_dir=str(root / "configs"), version_base="1.2"):
        cfg = compose(config_name="train_nuclr_ibl_pretrain_qc_parcc_10epochs")
    assert cfg.ckpt.load_from is None and cfg.ckpt.resume is False
    assert cfg.dataset.probe_qc == "exclude_fail" and cfg.num_workers == 8
    assert torch.cuda.device_count() == 4
    assert pretraining_batch_settings(cfg, 4) == (7, 3)
    manifest = json.loads(Path(cfg.dataset.split_manifest).read_text())
    for path, digest in manifest["sources"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
    source = root / "src/datasets/ibl_benchmark"
    pretrain = set((source / "pretrain_eids.txt").read_text().split())
    evaluation = set((source / "eval_eids.txt").read_text().split())
    qc = list(csv.DictReader((source / "bwm_qc.csv").open()))
    expected = pretrain & {row["eid"] for row in qc if row["qc_neural"] != "FAIL"}
    selected = set(manifest["partitions"]["pretrain"][0]["sessions"])
    assert selected == expected and len(selected) == 391 and not selected & evaluation
    assert set(manifest["partitions"]["eval"][0]["sessions"]) == evaluation
    # Constructor audits session and subject overlap across BOTH partitions.
    dataset = instantiate(cfg.dataset, root=cfg.data_root, regime="pretrain", split="train+val")
    totals = {"source_units": 0, "retained_units": 0, "excluded_units": 0,
              "retained_probes": 0, "excluded_probes": 0, "windows_20s": 0}
    records = []
    checked_spikes = False
    for rid in dataset.recording_ids:
        dataset_id, session, desc = dataset._recordings[rid]
        with h5py.File(dataset.registry.path(dataset_id, session), "r") as f:
            labels = np.array([text(x) for x in f["units/qc_neural"][:]])
            probes = np.array([text(x) for x in f["units/probe_id"][:]])
            good = labels != "FAIL"
            expected_order = np.argsort(probes, kind="stable")
            expected_order = expected_order[good[expected_order]]
            np.testing.assert_array_equal(desc["order"], expected_order)
            assert all(row["qc_neural"] != "FAIL" for row in desc["rows"])
            assert len(desc["rows"]) >= 2, session
            count = sum(1 for _ in windows(desc["intervals"], 20., 20.))
            assert count > 0, session
            row = {"session": session, "source_units": len(labels), "retained_units": int(good.sum()),
                   "excluded_units": int((~good).sum()), "retained_probes": len(set(probes[good])),
                   "excluded_probes": len(set(probes[~good])), "windows_20s": count}
            records.append(row)
            for key in totals:
                totals[key] += row[key]
            if not checked_spikes and (~good).any():
                start, end = next(windows(desc["intervals"], 20., 20.))
                sample = dataset.registry.window(dataset_id, session, start, end, desc)
                assert len(sample.units) == int(good.sum())
                assert len(sample.spikes.unit_index)
                assert sample.spikes.unit_index.min() >= 0
                assert sample.spikes.unit_index.max() < len(sample.units)
                checked_spikes = True
    assert checked_spikes
    OmegaConf.update(cfg, "data_provenance", dataset.provenance, force_add=True)
    OmegaConf.save(cfg, output / "resolved_config.yaml", resolve=True)
    report = {"status": "passed", "training_started": False, "job_id": os.environ["SLURM_JOB_ID"],
              "gpu_count": torch.cuda.device_count(), "pretrain_sessions": len(selected),
              "held_out_sessions": len(evaluation), "subject_overlap": False,
              "micro_batch_size": 7, "accumulation_steps": 3, "global_batch_size": 84,
              "workers_per_gpu": 8, "epochs": cfg.num_epochs, "totals": totals, "sessions": records}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "sessions"}, indent=2))


if __name__ == "__main__":
    main()
