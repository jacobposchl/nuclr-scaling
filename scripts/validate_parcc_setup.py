"""Check cluster presets, every session header, and cached metadata before training."""

import argparse
from collections import Counter
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys

import h5py
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
import torch

from src.artifacts.store import write_json
from src.trainers.gradient_accumulation import pretraining_batch_settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside an existing allocation, not on the login node")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one allocated GPU")
    report = dict(python=sys.version, gpu=torch.cuda.get_device_name(0),
                  packages={name: importlib.metadata.version(name) for name in
                            ("torch", "torch-brain", "xformers", "scikit-learn", "umap-learn")},
                  configs={})
    with initialize_config_dir(config_dir=str(Path.cwd() / "configs"), version_base="1.2"):
        for suffix, expected in (("allen_ibl", 613), ("allen", 161), ("behavior", 103),
                                 ("coding", 58), ("ibl", 452)):
            name = f"train_nuclr_{suffix}_parcc"
            cfg = compose(config_name=name)
            micro, accumulation = pretraining_batch_settings(cfg, 1)
            ds = instantiate(cfg.dataset, root=cfg.data_root, regime="pretrain", split="train+val")
            if len(ds.recording_ids) != expected or ds.provenance["split_manifest"]["partitions"]["eval"]:
                raise ValueError(f"Unexpected sessions or held-out partition: {name}")
            counts = Counter()
            windows = Counter()
            populations = []
            for rid, (dataset, session, desc) in ds._recordings.items():
                counts[dataset] += 1
                available = sum(math.floor((b-a)/cfg.views.duration) for a, b in desc["intervals"])
                if available < 1:
                    raise ValueError(f"No complete windows: {rid}")
                windows[dataset] += available
                populations.append(len(desc["rows"]))
            # Verify every VC sidecar, including those only needed by later analyses.
            verified = 0
            if suffix == "allen_ibl":
                for dataset, session, _ in ds._recordings.values():
                    spec = ds.registry.spec(dataset)
                    if spec.get("stimulus_epochs_cache"):
                        with h5py.File(ds.registry.path(dataset, session), "r") as source:
                            ds.registry.stimulus_epochs(source, spec, session)
                        verified += 1
                report["verified_stimulus_sidecars"] = verified
            report["configs"][name] = dict(sessions=dict(counts), windows=dict(windows),
                units=sum(populations), largest_population=max(populations),
                micro_batch_size=micro, batch_size=cfg.batch_size, accumulation=accumulation,
                epochs=cfg.num_epochs, checkpoint_every=cfg.ckpt.every_n_epochs,
                sampling="duration_proportional", registry=str(cfg.dataset.registry))
            print(f"VERIFIED {name}: {sum(counts.values())} sessions, {sum(windows.values())} windows", flush=True)
    report["status"] = "passed"
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
