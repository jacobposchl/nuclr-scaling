"""Extract ZEN's frozen IBL neuron means from a NuCLR checkpoint.

The reference is scripts/ibl_benchmark/extract_unit_embs.py in ZEN. The
v0.1.0 release stores train and validation intervals under regime-specific
names. Preserve the two original output tables and put the audit next to them.
"""

import argparse
from collections import Counter
from functools import partial
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch_brain.batching import chain
from torch_brain.samplers import SequentialFixedWindowSampler
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.artifacts.lifecycle import resolve_path, working_path
from src.artifacts.store import file_digest, implementation_stamp
from src.datasets.constrastive_wrapper import ContrastiveDatasetWrapper
from src.datasets.ibl_benchmark import IBLBrainWideBench2026
from src.models.unit_encoders.nuclr import NuCLR
from src.transforms.drop_qc_neural import DropQCNeuralFailProbes
from src.utils import move_to_device
from src.utils.emb_evaluator import EmbeddingCollector
from src.utils.run_resources import init_tensor_worker


ZEN_REVISION = "5090787b6fe099109dddbd8dd484d4db109ed22a"
REGIMES = {"pretrain": "train", "eval": "eval"}


def sampling_intervals(dataset):
    """Keep train and validation activity within the spike domain, excluding gaps."""
    prefix = ""
    if dataset.schema == "bwb_v0.1.0":
        prefix = "pretrain_" if dataset.regime == "pretrain" else "ts1_"
    intervals, audit = {}, {}
    for rid in dataset.recording_ids:
        rec = dataset.get_recording(rid)
        train = getattr(rec, prefix + "train_domain")
        val = getattr(rec, prefix + "val_domain")
        allowed = (train | val) & rec.spikes.domain
        if str(rec.session.id) != rid:
            raise ValueError(f"Recording ID mismatch for {rid}")
        record = {"intervals": np.column_stack((allowed.start, allowed.end)).tolist()}
        if dataset.regime == "eval":
            test = getattr(rec, prefix + "test_domain")
            if len(allowed & test):
                raise ValueError(f"Embedding activity overlaps test data for {rid}")
            record["test_intervals"] = np.column_stack((test.start, test.end)).tolist()
        intervals[rid] = allowed
        audit[rid] = record
    return intervals, audit


def zen_tokenize(data, *, model):
    tokens = model.tokenize(data)
    if tokens is not None:
        # Our general NuCLR tokenizer uses contiguous probe order. ZEN orders
        # the segment lengths by sorted probe ID without reordering spike rows.
        _, counts = np.unique(data.units.probe_id.astype(str), return_counts=True)
        tokens["spax_seqlen"] = chain(counts)
    return tokens


@torch.inference_mode()
def extract_regime(model, regime, args, device):
    dataset = IBLBrainWideBench2026(
        root=args.data_root, regime=regime, split="train+val", task=None,
        recording_level_qc="neural", transform=DropQCNeuralFailProbes(), schema=args.schema,
    )
    wrapped = ContrastiveDatasetWrapper(dataset, tokenizer=partial(zen_tokenize, model=model))
    intervals, sessions = sampling_intervals(dataset)
    sampler = SequentialFixedWindowSampler(
        sampling_intervals=intervals, window_length=model.ctx_duration,
        step=args.step_frac * model.ctx_duration, drop_short=True,
    )
    loader = DataLoader(
        wrapped, sampler=sampler, collate_fn=partial(wrapped.collate, two_view=False),
        batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=False,
        worker_init_fn=init_tensor_worker,
    )
    # Enumerate untransformed units just as ZEN does. The QC transform applies
    # to each window only. A unit with zero observations keeps a NaN row.
    unit_ids = dataset.get_unit_ids()
    if len(set(unit_ids)) != len(unit_ids):
        raise ValueError(f"Duplicate unit ID in {regime}")
    collector = EmbeddingCollector(unit_ids=unit_ids, dim=model.emb_dim, device=device)
    windows = Counter(index.recording_id for index in sampler)
    for rid, record in sessions.items():
        record["windows"] = windows[rid]
        path = args.data_root / "ibl_brain_wide_bench_2026" / regime / f"{rid}.h5"
        stat = path.stat()
        record.update(size=stat.st_size, mtime_ns=stat.st_mtime_ns)

    for batch in tqdm(loader, desc=regime, dynamic_ncols=True):
        if batch is None:
            continue
        batch = move_to_device(batch, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.precision == "bf16"):
            z = model(**batch["model_inputs"])
        collector.update(z, batch["unit_ids"])

    counts = collector.count.cpu()
    embs, ids = collector.compute()
    missing = int((counts == 0).sum())
    print(f"{regime}: {missing}/{len(ids)} units had no observations", flush=True)
    return embs.cpu(), ids, {
        "sessions": sessions, "windows": len(sampler), "units": len(ids),
        "missing_units": missing, "observations_per_row": counts.tolist(),
    }


def extract(args, device):
    out = working_path(args.out)
    audit_path = out.with_suffix(out.suffix + ".json")
    if out.exists() or audit_path.exists():
        raise FileExistsError(f"Choose an unused output path: {out}")
    ckpt = resolve_path(args.ckpt).resolve(strict=True)
    digest = file_digest(ckpt)
    model = NuCLR.from_pretrained(ckpt).to(device).eval()
    meta = {
        "ckpt": str(args.ckpt), "domains": "train+val",
        "window_length": model.ctx_duration, "step": args.step_frac * model.ctx_duration,
        "dataset": "IBLBrainWideBench2026",
    }
    cache = {"meta": meta}
    source = PROJECT / "src/datasets/ibl_benchmark"
    report = {
        "meta": meta, "zen_revision": ZEN_REVISION, "implementation": implementation_stamp(),
        "script_sha256": file_digest(__file__), "checkpoint_path": str(ckpt),
        "checkpoint_sha256": digest, "data_root": str(args.data_root), "schema": args.schema,
        "precision": args.precision, "batch_size": args.batch_size, "num_workers": args.num_workers,
        "sampler": "SequentialFixedWindowSampler", "drop_short": True,
        "probe_counts": "np.unique(probe_id.astype(str), return_counts=True)", "recording_level_qc": "neural",
        "unit_transform": "DropQCNeuralFailProbes", "aggregation": "float64 arithmetic mean",
        "device": str(device), "regimes": {},
        "qc_files_sha256": {f: file_digest(source / f)
                            for f in ("pretrain_eids.txt", "eval_eids.txt", "bwm_qc.csv")},
    }
    for regime, key in REGIMES.items():
        embs, ids, audit = extract_regime(model, regime, args, device)
        cache[key + "_embs"] = embs
        cache[key + "_uids"] = ids
        report["regimes"][regime] = audit

    # Publish a complete cache only after the audit is available. Exclusive
    # links also prevent overlapping invocations from replacing prior outputs.
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        payload = Path(tmp) / out.name
        torch.save(cache, payload)
        report["cache_sha256"] = file_digest(payload)
        audit = Path(tmp) / audit_path.name
        audit.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        os.link(audit, audit_path)
        os.link(payload, out)
    print(f"Saved {out} and {audit_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ckpt", type=Path)
    parser.add_argument("-o", "--out", type=Path, required=True, help="Fresh .pt cache path")
    parser.add_argument("--data-root", type=Path, default=os.getenv("IBL_DATA_ROOT") or os.getenv("DATA_ROOT"))
    parser.add_argument("--schema", choices=["bwb_v0.1.0", "zen"], default="bwb_v0.1.0")
    parser.add_argument("--step-frac", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    args = parser.parse_args()
    if args.data_root is None:
        parser.error("Provide --data-root or set IBL_DATA_ROOT or DATA_ROOT")
    if not math.isfinite(args.step_frac) or args.step_frac <= 0:
        parser.error("--step-frac must be finite and positive")
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("Invalid batch size or worker count")
    args.data_root = args.data_root.expanduser().resolve(strict=True)
    extract(args, torch.device("cuda"))


if __name__ == "__main__":
    main()
