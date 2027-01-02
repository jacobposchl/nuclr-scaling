"""Evaluate one retained Joint checkpoint on the frozen Allen transfer panel.

The package is a read-only checkpoint store. Only unit means are published to
the workstation store. Eden receives a completion receipt after all eight scores
and the input rechecks succeed. An interrupted extraction reuses valid shards.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from scripts import eval_ot_transfer as transfer
from src.datasets.stimulus_pairs import VB, VC

REGISTRY = ROOT / "configs/registries/allen_full_non_opto_ibl.json"
LABEL_ID = "c25c4dbc11cf795aa5632ee7579aac31926c22655ab4abcc61617011b901468c"
LABEL_SHA256 = "b4f3b8e11ec03afb74a8d2013b2eb5cb8a7b19d7a07d79f008c2a1c7b8e6f163"
WORKSTATION_REPAIR = "942d84b77447491f41e461775eab8946271db01d232e58f36ab908bd8e7e5f36"
TASKS = ("visual_area", "sst_vip")


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("store", "package-root"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--checkpoint-id", required=True)
    parser.add_argument("--checkpoint-collection", required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--atlas", type=Path, help="Optional Allen structure tree CSV")
    parser.add_argument("--vc-labels", type=Path, help="Verified VC labeling artifact's labels.csv")
    parser.add_argument("--labels-collection")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if (not re.fullmatch("[0-9a-f]{64}", args.checkpoint_id) or args.seed < 0
            or args.epoch < 1 or args.workers < 1):
        parser.error("Supply a full lowercase checkpoint ID, nonnegative seed, positive epoch and workers")
    for value in (args.checkpoint_collection, args.labels_collection):
        if value is not None and not re.fullmatch("[a-zA-Z0-9_.:-]{1,160}", value):
            parser.error("Invalid Eden collection ID")
    if args.vc_labels is None:
        args.vc_labels = args.store / "analyses" / LABEL_ID / "labels.csv"
    if args.vc_labels.name != "labels.csv" or args.vc_labels.parent.name != LABEL_ID:
        parser.error("Use the fixed VC production labeling artifact")
    return args


def checkpoint(inbox, args, split):
    """Bind the transfer to an owned epoch, before any model deserialization."""
    cid = args.checkpoint_id
    folder = inbox.path("checkpoints", cid)
    if folder.resolve(strict=True) != folder or any(p.is_symlink() for p in folder.rglob("*")):
        raise ValueError("Linked checkpoint package")
    manifest = inbox.read("checkpoints", cid)
    recipe, files = manifest["recipe"], manifest["files"]
    training = recipe["training"]
    config = training["config"]
    if (training["model"] != "nuclr" or training["checkpoint_role"] != "epoch"
            or training["completed_epochs"] != args.epoch or config["seed"] != args.seed
            or type(training["train_step"]) is not int or training["train_step"] <= 0
            or config["data_provenance"]["split_manifest"]["partitions"] != split["partitions"]):
        raise ValueError("Unexpected model, role, epoch, seed, optimizer step or training split")
    weights = folder / "checkpoint.pt"
    reference = json.loads((folder / "reference.json").read_text())
    if (reference.get("relative") is not True or reference["path"] != weights.name
            or reference["size"] != weights.stat().st_size or "reference.json" not in files
            or files.get(weights.name) != recipe["checkpoint_sha256"]
            or any(files.get("provenance/" + k) != v for k, v in training["code"].items())):
        raise ValueError("Checkpoint package must contain the verified local payload and provenance")
    return dict(checkpoint_id=cid, seed=args.seed, epoch=args.epoch, path=str(weights),
                rate_separation=False, label=f"joint-s{args.seed}-e{args.epoch}",
                train_step=training["train_step"], run_id=training["run_id"])


def inputs(args, registry):
    from src.artifacts.store import file_digest

    hashes = dict(registry=file_digest(args.registry), split=file_digest(transfer.SPLIT),
                  vc_repair=file_digest(registry.path(VC, "816200189")),
                  vc_labels=file_digest(args.vc_labels),
                  atlas=file_digest(args.atlas) if args.atlas else None)
    if hashes["vc_repair"] != WORKSTATION_REPAIR:
        raise ValueError("Expected the repaired workstation VC recording 816200189")
    if hashes["vc_labels"] != LABEL_SHA256:
        raise ValueError("Expected the original VC optotagging labels")
    if hashes["split"] != "a3ba8c9f629649f30005774c37d6f63548508cc30d95ce4b929a2b90d3b5a668":
        raise ValueError("Unexpected joint animal split")
    return hashes


def allen_panel(split):
    return [dict(d, split=k) for k, parts in split["partitions"].items()
            for d in parts if d["dataset_id"] in (VB, VC)]


def score(store, collection, args, output):
    from threadpoolctl import threadpool_limits

    data, rows, _, cid, cohort = transfer._load(
        store, collection, args.registry, args.atlas, output, allen_only=True)
    if cid != args.checkpoint_id:
        raise ValueError("Collection belongs to a different checkpoint")
    data["rate_hz"] = data.pop("firing_rate_hz")
    data["cell"] = transfer._labels(rows, args.vc_labels.parent)
    with threadpool_limits(limits=min(4, args.workers)):
        scores = [r for task in TASKS for r in transfer._classify(data, task, output)]
    cases = Counter((r["task"], r["source"], r["target"]) for r in scores)
    expected = Counter((task, a, b) for task in TASKS for a in ("VB", "VC") for b in ("VB", "VC"))
    if cases != expected or not all(0 <= r[m] <= 1 for r in scores for m in ("macro_f1", "auroc")):
        raise ValueError("Incomplete or invalid Allen evaluation")
    coverage = {}
    for name in ("VB", "VC"):
        coverage[name] = {}
        for part in ("pretrain", "eval"):
            mask = (data["dataset"] == name) & (data["split"] == part)
            coverage[name][part] = dict(units=int(mask.sum()), mice=len(set(data["subject_uid"][mask])),
                                        sessions=len(set(data["session_id"][mask])))
    return dict(classification=scores, coverage=coverage, cohort_sha256=cohort)


def publish(args, output, report):
    from src.artifacts.lifecycle import atomic_json
    from src.artifacts.store import file_digest

    summary = output / "summary.json"
    atomic_json(summary, dict(report, stage="complete"))
    sources = [dict(collectionId=args.checkpoint_collection, versionId=args.checkpoint_id)]
    if args.labels_collection:
        sources.append(dict(collectionId=args.labels_collection, versionId=LABEL_ID))
    result = dict(kind="analysis", path=summary.name, versionId=file_digest(summary),
                  epoch=args.epoch, seed=args.seed, step=report["train_step"])
    atomic_json(output / "eden-artifacts.json", dict(inputs=sources, outputs=[result]))
    print("JOINT_EPOCH complete", result["versionId"], f"{report['seconds']:.1f}s", flush=True)


def run(args):
    from src.artifacts.multi_extract import extract_many
    from src.artifacts.store import ArtifactStore, digest, file_digest
    from src.datasets.allen_sessions import AllenRegistry
    from src.datasets.allen_vc_optotagging import load_label_lookup
    import torch

    start = time.monotonic()
    output = Path(os.environ["EDEN_OUTPUT_DIR"]).resolve(strict=True)
    if (not re.fullmatch("[a-f0-9]{32}", os.environ["EDEN_JOB_ID"])
            or torch.cuda.device_count() != 1 or os.environ.get("SLURM_JOB_ID")):
        raise RuntimeError("Expected an Eden workstation job with one visible GPU")
    products = ["summary.json", "eden-artifacts.json"] + [t + ".npz" for t in TASKS]
    if any((output / f).exists() for f in products):
        raise FileExistsError("Use a fresh Eden Job output directory")
    store, inbox = ArtifactStore(args.store), ArtifactStore(args.package_root)
    registry = AllenRegistry(args.registry)
    hashes = inputs(args, registry)
    split = json.loads(transfer.SPLIT.read_text())
    item = checkpoint(inbox, args, split)
    if not load_label_lookup(args.vc_labels.parent):
        raise ValueError("Empty VC labels")
    options = dict(workers=args.workers, batch_windows=16, max_batch_units=12000, device="cuda")
    work = store.root / ".working" / "epoch-eval" / args.checkpoint_id
    config = dict(checkpoints=[item], store=str(store.root), work_directory=str(work),
                  registry=str(args.registry), datasets=allen_panel(split),
                  output="unit_mean", step_seconds=20)
    print(f"JOINT_EPOCH validated {args.checkpoint_id} epoch={args.epoch} seed={args.seed}", flush=True)
    published, = extract_many(config, checkpoint_store=inbox, **options)
    collection = published["collection_id"]
    inference_done = time.monotonic()
    torch.cuda.empty_cache()
    metrics = score(store, collection, args, output)
    if inputs(args, registry) != hashes or checkpoint(inbox, args, split) != item:
        raise ValueError("Input changed during evaluation")
    recipe = dict(checkpoint_id=args.checkpoint_id, epoch=args.epoch, seed=args.seed,
                  train_step=item["train_step"], run_id=item["run_id"], collection_id=collection,
                  input_hashes=hashes, vc_label_id=LABEL_ID, options=options,
                  evaluator_sha256=file_digest(__file__), probe_sha256=file_digest(transfer.__file__),
                  classifier_sha256=file_digest(ROOT / "scripts/decode_pretrain_eval_cosmos.py"))
    report = dict(**recipe, **metrics, derivation_id=digest(recipe),
                  methods=dict(probe="Source-only StandardScaler and balanced C=1 logistic regression",
                               cell_type="VC fit includes PV. Both tests compare SST and VIP only.",
                               regions="Allen atlas" if args.atlas else "Six Allen names and layer suffixes",
                               units="Positive-rate neurons in the six visual areas. Scores are fractions."),
                  inference_seconds=inference_done-start, seconds=time.monotonic()-start)
    publish(args, output, report)


if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "TORCHINDUCTOR_COMPILE_THREADS"):
        os.environ[var] = "1"
    os.environ["NUCLR_INDEXED_WINDOWS"] = "1"
    with tempfile.TemporaryDirectory(prefix="epoch-", dir="/tmp") as tmp:
        tempfile.tempdir = os.environ["TMPDIR"] = tmp
        run(arguments())
