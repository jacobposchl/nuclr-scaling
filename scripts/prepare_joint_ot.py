"""Build the frozen E41 teacher and VB↔VC couplings on pretraining sessions only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from src.datasets.joint_ot_teacher import (
    BLOCKS, CHECKPOINT, EPSILON, RHO, VB, VC, WEIGHTS_SHA,
    assemble, plans, session_rows, shared_grid, training_sessions,
)

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "configs/splits/allen_ibl_inductive_pretrain_probe_qc.json"
REGISTRY = ROOT / "configs/registries/parcc_allen_ibl_probe_qc.json"
SPLIT_SHA = "a3ba8c9f629649f30005774c37d6f63548508cc30d95ce4b929a2b90d3b5a668"
REGISTRY_SHA = "390de3c95fdfd44bc86e9b8d9a6cb992d5d9a76801e95f00cf4b0740dcb75c3f"
INPUT_ID = "nuclr-checkpoints-gy8rikh7"
OUTPUT_ID = "nuclr-ot-e41-train-s42-v1"


def save_npz(path, data):
    """Publish a newly written bundle only after a complete content readback."""
    if path.exists():
        raise FileExistsError(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as f:
        np.savez(f, **data)
        f.flush()
        os.fsync(f.fileno())
    partial = Path(f.name)
    with np.load(partial, allow_pickle=False) as test:
        if set(test.files) != set(data):
            raise ValueError("Incomplete NPZ")
        for name, a in data.items():
            np.testing.assert_array_equal(test[name], a)
    partial.replace(path)


def extract(model, pool, workers, dataset, session, rows, bounds, labels):
    import torch

    from src.artifacts.inference import forward_windows
    from src.artifacts.multi_extract import bounded_batches

    n = len(rows)
    sums = np.zeros((3, n, 256), dtype=np.float64)
    size = min(64, max(1, 16000 // n))
    tasks = [(dataset, session, start, bounds[start:start+size]) for start in range(0, len(bounds), size)]
    done = 0
    for offset, arrays, counts in bounded_batches(pool, tasks, workers * 2):
        if offset != done or counts.shape[1] != n:
            raise ValueError("Unexpected token order or population")
        tokens = {k: torch.from_numpy(v).to("cuda") for k, v in arrays.items()}
        values = forward_windows(model, tokens, len(counts), n, "cuda")
        for z in values:
            sums[labels[done]] += z
            done += 1
    if done != len(labels):
        raise ValueError("Incomplete session")
    # Match the original diagnostic's chronological summation and one FP16
    # rounding per block before normalization. No probe or neuron dropout.
    means = (sums / np.bincount(labels)[:, None, None]).astype(np.float16)
    return session_rows(rows, bounds, labels, means)


def extract_sides(model, registry, sessions, cache, workers):
    from src.artifacts.multi_extract import atomic_json, initialize_inputs
    from src.artifacts.store import file_digest
    from src.datasets.allen_sessions import windows
    from src.datasets.stimulus_pairs import annotations

    spec = {k: getattr(model, k) for k in ("ctx_duration", "bin_size", "num_latents", "bins_per_latent")}
    sides, valid, counts = {}, {}, {}
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                             initializer=initialize_inputs, initargs=(REGISTRY, spec)) as pool:
        for key, dataset in (("vb", VB), ("vc", VC)):
            chunks, resumed, totals = [], 0, np.zeros(3, dtype=int)
            for number, sid in enumerate(sessions[dataset], 1):
                path = cache / f"{key}-{sid}.npz"
                receipt = path.with_suffix(".json")
                if receipt.exists():
                    if json.loads(receipt.read_text())["sha256"] != file_digest(path):
                        raise ValueError(f"Invalid cached teacher file {path}")
                    with np.load(path, allow_pickle=False) as saved:
                        shard = dict(saved)
                    resumed += 1
                else:
                    desc = registry.describe(dataset, sid)
                    intervals = desc["intervals"]
                    grid = windows(intervals, 20., 10., cover_end=True)
                    bounds, labels = shared_grid(intervals, annotations(registry, dataset, sid), grid)
                    shard = extract(model, pool, workers, dataset, sid, desc["rows"], bounds, labels)
                    if path.exists():  # Crash after publication but before receipt. Recheck all arrays.
                        with np.load(path, allow_pickle=False) as old:
                            for name, a in shard.items():
                                np.testing.assert_array_equal(old[name], a)
                    else:
                        save_npz(path, shard)
                    atomic_json(receipt, {"sha256": file_digest(path)})
                totals += np.bincount(shard["labels"], minlength=3)
                chunks.append(shard)
                print(f"{key} {number}/{len(sessions[dataset])} resumed={resumed} "
                      f"elapsed_min={(time.monotonic()-start)/60:.2f}", flush=True)
            data, keep = assemble(chunks)
            sides[key], valid[key] = data, keep
            counts[key] = dict(sessions=len(chunks), resumed=resumed,
                               probes=len(data["probes"]), units=len(keep),
                               constant_triplets_excluded=int((~keep).sum()),
                               windows_by_block=totals.tolist())
    return sides, valid, counts


def prepare(store, workers, out):
    import fcntl
    import torch

    from src.artifacts.inference import prepare_inference
    from src.artifacts.lifecycle import working_path
    from src.artifacts.multi_extract import atomic_json
    from src.artifacts.store import digest, file_digest, implementation_stamp
    from src.datasets.allen_sessions import AllenRegistry
    from src.models.unit_encoders.nuclr import NuCLR

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or workers < 1:
        raise RuntimeError("Expected an allocated BF16 GPU and positive worker count")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    if file_digest(SPLIT) != SPLIT_SHA or file_digest(REGISTRY) != REGISTRY_SHA:
        raise ValueError("Joint inductive training split or repaired Betty registry changed")
    sessions = training_sessions(json.loads(SPLIT.read_text()))
    registry = AllenRegistry(REGISTRY)
    path = store.checkpoint_path(CHECKPOINT)
    if file_digest(path) != WEIGHTS_SHA:
        raise ValueError("E41 weights changed")
    if torch.load(path, weights_only=False, map_location="cpu")["epoch"] + 1 != 41:
        raise ValueError("Expected frozen E41")
    model = NuCLR.from_pretrained(path).float().eval()
    if model.ctx_duration != 20 or model.emb_dim != 256 or model.rate_separation:
        raise ValueError("Wrong encoder architecture")
    model = prepare_inference(model.to("cuda"), "cuda")

    def fingerprint():
        return digest([registry.fingerprint(d, sessions[d]) for d in (VB, VC)])

    recipe = dict(checkpoint=CHECKPOINT, weights_sha256=WEIGHTS_SHA, split_sha256=SPLIT_SHA,
                  registry_sha256=REGISTRY_SHA, source_fingerprint=fingerprint(),
                  implementation=implementation_stamp(), script_sha256=file_digest(__file__),
                  training_only=True, seed=42, epoch=41, step=149978, input_sessions=sessions,
                  repair_816200189=str(registry.path(VC, "816200189")),
                  blocks=BLOCKS, epsilon=EPSILON, rho=RHO, grid_stride=10, duration=20)
    cache = working_path(store.root / ".working/ot-teacher-s42-v1" / digest(recipe), root=store.root)
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sides, valid, counts = extract_sides(model, registry, sessions, cache, workers)
    if fingerprint() != recipe["source_fingerprint"]:
        raise RuntimeError("Teacher source changed while reading")
    del model
    torch.cuda.empty_cache()
    print("VERIFIED training sessions", counts, flush=True)
    with torch.inference_mode():
        coupling, diag = plans(sides["vb"], sides["vc"], valid["vb"], valid["vc"], "cuda")
    print("VERIFIED plans", diag, flush=True)
    arrays = dict(blocks=np.asarray(BLOCKS), epsilon=EPSILON, rho=RHO,
                  checkpoint_id=CHECKPOINT, split_sha256=SPLIT_SHA, registry_sha256=REGISTRY_SHA,
                  **coupling)
    for prefix, values in sides.items():
        arrays.update({f"{prefix}_{k}": v for k, v in values.items()})
        scales = arrays[f"{prefix}_log_scale"]
        keep = valid[prefix]
        if not np.isfinite(scales[:, keep]).all() or not np.isneginf(scales[:, ~keep]).all():
            raise ValueError("Invalid dual scale mask")
    np.testing.assert_allclose(arrays["pair_mass"].sum((1, 2)), 1., atol=1e-12, rtol=0)
    out.mkdir(parents=True, exist_ok=True)
    product = out / "teacher.npz"
    save_npz(product, arrays)
    version = file_digest(product)
    summary = out / "summary.json"
    atomic_json(summary, dict(recipe=recipe, counts=counts, checks=diag, teacher_sha256=version,
                              peak_allocated=torch.cuda.max_memory_allocated(),
                              peak_reserved=torch.cuda.max_memory_reserved(), workers=workers,
                              normalized_finite_means=True, verified_dual_masks=True,
                              verified_mass=True, verified_readback=True))
    atomic_json(out / "eden-artifacts.json", dict(
        inputs=[dict(collectionId=INPUT_ID, versionId=CHECKPOINT)],
        outputs=[dict(kind="model-input", collectionId=OUTPUT_ID, versionId=version,
                      path=product.name, seed=42, epoch=41, step=149978),
                 dict(kind="metadata", path=summary.name, versionId=file_digest(summary))]))
    print("COMPLETE", version, flush=True)


def main():
    from src.artifacts.store import ArtifactStore

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    prepare(ArtifactStore(args.store), args.workers, Path(os.environ["EDEN_OUTPUT_DIR"]))


if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
    with tempfile.TemporaryDirectory(prefix="ot42-", dir="/tmp") as tmp:
        tempfile.tempdir = os.environ["TMPDIR"] = tmp
        main()

