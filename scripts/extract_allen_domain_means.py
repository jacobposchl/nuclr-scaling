"""Allen inductive encoders: pool a single session grid into three sets of FP16 means."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time

import h5py
import numpy as np


AUDIT_SHA = "5103b160312c16d1097bb1f8031890d50eb2a8db80ab7561b2820ac343512536"
DATASETS = {"VB": "allen_visual_behavior", "VC": "allen_visual_coding"}
OTHER = {"drifting_gratings", "static_gratings", "drifting_gratings_75_repeats",
         "drifting_gratings_contrast", "dot_motion"}
MOVIES = {"natural_movie_one", "natural_movie_three", "natural_movie_one_more_repeats",
          "natural_movie_one_shuffled"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def plan(rows, windows):
    """Return unique means, scheme aliases and exact window membership."""
    valid = rows["full_non_opto"]
    grid = list(windows(valid, 20., 10., cover_end=True))
    vb = "active" in rows
    bo = "natural_scenes" in rows
    gabor, flash = ("gabor", "flash") if vb else ("gabors", "flashes")
    gap = (rows[gabor][0][1], rows[flash][0][0])
    common = {"gabors": "gabors", "matched_spontaneous": "matched_spontaneous",
              "flashes": "flashes"}
    if vb:
        common["active"] = "active"
    else:
        common["other"] = "other"
    broad = dict(common, naturalistic="passive" if vb else "naturalistic" if bo else "movies")
    conservative = dict(common)
    if vb or bo:
        conservative["naturalistic"] = "passive" if vb else "scenes"
    if not vb:
        conservative["movies"] = "movies"
    schemes = {"full_session": {"full": "full"}, "broad": broad, "conservative": conservative}
    labels = [None] * len(grid)
    for name, spans in rows.items():
        if name in ("full_non_opto", "spontaneous", "optotagging"):
            continue
        for a, b in spans:
            if b-a < 20:
                continue
            if name == "spontaneous_exclusive":
                label = "matched_spontaneous" if (a, b) == gap else "other"
            elif name in MOVIES:
                label = "movies"
            elif name in OTHER:
                label = "other"
            else:
                label = {gabor: "gabors", flash: "flashes", "active": "active",
                         "passive": "passive", "natural_scenes": "scenes"}[name]
            selected = [i for i, (x, y) in enumerate(grid) if a <= x and y <= b]
            require(selected, f"No contained window in {name} [{a}, {b}]")
            for i in selected:
                require(labels[i] is None, "Ambiguous window")
                labels[i] = label
    counts = Counter(x for x in labels if x)
    counts["full"] = len(grid)
    if bo:
        counts["naturalistic"] = counts["scenes"] + counts["movies"]
    require(set(counts) == {v for scheme in schemes.values() for v in scheme.values()},
            "Missing or unexpected domain")
    return grid, labels, schemes, dict(counts)


def reduce_batch(sums, values, labels):
    for z, name in zip(values, labels, strict=True):
        sums["full"] += z
        if name:
            sums[name] += z
            if name in ("scenes", "movies") and "naturalistic" in sums:
                sums["naturalistic"] += z


def save_means(path, accumulators, counts, units):
    """Round once, then verify all stored values against the in-memory means."""
    with h5py.File(path, "x") as f:
        for model, sums in accumulators.items():
            group = f.create_group(model)
            for name, total in sums.items():
                data = (total / counts[name]).astype(np.float16)
                require(np.isfinite(data).all(), "Nonfinite FP16 output")
                ds = group.create_dataset(name, data=data)
                ds.attrs["windows"] = counts[name]
    with h5py.File(path, "r") as f:
        require(set(f) == set(accumulators), "Incorrect models")
        for model, sums in accumulators.items():
            require(set(f[model]) == set(counts), "Incorrect stored means")
            for name, total in sums.items():
                ds = f[model][name]
                require(ds.shape == (units, 256) and ds.dtype == np.float16, "Invalid layout")
                np.testing.assert_array_equal(ds[:], (total / counts[name]).astype(np.float16))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("store", "output", "audit"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "2"
    import torch
    from scripts.audit_allen_embedding_domains import PARENT, REGISTRY
    from src.artifacts.inference import forward_windows, inference_policy, prepare_inference
    from src.artifacts.multi_extract import atomic_json, bounded_batches, initialize_inputs
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    from src.datasets.allen_sessions import AllenRegistry, windows
    from src.models.unit_encoders.nuclr import NuCLR

    torch.set_num_threads(2)
    start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    store = ArtifactStore(args.store)
    registry = AllenRegistry(REGISTRY)
    audit = json.loads((args.audit / "resolved.json").read_text())
    entries = store.read("analyses", PARENT, verify=False)["recipe"]["entries"]
    require(entries == audit["entries"] and file_digest(REGISTRY) == audit["registry"]
            and file_digest(args.audit / "sessions.csv") == AUDIT_SHA, "Audit changed")
    rows = defaultdict(dict)
    with (args.audit / "sessions.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            rows[r["dataset"], r["session"]][r["domain"]] = json.loads(r["valid_bounds"])
    work = []
    sources = []
    for d, dataset in DATASETS.items():
        cid = entries[d]["collection_id"]
        folder = store.path("collections", cid)
        files = store.read("collections", cid, verify=False)["files"]
        require(file_digest(folder/"index.json") == files["index.json"], "Index changed")
        sessions = json.loads((folder/"index.json").read_text())["sessions"]
        sources.append(registry.fingerprint(dataset, [s["session_id"] for s in sessions]))
        for s in sessions:
            sid = str(s["session_id"])
            spans = rows.pop((d, sid))
            grid, labels, schemes, counts = plan(spans, windows)
            desc = registry.describe(dataset, sid)
            require(s["dataset_id"] == dataset and len(desc["rows"]) == s["units"]
                    and [list(v) for v in desc["intervals"]] == spans["full_non_opto"],
                    f"Recording changed {sid}")
            relative = s["shard"] + "/units.json"
            require(file_digest(folder/relative) == files[relative], "Units changed")
            previous = json.loads((folder/relative).read_text())
            require([u["unit_uid"] for u in previous] == [u["unit_uid"] for u in desc["rows"]]
                    and all(u["split"] == s["split"] for u in previous), "Cohort changed")
            meta = dict(dataset=d, session=sid, animal=desc["subject_id"], split=s["split"],
                        units=s["units"], schemes=schemes, counts=counts, file=f"{d}-{sid}.h5",
                        protocol="VB" if d == "VB" else "BO" if "natural_scenes" in spans else "FC")
            work.append((meta, grid, labels, spans))
    totals = dict(sessions=len(work), units=sum(m["units"] for m, *_ in work),
                  windows=sum(len(g) for _, g, *_ in work),
                  contained=sum(sum(bool(v) for v in labs) for _, _, labs, _ in work),
                  fp16_vectors=sum(2*m["units"]*len(m["counts"]) for m, *_ in work))
    require(not rows and totals == dict(sessions=161, units=112380, windows=142396,
            contained=136631, fp16_vectors=1435928), f"Unexpected totals {totals}")
    print("VERIFIED PLAN", totals, flush=True)
    models = {}
    spec = None
    for key, entry in entries.items():
        path = store.checkpoint_path(entry["checkpoint_id"])
        require(file_digest(path) == entry["checkpoint_sha256"], "Checkpoint changed")
        model = NuCLR.from_pretrained(path).float().eval()
        tokenizer = {k: getattr(model, k) for k in
                     ("ctx_duration", "bin_size", "num_latents", "bins_per_latent")}
        require(model.emb_dim == 256 and model.ctx_duration == 20
                and spec in (None, tokenizer), "Incompatible encoder")
        spec = tokenizer
        models[key] = prepare_inference(model.to("cuda"), "cuda")
    recipe = dict(operation="allen_inductive_domain_means", entries=entries, sources=sources,
                  audit_sha256=AUDIT_SHA, parent=PARENT, totals=totals, registry=audit["registry"],
                  windows=dict(seconds=20, stride=10, cover_interval_end=True,
                               domain_rule="full containment within one audited block"),
                  representation="raw encoder", accumulator="float64", saved="float16",
                  inference=inference_policy("cuda"), implementation=implementation_stamp(),
                  script=file_digest(__file__), batch_windows=16, max_batch_units=10000)
    write_json(args.output/"resolved.json", recipe)
    parents = [dict(kind="checkpoints", id=e["checkpoint_id"]) for e in entries.values()]
    parents.append(dict(kind="analyses", id=PARENT))
    workers = 6
    index = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                             initializer=initialize_inputs, initargs=(REGISTRY, spec)) as pool:
        for number, (meta, grid, labels, spans) in enumerate(work, 1):
            require(shutil.disk_usage(args.output).free > 3 * 2**30, "Low disk space")
            d, sid, n = meta["dataset"], meta["session"], meta["units"]
            dataset = DATASETS[d]
            counts = meta["counts"]
            sums = {model: {k: np.zeros((n, 256), np.float64) for k in counts}
                    for model in (d, "joint10")}
            size = min(16, max(1, 10000 // n))
            tasks = [(dataset, sid, i, grid[i:i+size]) for i in range(0, len(grid), size)]
            done = 0
            spikes = np.zeros(n, dtype=np.int64)
            for offset, arrays, batch_counts in bounded_batches(pool, tasks, workers*2):
                require(offset == done, "Batch out of order")
                done += len(batch_counts)
                spikes += batch_counts.sum(axis=0)
                tokens = {k: torch.from_numpy(v).to("cuda") for k, v in arrays.items()}
                for key in sums:
                    z = forward_windows(models[key], tokens, len(batch_counts), n, "cuda")
                    reduce_batch(sums[key], z, labels[offset:done])
                if number == 1 and offset == 0:
                    print("First batch verified", z.shape, flush=True)
            require(done == len(grid), "Incomplete grid")
            path = args.output / meta["file"]
            save_means(path, sums, counts, n)
            units = registry.describe(dataset, sid)["rows"]
            for unit, hz in zip(units, spikes / (20 * done), strict=True):
                unit.update(split=meta["split"], firing_rate_hz=float(hz))
            with path.with_suffix(".json").open("x") as f:
                json.dump(dict(units=units, intervals=spans, grid=grid, labels=labels), f,
                          separators=(",", ":"), allow_nan=False)
            index.append(dict(meta, sha256=file_digest(path),
                              metadata_sha256=file_digest(path.with_suffix(".json"))))
            elapsed = time.monotonic() - start
            atomic_json(args.output/"progress.json", dict(sessions=number, seconds=elapsed,
                                                         last=sid, total=len(work)))
            print(f"Verified {number}/{len(work)} {d}/{sid} {n} neurons {done} windows "
                  f"{elapsed:.1f}s elapsed", flush=True)
    for src in sources:
        require(src == registry.fingerprint(src["dataset_id"], [r["session_id"] for r in src["files"]]),
                "Source changed during extraction")
    write_json(args.output/"index.json", dict(sessions=index, totals=totals))
    with store.build("analyses", recipe, "Allen FP16 session and domain means", parents) as (stage, aid):
        if stage is not None:
            for item in index:
                path = args.output/item["file"]
                for p, field in ((path, "sha256"), (path.with_suffix(".json"), "metadata_sha256")):
                    require(file_digest(p) == item[field], "Session changed during extraction")
                    os.link(p, stage/p.name)
            os.link(args.output/"index.json", stage/"index.json")
    store.read("analyses", aid, verify=True)
    size = sum(p.stat().st_size for p in args.output.iterdir() if p.is_file())
    write_json(args.output/"eden-result.json", dict(artifactId=aid, resolvedConfig="output/resolved.json"))
    print("Verified artifact", aid, totals, "output bytes", size, flush=True)


if __name__ == "__main__":
    main()
