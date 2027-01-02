"""Compare seed-42 Joint and Joint OT transfer at E8 with the matched E41 run.

Run as a module on a Betty CPU node. Reuse all valid original Joint sessions.
The one replacement and the OT collection use the same CPU inference settings.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import tempfile
import time


E8 = {
    "joint": "701a9c60fde8eacadfc7738b927bfe7065b99d62e3ba2b527dcffe2d53e435bd",
    "ot": "c521a4e7b2f5ff639350045d48ace970fab1d685bfb83515b00901779c1b4171",
}
ORIGINAL = "32f820172c28b286c09b1361119d3e9b69d8e9a5f2fe2fe0f27bb5b486e48c07"
E41_COLLECTIONS = {
    "joint": "2bbb9c05fbd7ee1a3a08d8093e603e8af04df29a614939fde4fe0d7773cb7d7b",
    "ot": "7707b66f21375be9a58c019576df5694f221d134b5e84ee9b2942f69f1201ce7",
}
REFERENCE_VERSION = "9fadc0bcea6f3c42c6c5c8c883b2962a700f3174c5153cc16c1ac370d367cdcb"
REPAIR = "816200189"
OPTIONS = dict(device="cpu", workers=1, batch_windows=1, max_batch_units=4000)


def check(ok, why):
    if not ok:
        raise ValueError(why)


def panel_scores(rows):
    """Exclude the IBL and pooled training probes from the original full report."""
    expected = {(t, s, d) for t in ("sst_vip", "visual_area")
                for s in ("VB", "VC") for d in ("VB", "VC")}
    selected = {}
    for r in rows:
        key = tuple(r[k] for k in ("task", "source", "target"))
        if key in expected:
            check(key not in selected, "Duplicate score")
            check(all(0 <= r[m] <= 1 for m in ("macro_f1", "auroc")), "Invalid metric")
            selected[key] = r
    check(selected.keys() == expected, "Incomplete VB/VC comparison")
    return selected


def compare(early, final):
    panels = [panel_scores(report[k]["classification"])
              for report in (early, final) for k in ("joint", "ot")]
    rows = []
    for key in sorted(panels[0]):
        values = [p[key] for p in panels]
        for field in ("n_train", "n_test", "train_mice", "test_mice"):
            check(len({r[field] for r in values}) == 1, f"Changed {field} for {key}")
        for metric in ("macro_f1", "auroc"):
            a, b, c, d = [r[metric] for r in values]
            def sign(x):
                return (x > 0) - (x < 0)
            rows.append(dict(task=key[0], source=key[1], target=key[2], metric=metric,
                             joint_e8=a, ot_e8=b, joint_e41=c, ot_e41=d,
                             delta_e8=b-a, delta_e41=d-c, same_direction=sign(b-a) == sign(d-c)))
    return rows


def extract_replacement(config):
    from src.artifacts.multi_extract import extract_many
    return extract_many(config, **OPTIONS)[0]["collection_id"]


def metadata(store, cid, checkpoint):
    """Verify the published files, then identify each Allen session and its windows."""
    from scripts.eval_joint_epoch import VB, VC, transfer
    folder = store.path("collections", cid)
    manifest = store.read("collections", cid)
    recipe = manifest["recipe"]
    check(recipe["checkpoint_id"] == checkpoint, "Collection checkpoint mismatch")
    w = recipe["window"]
    check(recipe["representation"] == "encoder" and recipe["normalization"] == "none"
          and w["duration_seconds"] == w["step_seconds"] == 20
          and not w.get("cover_interval_end") and w.get("max_windows_per_session") is None,
          "Incorrect extraction method")
    sessions = json.loads((folder / "index.json").read_text())["sessions"]
    selected = [r for r in sessions if r["dataset_id"] in (VB, VC)]
    transfer._sessions(selected, allen_only=True)
    result = {}
    for r in selected:
        result[r["dataset_id"], r["session_id"], r["split"]] = tuple(
            manifest["files"][r["shard"] + "/" + file] for file in ("units.json", "windows.json"))
    selected.sort(key=lambda r: (r["dataset_id"], r["session_id"]))
    return result, selected, recipe


def cpu_parity(store, rows, patch, selected):
    """Check the numerical effect of CPU inference without selecting on the outcome."""
    import h5py
    import numpy as np

    def read(directory, session):
        with h5py.File(directory / session["shard"] / "embeddings.h5", "r") as f:
            return f["unit_mean"][:].astype(float)

    stats = {}
    for sample in selected:
        if sample["split"] != "eval":
            continue
        dataset = sample["dataset_id"]
        original, = [r for r in rows if r["dataset_id"] == dataset
                     and r["session_id"] == sample["session_id"]]
        check(dict(sample, shard=original["shard"]) == original, "Parity session mismatch")
        x = read(store.path("collections", ORIGINAL), original)
        y = read(patch, sample)
        denom = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
        check((denom > 0).all(), "Invalid reference embedding norms")
        cos = np.einsum("ij,ij->i", x, y) / denom
        stats[dataset] = dict(session=sample["session_id"], units=len(x),
                              median_cosine=float(np.median(cos)), p05_cosine=float(np.quantile(cos, .05)))
    check(len(stats) == 2, "Expected one CPU parity session per dataset")
    return stats


def corrected_joint(store, base, replacement):
    """Publish a derived view by hard link. Never change a historical collection."""
    from src.artifacts.store import write_json
    from scripts.eval_joint_epoch import VC
    rows, old = base
    patch = store.path("collections", replacement)
    spec = store.read("collections", replacement)["recipe"]
    selected = json.loads((patch / "index.json").read_text())["sessions"]
    parity = cpu_parity(store, rows, patch, selected)
    revised, = [r for r in selected if r["split"] == "pretrain"]
    check(spec["checkpoint_id"] == E8["joint"] and revised["dataset_id"] == VC
          and revised["session_id"] == REPAIR and revised["split"] == "pretrain",
          "Wrong replacement recording")
    sources = [s for s in old["sources"] if s["dataset_id"] in {r["dataset_id"] for r in rows}]
    vc, = [s for s in sources if s["dataset_id"] == VC]
    patch_source, = [s for s in spec["sources"] if s["dataset_id"] == VC]
    patch_file, = [f for f in patch_source["files"] if f["session_id"] == REPAIR]
    vc["spec"] = patch_source["spec"]
    vc["files"] = [patch_file if f["session_id"] == REPAIR else f for f in vc["files"]]
    recipe = dict(operation="repaired_allen_panel_v1", sources=sources, checkpoint_id=E8["joint"],
                  original=ORIGINAL, replacement=replacement, window=old["window"],
                  population=old["population"], normalization="none", representation="encoder",
                  device="mixed", dtype="bfloat16", output="unit_mean",
                  selection=[{k: r[k] for k in ("session_id", "dataset_id", "split")} for r in rows])
    parents = [dict(kind="collections", id=c) for c in (ORIGINAL, replacement)]
    with store.build("collections", recipe, "joint-e8-allen-repaired", parents) as (stage, cid):
        if stage is not None:
            for row in rows:
                src = store.path("collections", ORIGINAL) / row["shard"]
                if row["dataset_id"] == VC and row["session_id"] == REPAIR:
                    check(dict(revised, shard=row["shard"]) == row, "Changed repaired session shape")
                    src = patch / revised["shard"]
                dest = stage / row["shard"]
                dest.mkdir()
                for name in ("units.json", "windows.json", "embeddings.h5"):
                    os.link(src / name, dest / name)
            write_json(stage / "index.json", dict(sessions=rows, dimension=256))
    return cid, parity

def run(args):
    from scripts import eval_joint_epoch as epoch, run_joint_ot_eval as reference
    from scripts.prepare_joint_ot import REGISTRY_SHA, SPLIT_SHA
    from src.artifacts.lifecycle import atomic_json
    from src.artifacts.parallel_extract import extract_many_parallel
    from src.artifacts.store import ArtifactStore, digest, file_digest
    from src.datasets.allen_sessions import AllenRegistry

    start = time.monotonic()
    check(os.environ.get("SLURM_JOB_PARTITION") in ("genoa-std-mem", "genoa-lrg-mem")
          and re.fullmatch("[0-9a-f]{32}", os.environ["EDEN_JOB_ID"]), "Expected a Betty CPU job")
    check(2 * (args.processes + 1) <= int(os.environ["SLURM_CPUS_PER_TASK"]) and args.processes > 0,
          "Worker count exceeds allocation")
    store = ArtifactStore(args.store)
    out = Path(os.environ["EDEN_OUTPUT_DIR"])
    args.registry = reference.REGISTRY
    args.vc_labels = store.path("analyses", epoch.LABEL_ID) / "labels.csv"
    args.atlas = store.root / ".working/cache/ibl_atlas_regions/allen_structure_tree.csv"
    args.workers = 4
    repair_file = AllenRegistry(args.registry).path(epoch.VC, REPAIR)
    files = {reference.SPLIT: SPLIT_SHA, args.registry: REGISTRY_SHA,
             repair_file: "ee5c2cd6d3fed168c624a14a0238b269a7ada1f1f38afafd6b920d043628ad09",
             args.vc_labels: epoch.LABEL_SHA256,
             args.atlas: "63654b8d35c7c1b5665636b645da774776ee8263658192f5dca1e815095e9147"}
    check(all(file_digest(p) == h for p, h in files.items()), "Changed split, registry, repair or labels")
    final_version = file_digest(args.reference)
    check(final_version == REFERENCE_VERSION, "Unrecognized E41 evaluation")
    final = json.loads(args.reference.read_text())
    check(final["stage"] == "complete" and final["collections"] == E41_COLLECTIONS
          and final["checkpoints"] == reference.CHECKPOINTS, "Incomplete E41 evaluation")
    expected = None
    for key, cid in E41_COLLECTIONS.items():
        prior = final["transfer"][key]
        check(prior["vc_labels_sha256"] == epoch.LABEL_SHA256 and prior["collection_id"] == cid,
              "E41 probe inputs differ")
        panel_scores(prior["classification"])
        current, _, _ = metadata(store, cid, reference.CHECKPOINTS[key])
        check(expected is None or current == expected, "Different E41 cohorts")
        expected = current
    old_meta, rows, old_recipe = metadata(store, ORIGINAL, E8["joint"])
    changed = {k for k in expected if old_meta[k] != expected[k]}
    check(changed == {(epoch.VC, REPAIR, "pretrain")}, "Unexpected cached data differences")
    registry = AllenRegistry(args.registry)
    for source in old_recipe["sources"]:
        if source["dataset_id"] not in (epoch.VB, epoch.VC):
            continue
        for f in source["files"]:
            if f["session_id"] == REPAIR:
                continue
            path = registry.path(source["dataset_id"], f["session_id"]).resolve(strict=True)
            stat = path.stat()
            check((str(path), stat.st_size, stat.st_mtime_ns) == (f["path"], f["size"], f["mtime_ns"]),
                  f"Changed source for cached {path.name}")
    work = store.root / ".working/early-allen-cpu" / args.work_id
    split = json.loads(reference.SPLIT.read_text())
    configs = {}
    for key, cid in E8.items():
        model = store.checkpoint_path(cid, verify=True)
        training = store.read("checkpoints", cid)["recipe"]["training"]
        check((training["config"]["seed"], training["completed_epochs"], training["train_step"]) ==
              (42, 8, 29264), "Unexpected E8 checkpoint")
        subset = epoch.allen_panel(split) if key == "ot" else [
            dict(dataset_id=epoch.VC, sessions=[REPAIR], split="pretrain")]
        if key == "joint":
            for dataset in (epoch.VB, epoch.VC):
                sid = min(r["session_id"] for r in rows if r["dataset_id"] == dataset and r["split"] == "eval")
                subset.append(dict(dataset_id=dataset, sessions=[sid], split="eval"))
        configs[key] = dict(registry=str(args.registry), datasets=subset, store=str(store.root),
                            work_directory=str(work / key), step_seconds=20, output="unit_mean",
                            cpu_dtype="bfloat16", checkpoints=[dict(label=key + "-e8", epoch=8,
                                checkpoint_id=cid, path=str(model), rate_separation=False)])
    print("CPU verified E41 reference and inputs. OT 161 sessions, Joint 1 repair and 2 parity checks.",
          flush=True)
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as executor:
        future = executor.submit(extract_replacement, configs["joint"])
        product, = extract_many_parallel(configs["ot"], gpu_count=args.processes, **OPTIONS)
        patch = future.result()
    inference_seconds = time.monotonic()-start
    joint, parity = corrected_joint(store, (rows, old_recipe), patch)
    ids = dict(joint=joint, ot=product["collection_id"])
    reports = {}
    for key, cid in ids.items():
        actual, _, _ = metadata(store, cid, E8[key])
        check(actual == expected, "Units or windows differ from E41")
        folder = out / key
        folder.mkdir(exist_ok=True)
        args.checkpoint_id = E8[key]
        reports[key] = epoch.score(store, cid, args, folder)
    check(reports["joint"]["cohort_sha256"] == reports["ot"]["cohort_sha256"], "Different E8 cohorts")
    check(all(file_digest(p) == h for p, h in files.items()) and file_digest(args.reference) == final_version,
          "Inputs changed during execution")
    summary = dict(stage="complete", seed=42, early_step=29264, final_step=149978,
                   checkpoints=E8, collections=ids, repaired_session=patch,
                   cached_joint=ORIGINAL, cpu_parity=parity,
                   reference_version=final_version, reference_collections=E41_COLLECTIONS,
                   metadata_digest=digest(sorted(expected.items())), early=reports,
                   comparison=compare(reports, final["transfer"]), seconds=time.monotonic()-start,
                   inference_and_validation_seconds=inference_seconds,
                   input_hashes={p.name: h for p, h in files.items()}, options=OPTIONS,
                   processes=args.processes, cpu_dtype="bfloat16")
    path = out / "summary.json"
    atomic_json(path, summary)
    inputs = [dict(collectionId=c, versionId=v) for c, v in [
        ("nuclr-checkpoints-gy8rikh7", E8["joint"]),
        ("nuclr-joint-ot-e41-s42-checkpoints", E8["ot"]),
        ("nuclr-art-betty-extract", ORIGINAL),
        ("nuclr-art-ws-vc-optotag", epoch.LABEL_ID)]]
    version = file_digest(path)
    atomic_json(out / "eden-artifacts.json", dict(inputs=inputs, outputs=[
        dict(kind="analysis", path=path.name, versionId=version, seed=42, step=29264, epoch=8)]))
    print("CPU completed matched E8 vs E41 comparison", version, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--processes", type=int, required=True)
    parser.add_argument("--work-id", required=True)
    args = parser.parse_args()
    check(re.fullmatch("[a-z0-9-]{1,80}", args.work_id), "Invalid workspace name")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "TORCHINDUCTOR_COMPILE_THREADS"):
        os.environ[name] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["NUCLR_INDEXED_WINDOWS"] = "1"
    with tempfile.TemporaryDirectory(prefix="early-", dir="/tmp") as tmp:
        tempfile.tempdir = os.environ["TMPDIR"] = tmp
        run(args)
