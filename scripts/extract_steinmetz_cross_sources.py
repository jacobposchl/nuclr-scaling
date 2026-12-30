"""Extract missing seed-42 NuCLR source means for the Steinmetz five-area matrix."""

import argparse
import json
import os
from pathlib import Path
import tempfile

from scripts.evaluate_steinmetz_source_transfer import SOURCES, SPEC, conditions
from scripts.extract_steinmetz import check, checkpoint
from scripts.steinmetz_source_probe import AREAS, DATASETS, FLAGGED, SPLIT, _source_rows
from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json
from src.datasets.allen_sessions import AllenRegistry, windows


REGISTRY = SPLIT.parents[1] / "registries/parcc_allen_ibl_probe_qc.json"
OUTPUTS = "nuclr-embeddings-steinmetz-cross-sources"
OPTIONS = dict(device="cuda", workers=4, batch_windows=64, max_batch_units=16000)


def historical_registry(path):
    # Match the original frozen heads. Leave the shared registry and sidecars untouched.
    config = json.loads(REGISTRY.read_text())
    vc = config["datasets"][DATASETS["VC"]]
    check(set(vc["session_paths"]) == {FLAGGED}, "Unexpected VC session overrides")
    del vc["session_paths"]
    write_json(path, config)
    return AllenRegistry(path)


def collection(store, aid, entry):
    recipe = store.read("collections", aid, verify=True)["recipe"]
    check(recipe["checkpoint_id"] == entry["checkpoint_id"], f"Wrong encoder: {aid}")
    check(recipe["output"] == "unit_mean" and recipe["normalization"] == "none"
          and recipe["representation"] == "encoder" and recipe["dtype"] == "bfloat16"
          and recipe["population"] == "all_source_units_grouped_by_probe_no_dropout"
          and recipe["window"]["duration_seconds"] == recipe["window"]["step_seconds"] == 20
          and recipe["window"].get("max_windows_per_session") is None,
          f"Wrong source extraction policy: {aid}")
    root = store.path("collections", aid)
    index = json.loads((root / "index.json").read_text())
    check(index["dimension"] == 256, f"Wrong feature dimension: {aid}")
    return root, index


def shards(index, name):
    return [s for s in index["sessions"]
            if s["dataset_id"] == DATASETS[name] and s["split"] == "pretrain"]


def population(rows):
    return [(r["unit_uid"], r["probe_id"], r["subject_uid"], r["brain_region"]) for r in rows]


def coverage(root, index, name, registry=None):
    """Keep whole sessions contributing any eligible unit, plus the historical VC QC check."""
    selected = {}
    for shard in shards(index, name):
        session = shard["session_id"]
        folder = root / shard["shard"]
        rows = json.loads((folder / "units.json").read_text())
        rates = [r["firing_rate_hz"] for r in rows]
        if not (name == "VC" and session == FLAGGED) and not any(
                r["brain_region"] in AREAS and r["firing_rate_hz"] > 0 for r in rows):
            continue
        times = json.loads((folder / "windows.json").read_text())
        bounds = [(w["start"], w["end"]) for w in times]
        check(len(bounds) == shard["windows"], f"Wrong window count: {session}")
        ids = population(rows)
        if registry is not None:
            desc = registry.describe(DATASETS[name], session)
            check(ids == population(desc["rows"]), f"Changed source units or order: {session}")
            check(bounds == list(windows(desc["intervals"], 20., 20.)), f"Changed windows: {session}")
        selected[session] = dict(units=len(ids), windows=len(bounds),
                                 sha256=digest([ids, rates, bounds]))
    return selected


def verify(data, name, partitions, expected, baseline, *, reduced):
    root, index = data
    if reduced:
        check(len(index["sessions"]) == len(expected), "Extra extraction shards")
        partitions = dict(partitions, pretrain=[dict(dataset_id=DATASETS[name], sessions=sorted(expected))])
    info = _source_rows(root, index, name, partitions)[2]
    check(info == dict(baseline, sessions=len(expected) if reduced else baseline["sessions"]),
          f"Changed {name} source assignments")
    check(coverage(root, index, name) == expected, f"Changed {name} population, rates or windows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--sources", nargs="+", choices=tuple(DATASETS), default=list(DATASETS))
    parser.add_argument("--plan-only", action="store_true", help="Validate and count inputs without inference")
    args = parser.parse_args()
    check(len(args.sources) == len(set(args.sources)), "Duplicate source")
    output = Path(os.environ["EDEN_OUTPUT_DIR"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    registry_path = output / "historical-registry.json"
    registry = historical_registry(registry_path)
    provenance = dict(split_sha256=file_digest(SPLIT), registry_sha256=file_digest(registry_path))
    partitions = json.loads(SPLIT.read_text())["partitions"]
    store = ArtifactStore(args.store)
    entries = {name: entry for name, entry, *_ in conditions(json.loads(SPEC.read_text()))
               if name in DATASETS}
    refs = {name: collection(store, SOURCES[name][1], entry) for name, entry in entries.items()}
    inputs = [dict(collectionId=SOURCES[name][0], versionId=SOURCES[name][1]) for name in refs]
    plans, mapping, checkpoints, receipts = {}, {}, {}, []
    implementation = implementation_stamp()

    for name in args.sources:
        root, index = refs[name]
        info = _source_rows(root, index, name, partitions)[2]
        training = sorted(s["session_id"] for s in shards(index, name))
        missing = []
        for encoder, data in refs.items():
            if encoder == name:
                continue
            if sorted(s["session_id"] for s in shards(data[1], name)) != training:
                missing.append(encoder)
        selected = coverage(root, index, name, registry if missing else None)
        for encoder, data in refs.items():
            if encoder != name and encoder not in missing:
                verify(data, name, partitions, selected, info, reduced=False)
                cid, aid = SOURCES[encoder]
                mapping.setdefault(encoder, {})[name] = dict(collectionId=cid, versionId=aid)
                print("REUSED", encoder, name, aid, flush=True)

        counts = dict(sessions=len(selected), units=sum(s["units"] for s in selected.values()),
                      unit_windows=sum(s["units"] * s["windows"] for s in selected.values()))
        print("SOURCE", name, counts, "eligible", info["n"], "missing", missing, flush=True)
        plans[name] = dict(reference=info, selected=selected, missing=missing, counts=counts)
        if not missing:
            continue
        items = []
        for encoder in missing:
            if encoder not in checkpoints:
                item = checkpoints[encoder] = checkpoint(store, entries[encoder])
                inputs.append(dict(collectionId=f"nuclr-checkpoints-{item['run_id']}",
                                   versionId=item["checkpoint_id"]))
            item = checkpoints[encoder]
            items.append(dict(item, label=f"{name.lower()}-vis5-{item['family']}-s42-e{item['epoch']}"))
        key = digest([name, provenance, selected, [i["checkpoint_id"] for i in items], implementation, OPTIONS])
        work = store.root / ".working/extraction" / f"vis5-cross-{name.lower()}-{key[:16]}"
        config = dict(registry=str(registry_path), store=str(store.root), work_directory=str(work),
                      output="unit_mean", step_seconds=20., checkpoints=items,
                      datasets=[dict(dataset_id=DATASETS[name], sessions=sorted(selected), split="pretrain")])
        write_json(output / f"extraction-{name}.json", config)
        plans[name]["work_directory"] = str(work)
        if args.plan_only:
            continue
        from src.artifacts.multi_extract import extract_many

        results = extract_many(config, **OPTIONS)
        for encoder, item, result in zip(missing, items, results, strict=True):
            check((item["label"], item["epoch"]) == (result["label"], result["epoch"]),
                  "Unexpected extraction order")
            aid = result["collection_id"]
            verify(collection(store, aid, item), name, partitions, selected, info, reduced=True)
            ref = dict(collectionId=OUTPUTS, versionId=aid)
            mapping.setdefault(encoder, {})[name] = ref
            path = item["label"] + ".json"
            stamp = {k: item[k] for k in ("seed", "epoch", "step")}
            write_json(output / path, {**result, **stamp, **counts, **provenance, "dimension": 256,
                                       "checkpoint_id": item["checkpoint_id"], "source": name,
                                       "reference_id": SOURCES[name][1],
                                       "assignment_sha256": info["assignment_sha256"]})
            receipts.append(dict(**ref, **stamp, kind="embeddings", path=path))
            print("VERIFIED", encoder, name, aid, flush=True)

    if not args.plan_only:
        check(sum(map(len, mapping.values())) == 2 * len(args.sources), "Incomplete cross-source map")
        write_json(output / "cross-sources.json", mapping)
    write_json(output / "summary.json", dict(**provenance, sources=plans, plan_only=args.plan_only,
                                             options=OPTIONS, collections=mapping))
    for path in (["summary.json"] if args.plan_only else ["summary.json", "cross-sources.json"]):
        receipts.append(dict(kind="metadata", path=path, versionId=file_digest(output / path)))
    write_json(output / "eden-artifacts.json", dict(inputs=inputs, outputs=receipts))
    print("COMPLETE", "plan" if args.plan_only else "extraction", args.sources, flush=True)


if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
    with tempfile.TemporaryDirectory(prefix="vis5-", dir="/tmp") as tmp:
        tempfile.tempdir = os.environ["TMPDIR"] = tmp
        main()
