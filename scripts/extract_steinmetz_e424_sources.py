"""Extract VIS5 source means with the frozen seed-42 Steinmetz-only E424 encoder."""

import argparse
import json
import os
from pathlib import Path
import tempfile

from scripts import extract_steinmetz_cross_sources as cross
from scripts.evaluate_steinmetz_fixed_vis import ENTRY
from scripts.evaluate_steinmetz_only import CHECKPOINTS
from src.artifacts.store import digest, file_digest, implementation_stamp, write_json


def main():
    from src.artifacts.multi_extract import extract_many

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    args = parser.parse_args()
    output = Path(os.environ["EDEN_OUTPUT_DIR"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    store = cross.ArtifactStore(args.store)
    encoder = cross.checkpoint(store, dict(ENTRY, family="steinmetz-only"))
    stamp = {k: ENTRY[k] for k in ("seed", "epoch", "step")}
    inputs = [dict(collectionId=CHECKPOINTS, versionId=ENTRY["checkpoint_id"])]
    registry_path = output / "historical-registry.json"
    registry = cross.historical_registry(registry_path)
    provenance = dict(split_sha256=file_digest(cross.SPLIT), registry_sha256=file_digest(registry_path))
    partitions = json.loads(cross.SPLIT.read_text())["partitions"]
    entries = {name: entry for name, entry, *_ in cross.conditions(json.loads(cross.SPEC.read_text()))}
    implementation = implementation_stamp()
    plans, sources, receipts = {}, {}, []

    for name, dataset in cross.DATASETS.items():
        collection, reference = cross.SOURCES[name]
        inputs.append(dict(collectionId=collection, versionId=reference))
        root, index = cross.collection(store, reference, entries[name])
        info = cross._source_rows(root, index, name, partitions)[2]
        selected = cross.coverage(root, index, name, registry)
        counts = dict(sessions=len(selected), units=sum(s["units"] for s in selected.values()),
                      unit_windows=sum(s["units"] * s["windows"] for s in selected.values()))
        print("SOURCE", name, counts, "eligible", info["n"], flush=True)
        label = f"{name.lower()}-vis5-steinmetz-only-s42-e424"
        key = digest([name, provenance, reference, selected, ENTRY, implementation, cross.OPTIONS])
        work = store.root / ".working/extraction" / f"{label}-{key[:16]}"
        config = dict(registry=str(registry_path), store=str(store.root), work_directory=str(work),
                      output="unit_mean", step_seconds=20., checkpoints=[dict(encoder, label=label)],
                      datasets=[dict(dataset_id=dataset, sessions=sorted(selected), split="pretrain")])
        write_json(output / f"extraction-{name}.json", config)
        result, = extract_many(config, **cross.OPTIONS)
        cross.check((result["label"], result["epoch"]) == (label, ENTRY["epoch"]),
                    "Unexpected extraction result")
        aid = result["collection_id"]
        cross.verify(cross.collection(store, aid, ENTRY), name, partitions, selected, info, reduced=True)
        sources[name] = dict(collectionId=cross.OUTPUTS, versionId=aid)
        plans[name] = dict(reference_id=reference, reference=info, selected=selected, counts=counts,
                           work_directory=str(work))
        path = label + ".json"
        write_json(output / path, {**result, **ENTRY, **counts, **provenance, "dimension": 256,
                                   "source": name, "reference_id": reference,
                                   "assignment_sha256": info["assignment_sha256"]})
        receipts.append(dict(**sources[name], **stamp, kind="embeddings", path=path))
        print("VERIFIED", "Steinmetz", name, aid, flush=True)

    cross.check(len({s["versionId"] for s in sources.values()}) == 3, "Expected three distinct collections")
    mapping = {"Steinmetz": sources}
    write_json(output / "cross-sources.json", mapping)
    write_json(output / "summary.json", dict(**ENTRY, **provenance, sources=plans, options=cross.OPTIONS,
                                             collections=mapping))
    for path in ("summary.json", "cross-sources.json"):
        receipts.append(dict(kind="metadata", path=path, versionId=file_digest(output / path)))
    write_json(output / "eden-artifacts.json", dict(inputs=inputs, outputs=receipts))
    print("COMPLETE", "Steinmetz", list(sources), flush=True)


if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
    with tempfile.TemporaryDirectory(prefix="vis5-", dir="/tmp") as tmp:
        tempfile.tempdir = os.environ["TMPDIR"] = tmp
        main()
