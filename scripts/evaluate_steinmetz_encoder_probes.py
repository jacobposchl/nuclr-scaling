"""Compare six VIS5 probe sources on frozen seed-42 single-dataset NuCLR encoders."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from scripts import evaluate_steinmetz_fixed_vis as fixed
from scripts import evaluate_steinmetz_matrix_grid as matrix
from scripts import evaluate_steinmetz_probe_sources_grid as probes
from scripts import evaluate_steinmetz_source_transfer as transfer
from scripts.evaluate_steinmetz_grid import (
    DATA, DATA_SHA, SINGLES, SPEC, VIS, all_visual, load_units, source_batches, target_data,
)
from scripts.transfer_steinmetz_vis import check


C = 0.03
PROBES = {s: (s,) for s in SINGLES}
PROBES.update(Joint=SINGLES, Steinmetz=("Steinmetz",), All=(*SINGLES, "Steinmetz"))


def steinmetz_sources(path, meta, digest):
    """Match the three E424 versions to the extractor metadata and original assignments."""
    manifest = json.loads(path.with_name("eden-artifacts.json").read_text())
    outputs = manifest["outputs"]
    for item in (path, path.with_name("summary.json")):
        record, = [r for r in outputs if r["path"] == item.name]
        check(record["kind"] == "metadata" and record["versionId"] == digest(item),
              f"Changed extraction metadata: {item.name}")
    mapping = json.loads(path.read_text())
    summary = json.loads(path.with_name("summary.json").read_text())
    check(set(mapping) == {"Steinmetz"} and set(mapping["Steinmetz"]) == set(SINGLES)
          and mapping == summary["collections"] and set(summary["sources"]) == set(SINGLES)
          and all(summary[k] == v for k, v in fixed.ENTRY.items())
          and summary["split_sha256"] == meta["source_split_sha256"],
          "Wrong Steinmetz encoder, split or source mapping")
    versions, sessions = {}, {}
    for name, receipt in mapping["Steinmetz"].items():
        aid = receipt["versionId"]
        check(receipt["collectionId"] == matrix.CROSS_COLLECTION and re.fullmatch("[0-9a-f]{64}", aid),
              "Wrong E424 collection receipt")
        plan = summary["sources"][name]
        check(plan["reference_id"] == transfer.SOURCES[name][1]
              and plan["reference"] == meta["training_cohorts"][name],
              f"Wrong {name} source assignments")
        versions[name] = aid
        sessions[name] = len(plan["selected"])
    receipts = [r for r in outputs if r["kind"] == "embeddings"]
    check(len(receipts) == len(set(versions.values())) == 3
          and {r["versionId"] for r in receipts} == set(versions.values())
          and all(r["collectionId"] == matrix.CROSS_COLLECTION
                  and all(r[k] == fixed.ENTRY[k] for k in ("seed", "epoch", "step")) for r in receipts),
          "Wrong E424 embedding receipts")
    return versions, sessions


def conditions(spec, meta, path, digest):
    if path is not None:
        versions, sessions = steinmetz_sources(path, meta, digest)
        yield "Steinmetz", fixed.ENTRY, fixed.EMBEDDINGS, fixed.COLLECTION, versions, sessions
        return
    for name, entry, _, collection, target_id in transfer.conditions(spec):
        if name not in SINGLES:
            continue
        reference = meta["conditions"][name]
        versions = reference["sources"]
        check(all(reference[k] == v for k, v in entry.items()) and reference["target_id"] == target_id
              and set(versions) == set(SINGLES) and versions[name] == transfer.SOURCES[name][1],
              f"Wrong {name} reference")
        yield name, entry, collection, target_id, versions, reference["source_sessions"]


def evaluate(batches, target, rows, splits, workers):
    """One fit per external probe, nine per probe using Steinmetz labels."""
    truth, mice = rows["area"], rows["mouse"]
    results = {}
    with threadpool_limits(limits=1), warnings.catch_warnings(), ThreadPoolExecutor(workers) as pool:
        warnings.simplefilter("error", ConvergenceWarning)
        for name, datasets in PROBES.items():
            mode = "equal_dataset_class" if len(datasets) > 1 else "pooled"
            external = [batches[s][:2] for s in datasets if s != "Steinmetz"]
            folds = splits if "Steinmetz" in datasets else [(None, None, slice(None))]
            pending = []
            for mouse, train, test in folds:
                parts = external.copy()
                if mouse is not None:
                    parts.append((target[train], truth[train]))
                args = probes.prepare(parts, target[test])
                pending.append((test, len(args[1]), pool.submit(probes.solve, *args, C, mode)))
            logits = np.full((len(truth), len(VIS)), np.nan)
            iterations, sizes = [], []
            for test, n_train, fit in pending:
                logits[test], n_iter = fit.result()
                iterations.append(n_iter)
                sizes.append(n_train)
            check(np.isfinite(logits).all(), f"Incomplete {name} predictions")
            scores = matrix.compact_scores(logits, truth, mice)
            results[name] = dict(C=C, weighting=mode, datasets=datasets, n_train=sizes,
                                 iterations=iterations, **scores)
            print(name, scores["macro_f1"], scores["macro_auroc_ovr"], flush=True)
    check(sum(len(r["iterations"]) for r in results.values()) == 22, "Incomplete VIS5 fits")
    return results


def main():
    from src.artifacts.store import ArtifactStore, file_digest, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--store", "--processed", "--source-results"):
        parser.add_argument(flag, type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--singles", action="store_true", help="VB E112, VC E214 and IBL E45")
    mode.add_argument("--steinmetz-sources", type=Path, help="E424 extractor cross-sources.json")
    args = parser.parse_args()

    meta = matrix.reference(args.source_results, file_digest)
    with np.load(args.source_results / "predictions.npz", allow_pickle=False) as saved:
        check(tuple(saved["classes"]) == VIS, "Unexpected class order")
        rows = {k: saved[k] for k in ("id", "mouse", "area", "session")}
    splits, folds = probes.mouse_folds(rows)
    check(len(splits) == 9 and len(set(rows["session"])) == meta["sessions"] == 23,
          "Unexpected held-out partitions")
    units = load_units(args.processed, file_digest)
    spec = json.loads(SPEC.read_text())
    store = ArtifactStore(args.store)
    inputs = {(DATA, DATA_SHA)}
    native = {transfer.SOURCES[s][1]: transfer.SOURCES[s][0] for s in SINGLES}
    records = {}
    for name, entry, collection, aid, versions, sessions in conditions(
            spec, meta, args.steinmetz_sources, file_digest):
        mapping = dict(spec, steinmetz={name: aid})
        data = target_data(store, entry, mapping, units, name)
        target, ids, mice, truth, unseen = all_visual(data)
        for key, values in (("id", ids), ("mouse", mice), ("area", truth),
                            ("session", [units[i]["session"] for i in ids])):
            np.testing.assert_array_equal(values, rows[key])
        batches = source_batches(store, entry, versions, meta["training_cohorts"])
        check({s: b[2] for s, b in batches.items()} == sessions, f"Changed {name} source coverage")
        inputs.add((collection, aid))
        inputs.update((native.get(v, matrix.CROSS_COLLECTION), v) for v in versions.values())
        print("Evaluating", name, flush=True)
        result = evaluate(batches, target, rows, splits, args.workers)
        seen = sorted(set(mice[~unseen].tolist())) if name == "Steinmetz" else []
        records[name] = dict(**entry, target_id=aid, sources=versions, source_sessions=sessions,
                             test_mice_in_pretraining=seen, probes=result, n_fits=22)

    expected = set(SINGLES) if args.singles else {"Steinmetz"}
    check(set(records) == expected and len(inputs) == (12 if args.singles else 5),
          "Incomplete encoder comparison or input manifest")
    summary = dict(
        classes=VIS, conditions=records, folds=folds, n_fits=22 * len(records), workers=args.workers,
        source_job=matrix.SOURCE_JOB, source_hashes=matrix.SOURCE_HASHES,
        source_split_sha256=meta["source_split_sha256"], training_cohorts=meta["training_cohorts"],
        cohort_sha256=meta["cohort_sha256"], sessions=meta["sessions"],
        cross_sources_sha256=file_digest(args.steinmetz_sources) if args.steinmetz_sources else None,
        protocol="Unweighted training-only StandardScaler. L2 multinomial newton-cg C=0.03, max_iter=1000. "
                 "Single datasets balance classes. Joint and All give equal mass to each dataset and area. "
                 "Steinmetz and All exclude each test mouse. Training sizes and iterations follow sorted mice. "
                 "Scores pool one prediction per neuron. AUROC uses softmax log odds. Within-mouse AUROC "
                 "averages valid areas then eligible mice. Confusion matrices have true labels in rows.")
    output = Path(os.environ["EDEN_OUTPUT_DIR"])
    output.mkdir(parents=True, exist_ok=True)
    path = output / "summary.json"
    path.write_text(json.dumps(summary, allow_nan=False, separators=(",", ":")) + "\n")
    write_json(output / "eden-artifacts.json", dict(
        inputs=[dict(collectionId=c, versionId=v) for c, v in sorted(inputs)],
        outputs=[dict(kind="metrics", path=path.name, versionId=file_digest(path))]))


if __name__ == "__main__":
    main()
