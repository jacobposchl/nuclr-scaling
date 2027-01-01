"""Exercise all four source-only VIS5 sweeps with synthetic features and known baselines."""
from contextlib import nullcontext
import csv
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np

from scripts import evaluate_steinmetz_matrix_grid as driver
from scripts import evaluate_steinmetz_grid as grid


class MatrixGridTest(unittest.TestCase):
    def test_source_checks_reject_unverified_matrix(self):
        with self.assertRaisesRegex(ValueError, "Changed matrix summary"):
            driver.reference(Path("."), lambda _: "other")

    def test_all_64_settings(self):
        stub = patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}) if sys.platform == "win32" else nullcontext()
        with tempfile.TemporaryDirectory() as temp, stub:
            self.exercise(Path(temp))

    def exercise(self, root):
        from scripts.decode_pretrain_eval_cosmos import fit_logreg
        from src.artifacts.store import file_digest

        rng = np.random.default_rng(43)
        labels = np.concatenate([np.repeat(grid.VIS, np.arange(5) + n) for n in (9, 6, 3)])
        sources = np.repeat(grid.SINGLES, [55, 40, 25])
        ids = np.arange(90).astype(str)
        mice = (np.arange(len(ids)) % 9).astype(str)
        truth = np.resize(grid.VIS, len(ids))
        truth[np.isin(mice, ("1", "2"))] = "VISp"
        sessions = np.char.add("session-", mice)
        units = {i: dict(session=s) for i, s in zip(ids, sessions, strict=True)}
        pred = dict(classes=grid.VIS, id=ids, mouse=mice, area=truth, session=sessions)
        spec = json.loads(grid.SPEC.read_text())
        records, batches, targets = {}, {}, {}
        for encoder, entry, _, _, target_id in driver.transfer.conditions(spec):
            x = rng.normal(size=(len(labels), 12))
            query = rng.normal(size=(len(ids), 12)) + 2
            versions = {d: (driver.transfer.SOURCES[encoder][1]
                            if encoder in ("Joint", d) or (encoder, d) == ("IBL", "VB")
                            else encoder + d) for d in grid.SINGLES}
            batches[encoder] = {d: (x[sources == d], labels[sources == d], 1) for d in grid.SINGLES}
            targets[encoder] = (query, ids, mice, truth, None)
            original = fit_logreg(x, labels, np.asarray(grid.VIS))
            logits = original.decision_function(query)
            scores, calls = grid.bias.scores(logits, truth, mice)
            pred[encoder + "_Pooled"] = calls
            pred[encoder + "_Pooled_logits"] = logits
            probe = dict(datasets=grid.SINGLES, n_train=len(labels), archived=encoder == "Joint", scores=scores)
            records[encoder] = dict(**entry, sources=versions, target_id=target_id, probes=dict(Pooled=probe),
                                    source_sessions=dict.fromkeys(grid.SINGLES, 1))
        meta = dict(classes=grid.VIS, conditions=records, source_split_sha256=file_digest(grid.SPLIT),
                    cohort_sha256=grid.bias.ALL_SHA, sessions=9, training_cohorts={},
                    probe=dict(scaler="source-only StandardScaler", class_weight="balanced",
                               C=1, penalty="l2", solver="newton-cg", max_iter=1000))
        (root / "summary.json").write_text(json.dumps(meta))
        np.savez(root / "predictions.npz", **pred)
        hashes = {name: file_digest(root / name) for name in driver.SOURCE_HASHES}

        def read(store, entry, versions, expected, *, joint):
            name, = [k for k, r in records.items() if r["checkpoint_id"] == entry["checkpoint_id"]]
            self.assertEqual(versions, records[name]["sources"])
            self.assertEqual(joint, name == "Joint")
            return batches[name]

        def target(store, entry, mapping, units, name):
            self.assertEqual(mapping["steinmetz"][name], records[name]["target_id"])
            return targets[name]

        output = root / "out"
        args = ["run", "--store", str(root), "--processed", str(root), "--source-results", str(root)]
        with (patch.object(sys, "argv", args), patch.dict(os.environ, EDEN_OUTPUT_DIR=str(output)),
              patch.object(driver, "SOURCE_HASHES", hashes), patch.object(driver, "N_TRAIN", len(labels)),
              patch.object(grid, "source_batches", side_effect=read) as loader,
              patch.object(grid, "load_units", return_value=units),
              patch.object(grid, "target_data", side_effect=target),
              patch.object(grid, "all_visual", side_effect=lambda data: data)):
            driver.main()
            self.assertEqual(loader.call_count, 4)
            # The same number of target neurons in a different order is not the same evaluation.
            with self.assertRaises(AssertionError):
                driver.evaluate(None, spec, units, meta, dict(pred, id=ids[::-1]),
                                next(driver.transfer.conditions(spec)), 1)

        summary = json.loads((output / "summary.json").read_text())
        self.assertEqual(summary["workers"], 8)
        for name, record in records.items():
            result = summary["conditions"][name]
            self.assertEqual(result["baseline_matched_calls"], len(ids))
            self.assertLess(result["baseline_max_logit_difference"], 1e-7)
            variants = result["variants"]
            self.assertEqual([(v["C"], v["weighting"]) for v in variants], list(grid.GRID))
            self.assertEqual(variants[0]["confusion"], record["probes"]["Pooled"]["scores"]["confusion"])
            for v in variants:
                self.assertEqual(v["within_mouse_auroc_n"], 7)
                self.assertEqual(np.sum(v["confusion"]), len(ids))
                self.assertAlmostEqual(np.mean(list(v["auroc_ovr"].values())), v["macro_auroc_ovr"])
                valid = [x for x in v["per_mouse"].values() if x is not None]
                self.assertAlmostEqual(np.mean(valid), v["within_mouse_macro_auroc_ovr"])
        with (output / "scores.csv").open(newline="") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 64)
        self.assertEqual({p.name for p in output.iterdir()}, {"summary.json", "scores.csv", "eden-artifacts.json"})
        receipts = json.loads((output / "eden-artifacts.json").read_text())
        self.assertEqual(len(receipts["inputs"]), 14)
        for item in receipts["outputs"]:
            self.assertEqual(file_digest(output / item["path"]), item["versionId"])
