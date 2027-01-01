"""Synthetic checks for source-held-out and limited-label VIS5 calibration."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import check_grad
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from scripts import evaluate_steinmetz_calibration as run


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(613)
        self.batches = {}
        for i, name in enumerate(run.grid.SINGLES):
            y = np.repeat(run.VIS, np.arange(5) + 1 + i)
            self.batches[name] = (self.rng.normal(size=(len(y), 12)) + i, y, 1)
        self.y = np.concatenate([b[1] for b in self.batches.values()])
        self.ds = np.concatenate([np.repeat(d, len(b[1])) for d, b in self.batches.items()])
        self.x = np.concatenate([b[0] for b in self.batches.values()])

    def test_summed_gradient_and_boundary_solution(self):
        x = self.rng.normal(size=(len(self.y), 5))
        w = run.weights(self.ds, self.y)
        args = (x, np.searchsorted(run.VIS, self.y), w)
        value = lambda p: run.objective(p, *args)[0]
        grad = lambda p: run.objective(p, *args)[1]
        self.assertLess(check_grad(value, grad, self.rng.normal(size=10)), 1e-4)
        # Each true logit is strongly negative, so zero slopes solve the constrained problem.
        labels = np.repeat(run.VIS, 4)
        anti = -10.0 * (labels[:, None] == run.VIS)
        scale, bias, pg = run.calibrate(anti, labels)
        np.testing.assert_allclose(scale, 0, atol=1e-10)
        np.testing.assert_allclose(bias, 0, atol=1e-10)
        self.assertLess(pg, run.PG_TOL)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            run.calibrate(anti[:4], labels[:4])

    def test_train_only_scalers_and_held_out_source_logits(self):
        query = self.rng.normal(size=(15, 12)) + 5
        with (patch.object(run.matrix, "N_TRAIN", len(self.y)),
              patch.object(run, "calibrate", wraps=run.calibrate) as fit):
            base, _, _ = run.source_predictions(self.batches, query, 4)
        oof, y, weights = fit.call_args.args
        np.testing.assert_array_equal(y, self.y)
        np.testing.assert_array_equal(weights, run.grid.training_weights(self.ds, self.y)[0])
        for name in (*run.grid.SINGLES, "pooled"):
            keep = self.ds != name
            ds, labels = self.ds[keep], self.y[keep]
            scaler = StandardScaler().fit(self.x[keep])
            pairs = list(zip(ds, labels, strict=True))
            w = np.array([len(pairs) / (len(set(pairs)) * pairs.count(p)) for p in pairs])
            np.testing.assert_allclose(run.weights(ds, labels), w)
            model = LogisticRegression(C=0.03, solver="newton-cg", max_iter=1000)
            model.fit(scaler.transform(self.x[keep]), labels, sample_weight=w)
            test = query if name == "pooled" else self.x[~keep]
            expected = model.decision_function(scaler.transform(test))
            np.testing.assert_allclose(base if name == "pooled" else oof[~keep], expected, atol=1e-12)

    def test_nested_draws_no_test_access(self):
        truth = np.resize(run.VIS, 900)
        mice = np.repeat([f"m{i}" for i in range(9)], 100)
        tests, plan = run.draw_plan(truth, mice)
        np.testing.assert_array_equal(plan, run.draw_plan(truth, mice)[1])
        self.assertEqual(plan.shape, (20, 9, 5, 100))
        self.assertFalse(np.array_equal(plan[0], plan[1]))
        for i, test in enumerate(tests):
            self.assertFalse(np.isin(plan[:, i], test).any())
            for j, area in enumerate(run.VIS):
                self.assertTrue(np.all(truth[plan[:, i, j]] == area))
            self.assertEqual(len(np.unique(plan[0, i])), 500)
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            run.draw_plan(truth[:200], mice[:200])

    def test_cli_aggregate_five_encoders(self):
        stub = patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}) if sys.platform == "win32" else nullcontext()
        with tempfile.TemporaryDirectory() as tmp, stub:
            self.exercise(Path(tmp))

    def exercise(self, root):
        from src.artifacts.store import file_digest, write_json

        matrix, previous, e41, output = [root / name for name in ("matrix", "previous", "e41", "out")]
        for path in (matrix, previous, e41):
            path.mkdir()
        ids = np.arange(900).astype(str)
        mice = np.repeat([f"m{i}" for i in range(9)], 100)
        truth = np.resize(run.VIS, len(ids))
        truth[np.isin(mice, ["m1", "m4"])] = "VISp"
        sessions = np.char.add("session-", mice)
        units = {i: dict(session=s) for i, s in zip(ids, sessions, strict=True)}
        rows = dict(id=ids, area=truth, mouse=mice, session=sessions)
        np.savez(matrix / "predictions.npz", **rows)
        spec = json.loads(run.grid.SPEC.read_text())
        refs, extra = run.grid.joint_e41_plan(spec)
        _, weights = run.grid.training_weights(self.ds, self.y)
        common = dict(classes=list(run.VIS), cohort_sha256="cohort", source_split_sha256="split",
                      sessions=9, weights=json.loads(json.dumps(weights)),
                      training_cohorts={d: dict(assignment_sha256=d) for d in run.grid.SINGLES})
        records, queries = {}, {}
        for name, entry, _, _, target_id in [*run.transfer.conditions(spec), *extra]:
            x = self.rng.normal(size=(len(ids), 12))
            queries[entry["checkpoint_id"]] = x
            with patch.object(run.grid, "GRID", (run.SETTING,)):
                _, _, [(_, _, logits, n_iter)] = run.grid.fit_grid(self.x, self.y, self.ds, x, 1)
            score = dict(run.scores(logits, truth, mice), C=run.SETTING[0], weighting=run.SETTING[1])
            variants = [dict() for _ in run.grid.GRID]
            variants[run.grid.GRID.index(run.SETTING)] = score
            record = dict(target_id=target_id, checkpoint_id=entry["checkpoint_id"], variants=variants)
            if entry["epoch"] == 41:
                write_json(e41 / "summary.json", dict(**common, **record, source_id=refs["Joint", "VB"][1]))
                np.savez(e41 / "predictions.npz", **rows, logits=np.stack([logits] * len(variants)),
                         C=[c for c, _ in run.grid.GRID], weighting=[mode for _, mode in run.grid.GRID])
            else:
                versions = {d: (run.transfer.SOURCES[name][1] if d == name or name == "Joint"
                                or (name, d) == ("IBL", "VB") else name + d) for d in run.grid.SINGLES}
                records[name] = dict(**record, sources=versions, source_sessions=dict.fromkeys(versions, 1))
        meta = dict(**common, conditions=records)
        write_json(previous / "summary.json", meta)
        args = ["run", "--store", str(root), "--processed", str(root), "--matrix-results", str(matrix),
                "--grid-results", str(previous), "--e41-results", str(e41), "--workers", "2"]

        def target(store, entry, mapping, units, name):
            return queries[entry["checkpoint_id"]], ids, mice, truth, None

        with (patch.object(sys, "argv", args), patch.dict(os.environ, EDEN_OUTPUT_DIR=str(output)),
              patch.object(run, "GRID_SHA", file_digest(previous / "summary.json")),
              patch.object(run, "E41_SHA", file_digest(e41 / "summary.json")),
              patch.object(run, "E41_PRED", file_digest(e41 / "predictions.npz")),
              patch.object(run.matrix, "N_TRAIN", len(self.y)),
              patch.object(run.matrix, "reference", return_value=meta),
              patch.object(run.grid, "source_batches", return_value=self.batches),
              patch.object(run.grid, "target_data", side_effect=target),
              patch.object(run.grid, "all_visual", side_effect=lambda data: data),
              patch.object(run.grid, "load_units", return_value=units),
              patch.object(run, "REPEATS", 2)):
            run.main()
        summary = json.loads((output / "summary.json").read_text())
        self.assertEqual(set(summary["conditions"]), {"VB", "VC", "IBL", "Joint_E14", "Joint_E41"})
        self.assertEqual(len(summary["eligible_mice"]), 7)
        self.assertLess((output / "summary.json").stat().st_size, 60 * 1024)
        for record in summary["conditions"].values():
            self.assertEqual(record["baseline"]["n"], len(ids))
            self.assertTrue(np.all(np.array(record["C"]["scale"]) >= 0))
            self.assertLess(record["C"]["max_pg"], run.PG_TOL)
            for k in run.BUDGETS:
                item = record["D"][str(k)]
                self.assertEqual(np.sum(item["summed_confusion"]), 2 * len(ids))
                self.assertAlmostEqual(np.mean(item["per_mouse_mean_auroc"]), item["mean"][run.METRICS[2]])
                for metric, values in item["draws"].items():
                    self.assertAlmostEqual(item["mean"][metric], np.mean(values))
                    self.assertAlmostEqual(item["sd"][metric], np.std(values, ddof=1))
                self.assertLess(item["max_pg"], run.PG_TOL)
        receipts = json.loads((output / "eden-artifacts.json").read_text())
        self.assertEqual(len(receipts["inputs"]), 16)
        self.assertEqual(receipts["outputs"][0]["versionId"], file_digest(output / "summary.json"))
        self.assertEqual({p.name for p in output.iterdir()}, {"summary.json", "eden-artifacts.json"})
