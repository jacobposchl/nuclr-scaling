"""Check the Joint E41 source sweep against independent training-only sklearn probes."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler

from scripts import evaluate_steinmetz_probe_sources_grid as study


class ProbeSourcesGridTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(92)
        self.batches = {}
        for i, name in enumerate(study.grid.SINGLES):
            y = np.repeat(study.VIS, np.arange(5) + i + 2)
            self.batches[name] = rng.normal(size=(len(y), 8)) + i, y, 1
        mice = np.repeat(np.arange(9).astype(str), 10)
        truth = np.resize(study.VIS, len(mice))
        truth[mice == "1"] = "VISp"
        truth[mice == "2"] = "VISrl"
        self.rows = dict(id=(100 + np.arange(len(mice))).astype(str), area=truth,
                         mouse=mice, session=np.char.add("s", mice))
        self.target = rng.normal(size=(len(mice), 8)) + mice.astype(float)[:, None]

    def test_reject_missing_cells_and_crossed_sessions(self):
        parts = [v[:2] for v in self.batches.values()]
        with self.assertRaisesRegex(ValueError, "dataset/area"):
            study.prepare(parts + [(self.target[:4], self.rows["area"][:4])], self.target)
        self.rows["session"][0] = "s1"
        with self.assertRaisesRegex(ValueError, "Session crosses"):
            study.mouse_folds(self.rows)
        self.rows["area"][self.rows["mouse"] != "0"] = "VISam"
        with self.assertRaisesRegex(ValueError, "Missing training"):
            study.mouse_folds(self.rows)

    @staticmethod
    def independent(parts, query, c, equal=False):
        x = np.vstack([x for x, _ in parts])
        y = np.concatenate([labels for _, labels in parts])
        scaler = StandardScaler().fit(x)
        weights = None
        if equal:
            pairs = [(i, label) for i, (_, labels) in enumerate(parts) for label in labels]
            weights = np.array([len(y) / (20 * pairs.count(cell)) for cell in pairs])
        model = LogisticRegression(C=c, solver="newton-cg", max_iter=1000,
                                   class_weight=None if equal else "balanced")
        model.fit(scaler.transform(x), y, sample_weight=weights)
        return model.decision_function(scaler.transform(query))

    def test_cli_scores_and_receipt(self):
        if sys.platform == "win32":
            self.enterContext(patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}))
        from src.artifacts.store import file_digest

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        out = root / "out"
        grid = study.grid
        sources, [(_, entry, _, _, target_id)] = grid.joint_e41_plan(json.loads(grid.SPEC.read_text()))
        source_id = sources["Joint", "VB"][1]
        ids, truth, mice = (self.rows[k] for k in ("id", "area", "mouse"))
        units = {i: dict(session=s) for i, s in zip(ids, self.rows["session"], strict=True)}
        probes, saved = {}, {}
        for name, batch in self.batches.items():
            logits = self.independent([batch[:2]], self.target, 1)
            scores, calls = grid.bias.scores(logits, truth, mice)
            probes[name] = dict(scores=scores)
            saved["Joint_" + name] = calls
            saved["Joint_" + name + "_logits"] = logits
        np.savez(root / "predictions.npz", **saved)
        joint = dict(**entry, target_id=target_id, sources=dict.fromkeys(grid.SINGLES, source_id), probes=probes)
        meta = dict(conditions=dict(Joint=joint), training_cohorts={}, sessions=9,
                    source_split_sha256=file_digest(grid.SPLIT),
                    probe=dict(scaler="source-only StandardScaler", class_weight="balanced",
                               C=1, penalty="l2", solver="newton-cg", max_iter=1000))
        (root / "summary.json").write_text(json.dumps(meta))
        args = ["run", "--store", str(root), "--processed", str(root), "--source-results", str(root),
                "--workers", "16"]
        with (patch.object(sys, "argv", args), patch.dict(os.environ, EDEN_OUTPUT_DIR=str(out)),
              patch.object(grid.bias, "load_source", return_value=(self.rows, None, None)),
              patch.object(grid, "load_units", return_value=units), patch.object(grid, "target_data"),
              patch.object(grid, "all_visual", return_value=(self.target, ids, mice, truth, None)),
              patch.object(grid, "source_batches", return_value=self.batches) as loader):
            study.main()
            self.assertTrue(loader.call_args.kwargs["joint"])
            self.check_order_cli(args, root, target_id)
            self.assertEqual(loader.call_count, 1)

        self.assertEqual({p.name for p in out.iterdir()}, {"summary.json", "eden-artifacts.json"})
        receipt = json.loads((out / "eden-artifacts.json").read_text())
        self.assertEqual({x["versionId"] for x in receipt["inputs"]}, {grid.DATA_SHA, target_id, source_id})
        artifact, = receipt["outputs"]
        self.assertEqual(artifact["versionId"], file_digest(out / "summary.json"))
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["n_fits"], 240)
        self.assertEqual(summary["workers"], 16)
        for name in grid.SINGLES:
            self.assertEqual(summary["baselines"][name]["matched_calls"], len(ids))
        variants = {(v["source"], v["C"], v["weighting"]): v for v in summary["variants"]}
        expected = {(s, c, "pooled") for s in (*grid.SINGLES, "Steinmetz", "All") for c in grid.CS}
        expected.update(("All", c, "equal_dataset_class") for c in grid.CS)
        self.assertEqual(set(variants), expected)
        for (source, c, mode), v in variants.items():
            self.assertEqual(len(v["iterations"]), 1 if source in grid.SINGLES else 9)
            self.assertLess(max(v["iterations"]), 1000)
            self.assertEqual(np.sum(v["confusion"]), len(ids))
            self.assertEqual(v["within_mouse_auroc_n"], 7)
            self.assertAlmostEqual(np.mean([x for x in v["mouse_aurocs"] if x is not None]),
                                   v["within_mouse_macro_auroc_ovr"])
            self.assertAlmostEqual(np.mean(list(v["auroc_ovr"].values())), v["macro_auroc_ovr"])
            if source in grid.SINGLES or c not in (1, 0.0001):
                continue
            logits = np.empty((len(ids), len(study.VIS)))
            for mouse in np.unique(mice):
                test = mice == mouse
                parts = [b[:2] for b in self.batches.values()] if source == "All" else []
                parts.append((self.target[~test], truth[~test]))
                logits[test] = self.independent(parts, self.target[test], c, mode == "equal_dataset_class")
            calls = np.asarray(study.VIS)[logits.argmax(1)]
            np.testing.assert_array_equal(v["confusion"], confusion_matrix(truth, calls, labels=study.VIS))
            probabilities = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
            self.assertAlmostEqual(v["macro_auroc_ovr"], roc_auc_score(truth, probabilities, multi_class="ovr"))

    def check_order_cli(self, args, root, target_id):
        from src.artifacts.store import file_digest

        out = root / "order"
        ids, truth, mice = (self.rows[k] for k in ("id", "area", "mouse"))
        order = np.random.default_rng(44).permutation(len(ids))
        data = self.target[order], ids[order], mice[order], truth[order], None, None
        with (patch.object(sys, "argv", [*args[:-1], "5", "--verify-steinmetz-order"]),
              patch.dict(os.environ, EDEN_OUTPUT_DIR=str(out)),
              patch.object(study.grid, "target_data", return_value=data),
              patch.object(study, "prepare", wraps=study.prepare) as prepare):
            study.main()
        for i, x in ((0, order), (9, np.arange(len(ids)))):
            train = x[mice[x] != "0"]
            np.testing.assert_array_equal(prepare.call_args_list[i].args[0][0][0], self.target[train])
        receipt = json.loads((out / "eden-artifacts.json").read_text())
        self.assertEqual({r["versionId"] for r in receipt["inputs"]}, {study.grid.DATA_SHA, target_id})
        self.assertEqual(receipt["outputs"][0]["versionId"], file_digest(out / "summary.json"))
        pairs = json.loads((out / "summary.json").read_text())["comparisons"]
        self.assertEqual([p["C"] for p in pairs], [1.0, 0.03])
        for pair in pairs:
            self.assertEqual(pair["changed_calls"], 0)
            for name in ("native", "sorted"):
                self.assertEqual(len(pair[name]["iterations"]), 9)
                self.assertEqual(np.sum(pair[name]["confusion"]), len(ids))
        calls = np.empty_like(truth)
        for mouse in np.unique(mice):
            train, test = order[mice[order] != mouse], order[mice[order] == mouse]
            logits = self.independent([(self.target[train], truth[train])], self.target[test], 1)
            calls[test] = np.asarray(study.VIS)[logits.argmax(1)]
        digest = hashlib.sha256(("\n".join(calls) + "\n").encode()).hexdigest()
        self.assertEqual(pairs[0]["native"]["calls_sha256"], digest)
