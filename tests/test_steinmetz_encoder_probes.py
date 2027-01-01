"""Check the fixed C=0.03 comparison against independent probes and extraction receipts."""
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
from threadpoolctl import threadpool_limits

from scripts import evaluate_steinmetz_encoder_probes as run
from scripts import evaluate_steinmetz_grid as grid


class EncoderProbesTest(unittest.TestCase):
    def setUp(self):
        if sys.platform == "win32":
            self.enterContext(patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}))
        from src.artifacts.store import file_digest

        self.digest = file_digest
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(threadpool_limits(limits=1))
        rng = np.random.default_rng(312)
        self.batches = {}
        # Receipt keys can be alphabetized. Training must still follow VB, VC, IBL.
        for i, name in enumerate(sorted(grid.SINGLES)):
            labels = np.repeat(grid.VIS, np.arange(5) + 3 + i)
            self.batches[name] = rng.normal(size=(len(labels), 8)) + 2 * i, labels, 1
        mice = np.repeat(np.arange(9), 10)
        sessions = [f"{m}.{i % (3 if m < 5 else 2)}" for i, m in enumerate(mice)]
        truth = np.resize(grid.VIS, len(mice))
        truth[mice < 2] = "VISpm"
        self.rows = dict(id=(100 + np.arange(len(mice))).astype(str), mouse=mice.astype(str),
                         session=np.array(sessions), area=truth)
        self.target = rng.normal(size=(len(mice), 8)) + mice[:, None]
        self.unseen = mice < 3
        self.spec = json.loads(grid.SPEC.read_text())
        records = {}
        for name, entry, _, _, aid in run.transfer.conditions(self.spec):
            versions = {s: (run.transfer.SOURCES[name][1] if s == name or (name, s) == ("IBL", "VB")
                            else hashlib.sha256((name + s).encode()).hexdigest()) for s in grid.SINGLES}
            records[name] = dict(**entry, sources=versions, target_id=aid,
                                 source_sessions=dict.fromkeys(grid.SINGLES, 1))
        self.meta = dict(classes=grid.VIS, sessions=23, cohort_sha256=grid.bias.ALL_SHA,
                         training_cohorts={s: {"n": len(y)} for s, (_, y, _) in self.batches.items()},
                         conditions=records, source_split_sha256=file_digest(grid.SPLIT),
                         probe=dict(scaler="source-only StandardScaler", class_weight="balanced",
                                    C=1, penalty="l2", solver="newton-cg", max_iter=1000))
        (self.root / "summary.json").write_text(json.dumps(self.meta))
        (self.root / run.matrix.JOINT_HEAD).write_bytes(b"archived reference")
        np.savez(self.root / "predictions.npz", classes=grid.VIS, **self.rows)
        hashes = {name: file_digest(self.root / name) for name in run.matrix.SOURCE_HASHES}
        self.enterContext(patch.object(run.matrix, "SOURCE_HASHES", hashes))

    def extractor(self):
        folder = self.root / "extraction"
        folder.mkdir()
        plans, mapping, outputs = {}, {}, []
        for s in grid.SINGLES:
            plans[s] = dict(reference_id=run.transfer.SOURCES[s][1], selected={"session": {}},
                            reference=self.meta["training_cohorts"][s])
            mapping[s] = dict(collectionId=run.matrix.CROSS_COLLECTION, versionId=hashlib.sha256(s.encode()).hexdigest())
            outputs.append(dict(**mapping[s], kind="embeddings", path=s + ".json", seed=42, epoch=424, step=50032))
        mapping = {"Steinmetz": mapping}
        summary = dict(**run.fixed.ENTRY, sources=plans, collections=mapping,
                       split_sha256=self.meta["source_split_sha256"])
        for name, data in (("cross-sources.json", mapping), ("summary.json", summary)):
            (folder / name).write_text(json.dumps(data, sort_keys=True))
            outputs.append(dict(path=name, kind="metadata", versionId=self.digest(folder / name)))
        (folder / "eden-artifacts.json").write_text(json.dumps(dict(outputs=outputs)))
        return folder / "cross-sources.json"

    def test_receipts(self):
        path = self.extractor()
        run.steinmetz_sources(path, self.meta, self.digest)
        receipt = path.with_name("eden-artifacts.json")
        manifest = json.loads(receipt.read_text())
        manifest["outputs"][0]["epoch"] = 339
        receipt.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "embedding receipts"):
            run.steinmetz_sources(path, self.meta, self.digest)
        path.write_text("{}")
        with self.assertRaisesRegex(ValueError, "Changed extraction metadata"):
            run.steinmetz_sources(path, self.meta, self.digest)

    def test_exact_joint_weights(self):
        parts = [self.batches[s][:2] for s in grid.SINGLES]
        # A noninteger group mass distinguishes the two floating-point divisions.
        x, y = parts[0]
        parts[0] = x[1:], y[1:]
        _, y, _, weights = run.probes.prepare(parts, self.target)
        datasets = np.repeat(grid.SINGLES, [len(labels) for _, labels in parts])
        np.testing.assert_array_equal(weights, grid.training_weights(datasets, y)[0])
        parts.append((self.target, self.rows["area"]))
        _, y, _, weights = run.probes.prepare(parts, self.target)
        counts = [int(np.sum(labels == a)) for _, labels in parts for a in labels]
        np.testing.assert_array_equal(weights, (len(y) / 20) / np.array(counts))
        self.assertEqual(run.PROBES["Joint"], ("VB", "VC", "IBL"))
        self.assertEqual(run.PROBES["All"], ("VB", "VC", "IBL", "Steinmetz"))

    def invoke(self, mode, *, shuffled=False):
        ids, mice, truth = (self.rows[k] for k in ("id", "mouse", "area"))
        units = {i: dict(session=s) for i, s in zip(ids, self.rows["session"], strict=True)}
        target = self.target, ids[::-1] if shuffled else ids, mice, truth, self.unseen
        out = self.root / "output"
        args = ["run", "--store", str(self.root), "--processed", str(self.root),
                "--source-results", str(self.root), "--workers", "8", *mode]
        with (patch.dict(os.environ, EDEN_OUTPUT_DIR=str(out)), patch.object(sys, "argv", args),
              patch.object(run, "load_units", return_value=units),
              patch.object(run, "target_data"), patch.object(run, "all_visual", return_value=target),
              patch.object(run, "source_batches", return_value=self.batches) as loader):
            run.main()
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(loader.call_count, len(summary["conditions"]))
        self.assertEqual({p.name for p in out.iterdir()}, {"summary.json", "eden-artifacts.json"})
        manifest = json.loads((out / "eden-artifacts.json").read_text())
        self.assertEqual(manifest["outputs"], [dict(kind="metrics", path="summary.json",
                                                    versionId=self.digest(out / "summary.json"))])
        self.assertEqual(summary["workers"], 8)
        self.assertEqual(len(summary["folds"]), 9)
        return summary, manifest["inputs"]

    def test_singles(self):
        with self.assertRaises(AssertionError):
            self.invoke(["--singles"], shuffled=True)
        summary, inputs = self.invoke(["--singles"])
        self.assertEqual(summary["n_fits"], 66)
        self.assertEqual(set(summary["conditions"]), set(grid.SINGLES))
        self.assertEqual(len(inputs), 12)
        self.assertEqual(sum(r["collectionId"] == run.matrix.CROSS_COLLECTION for r in inputs), 5)
        for name, record in summary["conditions"].items():
            self.assertEqual(record["test_mice_in_pretraining"], [])
            self.assertEqual(record["sources"], self.meta["conditions"][name]["sources"])
            self.assertEqual(record["n_fits"], 22)
            self.assertEqual(set(record["probes"]), set(run.PROBES))

    def test_steinmetz_against_independent_fits(self):
        path = self.extractor()
        summary, inputs = self.invoke(["--steinmetz-sources", str(path)])
        self.assertEqual(summary["n_fits"], 22)
        self.assertEqual(len(inputs), 5)
        self.assertCountEqual(inputs, [dict(collectionId=grid.DATA, versionId=grid.DATA_SHA),
                                       dict(collectionId=run.fixed.EMBEDDINGS, versionId=run.fixed.COLLECTION),
                                       *json.loads(path.read_text())["Steinmetz"].values()])
        record = summary["conditions"]["Steinmetz"]
        self.assertEqual(record["test_mice_in_pretraining"], list("345678"))
        truth, mice = self.rows["area"], self.rows["mouse"]
        for name, datasets in run.PROBES.items():
            scores = record["probes"][name]
            logits = np.zeros((len(mice), len(grid.VIS)))
            sizes = []
            for held in np.unique(mice) if name in ("Steinmetz", "All") else [None]:
                test = mice == held if held is not None else np.ones(len(mice), bool)
                parts = [self.batches[s][:2] for s in datasets if s in self.batches]
                if held is not None:
                    parts.append((self.target[~test], truth[~test]))
                x = np.vstack([x for x, _ in parts])
                y = np.concatenate([y for _, y in parts])
                sizes.append(len(y))
                scaler = StandardScaler().fit(x)
                weights = np.concatenate([np.array([len(y) / (5 * len(parts) * np.sum(labels == a))
                                                    for a in labels]) for _, labels in parts])
                model = LogisticRegression(C=.03, solver="newton-cg", max_iter=1000)
                model.fit(scaler.transform(x), y, sample_weight=weights)
                logits[test] = model.decision_function(scaler.transform(self.target[test]))
            pred = np.asarray(grid.VIS)[logits.argmax(1)]
            np.testing.assert_array_equal(scores["confusion"], confusion_matrix(truth, pred, labels=grid.VIS))
            for i, area in enumerate(grid.VIS):
                odds = logits[:, i] - np.logaddexp.reduce(np.delete(logits, i, axis=1), axis=1)
                self.assertAlmostEqual(scores["auroc_ovr"][area], roc_auc_score(truth == area, odds))
            self.assertAlmostEqual(scores["macro_auroc_ovr"], np.mean(list(scores["auroc_ovr"].values())))
            self.assertEqual(scores["within_mouse_auroc_n"], 7)
            self.assertEqual(scores["n_train"], sizes)
            self.assertEqual(len(scores["iterations"]), len(sizes))
            self.assertEqual(scores["n"], len(mice))
            self.assertEqual(scores["C"], .03)


if __name__ == "__main__":
    unittest.main()
