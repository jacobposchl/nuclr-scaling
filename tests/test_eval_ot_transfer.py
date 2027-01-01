"""Frozen readouts and matched spike targets on small synthetic examples."""

import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts import eval_ot_transfer as transfer


def examples():
    # Distinct test mice and far-shifted features expose target standardization.
    domain = np.repeat(["VB", "VC", "IBL", "VB", "VC"], 12)
    split = np.repeat(["pretrain"] * 3 + ["eval"] * 2, 12)
    cell = np.tile(["Sst", "Vip", "Sst", "Vip", "Sst", "Vip"], 10)
    cell = cell.astype("U6")
    cell[(domain == "VC") & (np.arange(60) % 3 == 2)] = "Pvalb"
    x = np.random.default_rng(3).normal(size=(60, 4))
    x[split == "eval"] += 10.
    return dict(x=x, dataset=domain, split=split, subject_uid=np.repeat(list("abcde"), 12),
                area=np.tile(transfer.VIS, 10), rate_hz=10. + x[:, 0], cell=cell,
                coupling=.01 * x[:, 1])


class TransferTests(unittest.TestCase):
    def test_split_ignores_extra_dataset_and_rejects_missing_or_changed_animals(self):
        rows = [dict(dataset_id=d["dataset_id"], session_id=s, split=split)
                for split, parts in json.loads(transfer.SPLIT.read_text())["partitions"].items()
                for d in parts for s in d["sessions"]]
        self.assertEqual(len(transfer._sessions(rows + [dict(dataset_id="steinmetz")])), 581)
        with self.assertRaises(ValueError):
            transfer._sessions(rows[1:])
        data = examples()
        data["subject_uid"][-1] = data["subject_uid"][0]
        with self.assertRaises(ValueError):
            transfer._support(data, [0], [-1])

    def test_cv2_crosses_touching_windows_and_chunks_but_not_gaps(self):
        windows = [dict(index=i, start=a, end=a + 20) for i, a in enumerate([0, 20, 60])]
        self.assertEqual(transfer.spans(windows), [[0, 40], [60, 80]])
        windows[1]["start"] = 15
        with self.assertRaises(ValueError):
            transfer.spans(windows)
        sums = np.zeros(1)
        pairs = np.zeros(1, dtype=int)
        counts = np.zeros((1, 60), dtype=int)
        for offset, start, chunks in ((0, 0, [[17, 18], [21]]), (40, 60, [[60, 62]])):
            prev, last = np.full(1, -np.inf), np.full(1, -np.inf)
            for times in chunks:
                transfer.accumulate(times, [1] * len(times), [-1, 0], start, 40 if not offset else 20,
                                    offset, prev, last, sums, pairs, counts)
        self.assertEqual(pairs[0], 1)
        self.assertEqual(sums[0], 1.)
        np.testing.assert_array_equal(np.flatnonzero(counts), [17, 18, 21, 40, 42])

    def test_coupling_excludes_self_and_other_probes(self):
        counts = np.array([[0, 1, 2], [2, 1, 0], [0, 50, 0]])
        corr = transfer.coupling(counts, np.array(["A", "A", "B"]))
        np.testing.assert_allclose(corr[:2], [-1., -1.])
        self.assertTrue(np.isnan(corr[2]))

    def test_logit_margin_ties_and_saturated_multiclass_logits(self):
        pair = np.asarray(transfer.PAIR)
        scores = transfer.classification_metrics(pair[[0, 1, 0, 1]], np.array([0., 0., -1., 2.]), pair)
        self.assertEqual(scores["confusion"], [[2, 0], [1, 1]])
        self.assertAlmostEqual(scores["auroc"], .875)
        classes = np.asarray(transfer.VIS)
        scores = transfer.classification_metrics(classes, 1000 * np.eye(len(classes)), classes)
        for key in ("auroc", "balanced_accuracy", "macro_f1"):
            self.assertEqual(scores[key], 1.)

    def test_source_only_ols_and_single_and_pooled_conditions(self):
        data = examples()
        with tempfile.TemporaryDirectory() as tmp:
            scores, mice = transfer._regress(data, ["rate_hz", "coupling"], np.ones(60, bool), Path(tmp))
            self.assertEqual(len(scores), 16)
            self.assertEqual(len(mice), 16)
            self.assertEqual({v["target"] for v in scores if v["source"] == "VC+IBL"}, {"VB"})
            for score in scores:
                self.assertAlmostEqual(score["r2"], 1.)
                self.assertAlmostEqual(score["rho"], 1.)
            with np.load(Path(tmp) / "rate_hz.npz") as saved:
                np.testing.assert_allclose(saved["VB_mean"], data["x"][:12].mean(axis=0))
                np.testing.assert_allclose(saved["VC+IBL_mean"], data["x"][12:36].mean(axis=0))
        json.dumps(scores, allow_nan=False)

    def test_cached_targets_match_raw_spike_ids_counts_gaps_and_silent_rows(self):
        import h5py
        # Only the pure reader helpers are needed on Windows.
        helpers = SimpleNamespace(text=lambda v: v.decode(), lower_bound=lambda ts, t: np.searchsorted(ts[:], t))
        rows = [dict(unit_id=uid, firing_rate_hz=n / 40., probe_uid="probe")
                for uid, n in (("b", 0), ("a", 4))]
        windows = [dict(start=a, end=a + 20, index=i) for i, a in enumerate([0, 40])]
        with tempfile.TemporaryDirectory() as tmp, patch.dict("sys.modules", {"src.datasets.allen_sessions": helpers}), \
                patch.object(transfer, "_update", transfer.accumulate, create=True):
            root = Path(tmp)
            for name, records in (("units", rows), ("windows", windows)):
                (root / f"{name}.json").write_text(json.dumps(records))
            source, cache = root / "raw.h5", root / "targets.npz"
            with h5py.File(source, "w") as h:
                h["units/id"] = [b"a", b"b", b"excluded"]
                h["spikes/timestamps"] = [1., 2., 4., 5., 20., 23., 42., 60.]
                h["spikes/unit_index"] = [0, 0, 2, 0, 0, 0, 0, 0]
            cv2, corr = transfer._targets((source, root, cache))
            np.testing.assert_allclose(cv2, [np.nan, 1.])
            self.assertTrue(np.isnan(corr).all())
            np.testing.assert_allclose(transfer._targets((source, root, cache))[0], cv2)

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "requires training environment sklearn/scipy")
    def test_original_area_and_three_class_vc_probe(self):
        data = examples()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(len(transfer._classify(data, "visual_area", root)), 8)
            cells = transfer._classify(data, "sst_vip", root)
            self.assertEqual(len(cells), 4)
            with np.load(root / "sst_vip.npz") as h:
                self.assertEqual(h["VC_classes"].tolist(), ["Pvalb", "Sst", "Vip"])
                query = (data["x"][h["VC_VB_test"]] - h["VC_mean"]) / h["VC_scale"]
                logits = query @ h["VC_coef"].T + h["VC_intercept"]
                np.testing.assert_allclose(logits[:, 2] - logits[:, 1], h["VC_VB_logits"])
        json.dumps(cells, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
