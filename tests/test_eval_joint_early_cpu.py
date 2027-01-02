"""Treat score direction and trial counts as part of the early-screen contract."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from scripts.eval_joint_early_cpu import compare, cpu_parity, panel_scores


def scores(f1, auc):
    return [dict(task=t, source=s, target=d, n_train=101, n_test=27, train_mice=8, test_mice=3,
                 macro_f1=f1, auroc=auc)
            for t in ("sst_vip", "visual_area") for s in ("VB", "VC") for d in ("VB", "VC")]


class EarlyScreen(unittest.TestCase):
    def setUp(self):
        self.early = dict(joint=dict(classification=scores(.6, .9)), ot=dict(classification=scores(.7, .88)))
        self.final = dict(joint=dict(classification=scores(.6, .85)), ot=dict(classification=scores(.55, .8)))

    def test_direction_and_ibl_exclusion(self):
        self.final["joint"]["classification"].append(dict(task="visual_area", source="IBL", target="VC"))
        self.final["ot"]["classification"].reverse()
        rows = compare(self.early, self.final)
        self.assertEqual(len(rows), 16)
        for row in rows:
            is_auc = row["metric"] == "auroc"
            self.assertEqual(row["same_direction"], is_auc)
            self.assertAlmostEqual(row["delta_e8"], -.02 if is_auc else .1)
            self.assertAlmostEqual(row["delta_e41"], -.05)

    def test_bad_panel(self):
        values = scores(.1, .9)
        for invalid in (values[:-1], values + [values[0]], scores(float("nan"), .9)):
            with self.assertRaises(ValueError):
                panel_scores(invalid)

    def test_mismatched_cohort(self):
        self.final["ot"]["classification"][1]["test_mice"] = 4
        with self.assertRaisesRegex(ValueError, "test_mice"):
            compare(self.early, self.final)

    def test_tied_early_result(self):
        self.early["ot"]["classification"] = scores(.6, .9)
        self.assertFalse(any(r["same_direction"] for r in compare(self.early, self.final)))

    def test_parity_pairs_sessions_by_identity(self):
        import h5py

        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            store = SimpleNamespace(path=lambda *_: path)
            cached, patch = [], []
            for i, ds in enumerate(("VB", "VC")):
                r = dict(dataset_id=ds, session_id=str(i), split="eval")
                cached.append(dict(r, shard="old-" + ds))
                patch.append(dict(r, shard="new-" + ds))
                for version in (cached, patch):
                    directory = path / version[-1]["shard"]
                    directory.mkdir()
                    with h5py.File(directory / "embeddings.h5", "w") as f:
                        f["unit_mean"] = [[1.0-i, float(i)]]
            patch.append(dict(split="pretrain"))
            result = cpu_parity(store, cached, path, list(reversed(patch)))
            self.assertEqual([result[k]["median_cosine"] for k in ("VB", "VC")], [1., 1.])
