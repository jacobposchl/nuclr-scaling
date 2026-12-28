"""Check the matched split and readouts on synthetic inputs without loading an encoder."""

from contextlib import nullcontext
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np

from scripts.evaluate_steinmetz_only import (
    FOUR, VIS, fit_calls, reference_calls, scores, validate_training,
)


class SteinmetzOnlyTest(unittest.TestCase):
    def setUp(self):
        self.summary = dict(state="complete", seed=42, run_id="run", checkpoint_id="abc",
                            epoch=500, train_step=50000, steps_per_epoch=100, target_epochs=500,
                            target_steps=50000, checkpoint_ids={"500": "abc"})
        self.probes = ["train_20170101_p0", "held_20170102_p0"]
        self.partition = dict(dataset_id="steinmetz_2019_probes", sessions=self.probes[:1])
        model = dict(dim=256, ctx_duration=20, bin_size=0.02, latent_step=1, st_layers=4,
                     t_layers=2, self_heads=4, dim_head=64)
        split = dict(test_mice=["held"], partitions=dict(pretrain=[self.partition], eval=[]))
        self.training = dict(model="nuclr", run_id="run", train_step=50000, completed_epochs=500,
                             config=dict(seed=42, model=model, data_provenance=dict(split_manifest=split)))

    def validate(self):
        return validate_training(self.summary, self.training, self.probes, ["held"])

    def test_checkpoint_and_ssl_membership(self):
        self.assertEqual(self.validate()["checkpoint_id"], "abc")
        self.partition["sessions"] = self.probes
        with self.assertRaisesRegex(ValueError, "SSL training probes"):
            self.validate()

    def test_reject_incomplete_or_unmatched_checkpoint(self):
        for update in (dict(state="time_limit"), dict(checkpoint_id="xyz"), dict(train_step=49999)):
            with self.subTest(update=update), self.assertRaises(ValueError):
                validate_training({**self.summary, **update}, self.training, self.probes, ["held"])

    def test_reference_join_is_exact_and_order_independent(self):
        rows = [dict(id="a", mouse="a", area="DG", label="HPF", split="test", vis_lomo="", stz="MB"),
                dict(id="b", mouse="b", area="VISl", label="VIS", split="train", vis_lomo="VISp", stz="")]
        assignments = [("b", "b", "VISl", "VIS", "train"), ("a", "a", "DG", "HPF", "test")]
        vis, stz = reference_calls(rows, assignments)
        np.testing.assert_array_equal(vis, ["VISp", ""])
        np.testing.assert_array_equal(stz, ["", "MB"])
        for wrong in (rows[:1], rows + rows[:1], [dict(rows[0], split="train"), rows[1]]):
            with self.assertRaises(ValueError):
                reference_calls(wrong, assignments)

    def test_lomo_queries_and_saved_scalers(self):
        # Three test mice carry every VISl unit. A tenth mouse has only nonvisual areas.
        records = []
        for i in range(10):
            records.extend((str(i), area, label) for area, label in zip(("DG", "APN", "LP"), FOUR[:3]))
            if i < 9:
                records.extend((str(i), a, "VIS") for a in VIS if i < 3 or a != "VISl")
        mice, areas, labels = np.array(records).T
        test = np.isin(mice, ["0", "1", "2"])
        visual = np.isin(areas, VIS)
        features = np.random.default_rng(42).normal(size=(len(mice), 7)).astype(np.float32)
        # The shared artifact library uses POSIX locks only for disk publication.
        with (patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}) if sys.platform == "win32"
              else nullcontext()):
            heads, calls, stz = fit_calls(features, mice, areas, labels, test)
        self.assertEqual(len(heads), 50)
        for name, train, held, predicted in [
            ("steinmetz_seven", ~test, test, stz),
            *(("vis_exclude_" + m, visual & (mice != m), visual & (mice == m), calls)
              for m in np.unique(mice[visual])),
        ]:
            center, scale = heads[name + "_scaler_mean"], heads[name + "_scaler_scale"]
            np.testing.assert_allclose(center, features[train].mean(axis=0, dtype=np.float64))
            np.testing.assert_allclose(scale, features[train].std(axis=0, dtype=np.float64))
            logits = ((features[held] - center) / scale) @ heads[name + "_coef"].T
            replay = heads[name + "_classes"][(logits + heads[name + "_intercept"]).argmax(axis=1)]
            np.testing.assert_array_equal(replay, predicted[held])
        results = scores(mice, areas, labels, test, calls, stz)
        self.assertEqual(results["visual_lomo"]["n"], 39)
        self.assertEqual(results["visual_lomo_three"]["n"], 15)
        self.assertEqual(results["steinmetz_three"]["n"], 24)
        self.assertEqual(results["visual_lomo_three"]["mice"], ["0", "1", "2"])
        self.assertTrue(np.all(calls[~visual] == ""))
        self.assertTrue(np.all(stz[~test] == ""))
        stz[~test] = "MB"
        with self.assertRaisesRegex(ValueError, "coverage"):
            scores(mice, areas, labels, test, calls, stz)
