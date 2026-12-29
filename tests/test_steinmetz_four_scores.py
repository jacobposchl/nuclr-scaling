"""Checks for scoring frozen four-region Steinmetz probes."""
import unittest

import numpy as np
from scipy.special import softmax
from sklearn.metrics import roc_auc_score

from scripts.score_steinmetz_four import FOUR, aggregate, score_head


class FrozenFourTest(unittest.TestCase):
    def test_scores_match_softmax_and_detect_call_changes(self):
        rng = np.random.default_rng(77)
        y = np.repeat(FOUR, [4, 6, 8, 12])
        classes = np.array(FOUR)
        mu, scale = rng.normal(size=256), rng.uniform(.5, 2, 256)
        coef = np.eye(4, 256)
        bias = np.arange(4) * .1
        raw = rng.normal(size=(len(y), 256))
        raw[-1] = raw[0]
        logits = raw[:, :4] + bias
        refs = classes[logits.argmax(1)]
        head = {"steinmetz_seven_" + k: v for k, v in dict(
            classes=classes, scaler_mean=mu, scaler_scale=scale, coef=coef, intercept=bias).items()}
        x = mu + scale * raw
        result = score_head(head, x, y, refs)
        expected = roc_auc_score(y, softmax(logits, axis=1), multi_class="ovr", average=None)
        np.testing.assert_allclose([result["auroc_by_region"][c] for c in FOUR], expected)
        self.assertAlmostEqual(result["auroc"], expected.mean())
        self.assertEqual(result["matched"], len(y))
        with self.assertRaises(AssertionError):
            score_head(head, x, y, np.roll(refs, 1))

    def test_mean_and_sample_sd(self):
        rows = [dict(name=name, seed=42, f1=.4, auroc=.8) for name in ("Steinmetz", "VC")]
        rows.extend(dict(name=name, seed=seed, f1=(seed-40)/10, auroc=.8)
                    for name in ("Joint", "IBL", "VB") for seed in (42, 43, 44))
        groups = aggregate(rows)
        self.assertIsNone(groups["VC"]["sd_auroc"])
        self.assertAlmostEqual(groups["Joint"]["sd_f1"], .1)
        self.assertAlmostEqual(groups["Joint"]["f1"], .3)
        with self.assertRaisesRegex(ValueError, "seed set"):
            aggregate(rows[:-1])
