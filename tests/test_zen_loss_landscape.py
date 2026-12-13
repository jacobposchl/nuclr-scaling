"""Validate fixed sampling, exact endpoints, and mean-loss gradient measurements."""

import copy
import unittest

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch_brain.data import Interval

from src.decoding.loss_landscape import selected_trials, interpolation_state, gradient_summary, recording_scores, private_cpu_copy


class LossLandscapeTests(unittest.TestCase):
    def test_cached_batch_releases_worker_shared_memory_without_changing_values(self):
        shared = torch.arange(10).share_memory_()
        copied = private_cpu_copy(({"values": shared}, ["recording", shared]))
        self.assertTrue(shared.is_shared())
        self.assertFalse(copied[0]["values"].is_shared())
        torch.testing.assert_close(copied[0]["values"], shared)
        copied[0]["values"][0] = -1
        self.assertEqual(shared[0].item(), 0)
        self.assertEqual(copied[1][0], "recording")

    def test_trial_panel_is_reproducible_recording_balanced_and_label_free(self):
        intervals = {rid: Interval(start=np.arange(n, dtype=float), end=np.arange(n, dtype=float) + .8)
                     for rid, n in (("a", 100), ("b", 12))}
        first = selected_trials(intervals, 16, 42)
        second = selected_trials(dict(reversed(list(intervals.items()))), 16, 42)
        keys = lambda rows: [(r.recording_id, r.start, r.end) for r in rows]
        self.assertEqual(keys(first), keys(second))
        self.assertEqual(len(first), 28)
        self.assertNotEqual(keys(first), keys(selected_trials(intervals, 16, 43)))
        self.assertEqual(len(selected_trials(intervals, None, 42)), 112)

    def test_interpolation_has_exact_endpoints_and_does_not_change_sources(self):
        model = nn.Linear(2, 1)
        model.register_buffer("fixed", torch.tensor([2.]))
        a = copy.deepcopy(model.state_dict())
        b = {k: v + 1 if k != "fixed" else v.clone() for k, v in a.items()}
        original = copy.deepcopy(a)
        for alpha, expected in ((0., a), (1., b)):
            state = interpolation_state(model, a, b, alpha)
            for key in state:
                torch.testing.assert_close(state[key], expected[key], rtol=0, atol=0)
        middle = interpolation_state(model, a, b, .5)
        torch.testing.assert_close(middle["weight"], (a["weight"] + b["weight"]) / 2)
        for key in a:
            torch.testing.assert_close(a[key], original[key], rtol=0, atol=0)
        b["fixed"] += 1
        with self.assertRaisesRegex(ValueError, "buffer"):
            interpolation_state(model, a, b, .5)

    def test_gradient_of_mean_matches_unequal_batch_accumulation_and_finite_difference(self):
        torch.manual_seed(42)
        model = nn.Linear(2, 1).double()
        x, y = torch.randn(7, 2, dtype=torch.float64), torch.tensor([[0.], [1.], [1.], [0.], [1.], [0.], [1.]], dtype=torch.float64)
        ordinary = copy.deepcopy(model.state_dict())
        ema = {key: value + .1 for key, value in ordinary.items()}
        direction = {key: ema[key] - value for key, value in ordinary.items()}
        F.binary_cross_entropy_with_logits(model(x), y).backward()
        expected, vector = gradient_summary(model, direction)
        model.zero_grad(set_to_none=True)
        for indices in (slice(0, 2), slice(2, 7)):
            (F.binary_cross_entropy_with_logits(model(x[indices]), y[indices], reduction="sum") / len(y)).backward()
        measured, actual = gradient_summary(model, direction)
        torch.testing.assert_close(actual, vector)
        total = next(row for row in measured if row["group"] == "all")
        self.assertAlmostEqual(total["gradient_norm"], next(r for r in expected if r["group"] == "all")["gradient_norm"])
        losses = []
        for alpha in (-1e-4, 1e-4):
            model.load_state_dict(interpolation_state(model, ordinary, ema, alpha))
            losses.append(F.binary_cross_entropy_with_logits(model(x), y).item())
        self.assertAlmostEqual(total["loss_derivative_alpha"], (losses[1] - losses[0]) / 2e-4, places=8)

    def test_gradient_diagnostic_rejects_missing_and_nonfinite_gradients(self):
        model = nn.Linear(2, 1)
        direction = {key: torch.ones_like(value) for key, value in model.named_parameters()}
        with self.assertRaisesRegex(ValueError, "gradient"):
            gradient_summary(model, direction)
        for parameter in model.parameters():
            parameter.grad = torch.full_like(parameter, float("nan"))
        with self.assertRaisesRegex(ValueError, "gradient"):
            gradient_summary(model, direction)

    def test_per_recording_metrics_do_not_pool_unequal_recordings(self):
        targets = torch.tensor([[0.], [1.]] * 5)
        logits = torch.tensor([[-2.], [2.]] * 4 + [[2.], [-2.]])
        rows = [dict(recording_id="a" if i < 8 else "b") for i in range(10)]
        scores = recording_scores(logits, targets, rows)
        self.assertEqual([r["balanced_accuracy"] for r in scores], [1., 0.])
        self.assertEqual(np.mean([r["balanced_accuracy"] for r in scores]), .5)


if __name__ == "__main__":
    unittest.main()
