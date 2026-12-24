"""Grouped and original joint NuCLR objectives on identical paired inputs."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.losses.nuclr_loss import NuCLRLoss
from src.losses.nuclr_probe_grouped import GroupedProbeLoss


def inputs(pairs):
    lengths, ids, probes = [], [], []
    for probe, first, second in pairs:
        for view in (first, second):
            lengths.append(len(view))
            ids.extend(view)
            probes.extend([probe] * len(view))
    return torch.tensor(lengths), np.asarray(ids).astype(str), np.asarray(probes)


class GroupedProbeLossTests(unittest.TestCase):
    def compare(self, pairs, weight, *, dcl=True, projector=True, dtype=torch.float32, amp=False):
        torch.manual_seed(43)
        args = dict(dim_in=16, tau=.2, dcl=dcl, projector=projector, weighting="equal_probe")
        stock = NuCLRLoss(**args).to(dtype)
        grouped = GroupedProbeLoss(**args).to(dtype)
        grouped.load_state_dict(stock.state_dict(), strict=True)
        lengths, ids, probes = inputs(pairs)
        x = torch.randn(len(ids), 16, dtype=dtype)

        def evaluate(module):
            features = x.clone().requires_grad_()
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                loss, logs = module(features, lengths, ids, probes, prefix="train/")
            grads = torch.autograd.grad(loss, (features, *module.parameters()))
            self.assertEqual(logs["train/loss_weight"], weight)
            self.assertTrue(torch.isfinite(loss))
            for grad in grads:
                self.assertTrue(torch.isfinite(grad).all())
                if not weight:
                    self.assertEqual(grad.count_nonzero().item(), 0)
            return loss, logs, grads

        expected, reference, expected_grads = evaluate(stock)
        actual, logs, grads = evaluate(grouped)
        self.assertEqual(logs.keys(), reference.keys())
        tol = dict(atol=.02, rtol=.02) if amp else {}
        torch.testing.assert_close(actual, expected, **tol)
        for key in logs:
            self.assertAlmostEqual(logs[key], reference[key], delta=.02 if amp else 2e-6)
        for grad, ref in zip(grads, expected_grads):
            torch.testing.assert_close(grad, ref, **tol)

    def test_interleaved_sizes_repeated_probes_and_unmatched_rows(self):
        pairs = [
            ("p", range(90), range(25, 102)),
            ("p", [1, 2], [3, 4]),  # No positives. Do not match adjacent pairs.
            ("q", range(150), range(130, 263)),
            ("p", [1, 2, 3], [1, 4]),
            ("p", range(65), range(64)),
            ("r", [7], [7]),  # Only non-decoupled loss has a denominator.
            ("r", [8, 9], [9, 8]),
        ]
        for dcl in (True, False):
            for projector, dtype in ((True, torch.float32), (False, torch.float64)):
                with self.subTest(dcl=dcl, projector=projector):
                    self.compare(pairs, 5 if dcl else 6, dcl=dcl, projector=projector, dtype=dtype)

    def test_empty_denominators_and_no_positives_keep_zero_gradients(self):
        self.compare([("a", [2], [2]), ("b", [3, 4], [5, 6]), ("c", [8], [])], 0)

    def test_bf16_autocast_and_partial_final_batch(self):
        pairs = [(str(i % 3), range(2 + i), range(1, 4 + i)) for i in range(47)]
        self.compare(pairs, 47, amp=True)

    def test_rejects_cross_probe_pairs_wrong_weighting_and_multiple_ranks(self):
        grouped = GroupedProbeLoss(16, .2, True, weighting="equal_probe")
        x = torch.randn(4, 16)
        lengths, ids, probes = inputs([("p", [1, 2], [2, 1])])
        with self.assertRaisesRegex(ValueError, "exactly one probe"):
            grouped(x, lengths, ids, np.array(["a", "a", "b", "b"]))
        with self.assertRaisesRegex(ValueError, "disagree"):
            grouped(x, lengths, ids[:-1], probes)
        with self.assertRaisesRegex(ValueError, "equal_probe"):
            GroupedProbeLoss(16, .2, True)(x, lengths, ids, probes)
        with patch("src.losses.nuclr_probe_grouped.get_world_size", return_value=2):
            with self.assertRaisesRegex(ValueError, "one rank"):
                grouped(x, lengths, ids, probes)


if __name__ == "__main__":
    unittest.main()
