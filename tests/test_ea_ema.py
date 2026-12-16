"""Run with python -m unittest discover -s tests -p test_ea_ema.py."""
import json
from pathlib import Path
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from src.ea_ema import (batches, ema_schedules, evidence, initialize, logits, panel,
                        replay, split_animals, step, trajectory, validate_batches)


def config():
    path = Path(__file__).resolve().parents[1] / "configs/analyses/vb_ea_ema.json"
    return dict(json.loads(path.read_text()), epochs=3, rounds_per_epoch=2)


class TestEMA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.mouse = np.repeat(np.arange(51), 96)
        cls.y = np.tile(np.arange(6), 51 * 16)
        cls.role = split_animals(cls.mouse, cls.y, cls.mouse >= 43, 42)
        cls.plan = batches(cls.mouse, cls.y, cls.role, config())

    def test_plan_and_holdout(self):
        for k, n in dict(fit=32, validation=5, reference=6, test=8).items():
            self.assertEqual(len(set(self.mouse[self.role == k])), n)
        mixed = self.plan["mixed"]
        one = np.array([len(set(row)) == 1 for row in self.mouse[mixed]])
        self.assertEqual(one.sum(), len(mixed) // 2)
        np.testing.assert_array_equal(np.sort(mixed[one].ravel()), np.sort(mixed[~one].ravel()))
        corrupt = mixed.copy()
        corrupt[1, 3] = np.flatnonzero(self.role == "test")[0]
        with self.assertRaises(ValueError):
            validate_batches(dict(self.plan, mixed=corrupt), self.mouse, self.y, self.role)
        with self.assertRaises(ValueError):
            split_animals(self.mouse, self.y, np.arange(len(self.y)) % 2 == 0, 42)

    def test_gradient_and_evidence(self):
        w = initialize(42)
        torch.testing.assert_close(torch.tensor(evidence(w, w)), torch.tensor(1.))
        self.assertEqual(evidence(w, -w), 0.)
        self.assertAlmostEqual(evidence(w, 2*w), .8)
        self.assertEqual(evidence(w*0, w*0), 0.)
        x = torch.randn(96, 256, dtype=w.dtype)
        y = torch.arange(96) % 6
        result, _, _ = step(w, x, y, .03)
        p = w.clone().requires_grad_()
        g, = torch.autograd.grad(F.cross_entropy(logits(p, x), y), p)
        torch.testing.assert_close(result, w - .03*g, rtol=1e-12, atol=1e-12)

    def test_exact_controls(self):
        seq = np.linspace(0, 1, 96)
        sched = ema_schedules(seq, seq > .5, 32, config())
        for k in ("gradient", "diversity"):
            self.assertTrue((sched[k][:32] == 0).all())
            self.assertAlmostEqual(sched[k][32:].prod(), sched[k+"_matched"][32:].prod())
            np.testing.assert_array_equal(np.sort(sched[k].reshape(3, -1)),
                                          np.sort(sched[k+"_shuffled"].reshape(3, -1)))
        hist = torch.randn(96, 11, dtype=torch.float64)
        ends = replay(hist, sched, 32)
        for name, m in sched.items():
            t = hist[0]
            for decay, s in zip(m, hist):
                t = decay * t + (1 - decay) * s
            torch.testing.assert_close(ends[name], t, rtol=1e-12, atol=1e-12)

    def test_end_to_end(self):
        cfg = config()
        x = torch.randn(len(self.y), 256, dtype=torch.float64)
        y = torch.from_numpy(self.y).long()
        ref = panel(x, y, self.mouse, np.flatnonzero(self.role == "reference"))
        for kind, ix in self.plan.items():
            states, log = trajectory(x, y, self.mouse, ix, ref, cfg)
            self.assertEqual(len(log), len(ix))
            self.assertEqual(sum("fast_gain" in r for r in log), 16)
            if kind != "mixed":
                torch.testing.assert_close(states["diversity"], states["diversity_matched"])
            cfg2 = dict(cfg, evidence_decay=.2)
            alt, _ = trajectory(x, y, self.mouse, ix, ref, cfg2)
            torch.testing.assert_close(states["student"], alt["student"], atol=0, rtol=0)
