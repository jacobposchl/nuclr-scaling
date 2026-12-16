"""Paired histories, validation isolation and independent scoring checks."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

from src.vc_paired_history import coverage, fork, schedules
from src.vc_unique_ema import classifier
from scripts.analyze_vc_paired_history import bin_session, run
from test_vc_unique_ema import fixture


class TestPairedHistory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        base = Path(__file__).resolve().parents[1]
        cls.cfg = json.loads((base / "configs/analyses/vc_paired_history.json").read_text())
        cls.y = np.arange(480) % 5
        cls.angles = (np.arange(480)//5 % 8)*45
        cls.fit = np.arange(400)

    def test_counterbalanced_schedules(self):
        plan = schedules(self.y, self.angles, self.fit, self.cfg)
        self.assertEqual(len(plan["anchors"]), 17)
        self.assertEqual(plan["anchors"][-1], 1824)
        for bank in plan["banks"]:
            for final_group, (mixed, blocked) in zip((1, 0), plan["orders"]):
                a, b = bank[mixed], bank[blocked]
                self.assertEqual(a.shape, (32, 80))
                self.assertEqual(sorted(map(tuple, a)), sorted(map(tuple, b)))
                np.testing.assert_array_equal(a[-1], b[-1])
                for seq in (a, b):
                    self.assertTrue(all(len(set(row)) == 80 for row in seq))
                    self.assertTrue(np.isin(seq, self.fit).all())
                    self.assertTrue(((self.angles[seq[-1]]//45)%2 == final_group).all())
                self.assertAlmostEqual(coverage(plan["cells"][a[-16:]]), 1)
                self.assertAlmostEqual(coverage(plan["cells"][b[-16:]]), .5)

    def test_missing_training_cell(self):
        with self.assertRaises(ValueError):
            schedules(self.y, self.angles, self.fit[self.angles[self.fit] != 45], self.cfg)

    def test_fork_restarts(self):
        torch.manual_seed(42)
        x, y = torch.randn(100, 2, 98), torch.arange(100) % 5
        model = classifier(2)
        start = parameters_to_vector(model.parameters()).detach()
        snapshot = start.clone()
        batches = np.arange(80).reshape(4, 20)
        a = fork(model, start, x, y, batches, self.cfg)
        b = fork(model, start, x, y, batches[::-1], self.cfg)
        again = fork(model, start, x, y, batches, self.cfg)
        torch.testing.assert_close(start, snapshot, atol=0, rtol=0)
        torch.testing.assert_close(a, again, atol=0, rtol=0)
        self.assertFalse(torch.equal(a, b))

    def test_validation_only_and_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "toy.h5"
            fixture(path)
            cfg = dict(self.cfg, warmup=2, num_anchors=2, anchor_interval=3)
            with h5py.File(path, "r+") as f:
                f["drifting_gratings/orientation"][:] = self.angles[:200]
                # Distinct patterns to ensure candidate losses differ.
                f["spikes/unit_index"][:] = np.random.default_rng(42).integers(0, 3, 1000)
            x, _, split, meta = bin_session(path, cfg, include_test=False)
            self.assertEqual((len(x), *map(len, split)), (185, 170, 15))
            np.testing.assert_array_equal(meta["trial_ids"], np.arange(185))
            run(root, [path], cfg)
            with (root / "pairs.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            with np.load(root / "toy.npz", allow_pickle=False) as data:
                np.testing.assert_array_equal(data["retentions"], [1., *cfg["probe_grid"], 0.])
                z, truth = data["logits"].astype(float), data["truth"]
                self.assertEqual(z.shape, (8, 7, 15, 5))
                np.testing.assert_array_equal(z[::2, 0], z[1::2, 0])
                loss = np.mean(np.logaddexp.reduce(z, 3)-z[:, :, np.arange(len(truth)), truth], axis=2)
                gain = loss[:, 1] - loss[:, -2]
                np.testing.assert_allclose([float(r["interaction"]) for r in rows],
                                           gain[::2]-gain[1::2], atol=1e-12)
                self.assertGreater(abs(gain).max(), 0)
