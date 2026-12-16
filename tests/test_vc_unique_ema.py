"""Tiny raw-spike fixtures and tests of the paired trial schedules."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from src.vc_unique_ema import PERIOD, classifier, decays, schedules, validate
from scripts.analyze_vc_unique_ema import bin_session, run


def fixture(path):
    n = 200
    t = 1. + np.arange(n) * 3
    with h5py.File(path, "w") as f:
        f.create_group("session").attrs["id"] = path.stem
        f.create_group("subject").attrs["id"] = "mouse"
        f["drifting_gratings/start"] = t
        f["drifting_gratings/end"] = t + 2.
        f["drifting_gratings/temporal_frequency"] = np.tile([1, 2, 4, 8, 15], n//5)
        f["drifting_gratings/orientation"] = np.zeros(n)
        for name, lo, hi in [("train", 0, 170), ("valid", 170, 185), ("test", 185, 200)]:
            f[f"drifting_gratings/{name}_mask"] = (np.arange(n) >= lo) & (np.arange(n) < hi)
        for prefix in ("", "spikes/"):
            f[prefix+"domain/start"] = [0.]
            f[prefix+"domain/end"] = [610.]
        f["units/area_name"] = [b"VISp", b"VISpm", b"CA1"]
        f["units/id"] = [b"a", b"b", b"c"]
        f["spikes/timestamps"] = (t[:, None] + [.001, .01, .022, 1.959, 2.1]).ravel()
        f["spikes/unit_index"] = np.tile([0, 0, 2, 1, 1], n)


class TestUniqueTrialEMA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cfg = json.loads((Path(__file__).resolve().parents[1]/"configs/analyses/vc_unique_ema.json").read_text())
        cls.y = np.tile(np.arange(5), 100)
        cls.plan = schedules(cls.y, np.arange(400), cls.cfg)

    def test_matched_schedules_and_controls(self):
        start = self.cfg["warmup"]
        for k, plan in self.plan.items():
            n = np.array([len(np.unique(ix)) for ix in plan])
            self.assertEqual(n.mean(), 40)
            m = decays(n, self.cfg)
            np.testing.assert_allclose(m["matched"][start:], np.sqrt(.99))
            if k != "constant":
                np.testing.assert_allclose(m["adaptive"][n == 80], .99)
                np.testing.assert_allclose(m["adaptive"][n == 10], .99**.125)
                self.assertTrue(m["inverted"][n == 80].min() > m["inverted"][n == 10].max())
                self.assertFalse(np.array_equal(m["shuffled"], m["adaptive"]))
            else:
                np.testing.assert_allclose(m["inverted"], m["adaptive"])
        self.assertEqual(PERIOD, 224)
        bad = self.plan["constant"].copy()
        bad[33, 0] = 490
        with self.assertRaises(ValueError):
            validate(dict(self.plan, constant=bad), self.y, np.arange(400), self.cfg)

    def test_repetition_gives_same_gradient(self):
        net = classifier(3).double()
        x = torch.randn(10, 3, 98, dtype=torch.float64)
        y = torch.arange(10) % 5
        g = torch.autograd.grad(F.cross_entropy(net(x), y), net.parameters())
        h = torch.autograd.grad(F.cross_entropy(net(x.repeat(8,1,1)), y.repeat(8)), net.parameters())
        for a, b in zip(g, h):
            torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)

    def test_binning_and_split_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"fixture.h5"
            fixture(path)
            x, _, splits, _ = bin_session(path, self.cfg)
            self.assertEqual(tuple(x.shape), (200, 2, 98))
            self.assertEqual(list(map(len, splits)), [170, 15, 15])
            self.assertEqual(x[0, 0].argmax().item(), 0)
            self.assertEqual(x[0, 1].argmax().item(), 97)
            with h5py.File(path, "r+") as f:
                f["drifting_gratings/test_mask"][0] = True
            with self.assertRaises(ValueError):
                bin_session(path, self.cfg)

    def test_small_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"fixture.h5"
            fixture(path)
            run(Path(tmp), [path], dict(self.cfg, cycles=1, warmup=2))
            with (Path(tmp)/"metrics.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 36)
            controls = {r["method"]:r for r in rows if r["regime"] == "constant"}
            self.assertEqual(controls["adaptive"]["test_ce"], controls["matched"]["test_ce"])
            self.assertTrue(all(np.isfinite(float(r["late_ce"])) for r in rows))
