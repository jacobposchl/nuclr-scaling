"""CPU checks for temporal timing, paired trial accounting and scope."""

import unittest
from types import SimpleNamespace

from scripts import benchmark_vb_temporal as vb


class Event:
    def __init__(self, idx):
        self.idx = idx

    def elapsed_time(self, other):
        return other.idx - self.idx


class TestTiming(unittest.TestCase):
    def test_exclusive_stage_counts(self):
        a = {key: Event(i) for i, key in enumerate((*vb.STAGES, "end"))}
        b = {key: Event(2 * i) for i, key in enumerate((*reversed(vb.STAGES), "end"))}
        rows = [{"fwd": a, "bwd": b}] * 48
        r = vb.aggregate(rows, 2)
        for key in vb.STAGES:
            self.assertEqual(r["fwd"][key], 24)
            self.assertEqual(r["bwd"][key], 48)
            self.assertEqual(r["total"][key], 72)
        with self.assertRaises(RuntimeError):
            vb.aggregate(rows[:-1], 2)
        with self.assertRaises(RuntimeError):
            vb.aggregate([{"fwd": a, "bwd": a}] * 24, 1)

    def test_equal_work_summary(self):
        blocks = [
            {"mode": name, "allocated_gib": 60 + i, "ms": ms}
            for i in range(vb.ROUNDS)
            for name, ms in [("stock", 1200.0), ("save_p", 1000.0)]
        ]
        result = vb.results(blocks)
        self.assertEqual(result["stock"]["pairs_s"], 70)
        self.assertAlmostEqual(result["save_p"]["speedup_pct"], 20)
        self.assertEqual(result["save_p"]["peak_gib"], 63)
        self.assertNotIn("save_p", vb.results(blocks[:-1]))

    def test_scope_excludes_spatial(self):
        m = SimpleNamespace(heads=4, dim_head=64, rotate_value=True)
        model = SimpleNamespace(
            t_blocks=[(m, None)] * 2, st_blocks=[(None, None, m, None)] * 4
        )
        self.assertEqual(vb.temporal(model), [m] * 6)
        m.rotate_value = False
        with self.assertRaises(RuntimeError):
            vb.temporal(model)

    def test_replay(self):
        data = list(range(8))
        r = vb.Replay("sampler", data)
        self.assertEqual(len(r), 8)
        self.assertEqual(list(r), data)
        self.assertEqual(list(r), data)
