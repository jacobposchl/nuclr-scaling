"""CPU-only checks of workload accounting and overlap."""

import unittest

from scripts import benchmark_vb_concurrent as bench


def row(seed, start, step):
    return {
        "seed": seed,
        "gpu_uuid": "gpu1",
        "times": [start + i * step for i in range(bench.N + 1)],
        "capacity_gib": 178,
        "device_train_gib": 82,
        "device_stress_gib": 151,
    }


class TestConcurrent(unittest.TestCase):
    def test_time_to_finish_both(self):
        a, b = row(42, 0, 1), row(142, 1, 1.5)
        r = bench.combined([a, b])
        self.assertEqual(r["elapsed_s"], 49)
        self.assertEqual(r["overlap_s"], 31)
        self.assertEqual(r["individual_pairs_s"], [84, 56])
        self.assertAlmostEqual(r["pairs_s"], 2 * bench.N * 84 / 49)
        self.assertAlmostEqual(r["hours_for_two"], 49 / bench.N * 50176 / 3600)
        self.assertEqual(r["stress_free_gib"], 27)

    def test_equal_share_break_even(self):
        sequential = bench.combined([row(42, 0, 1)])
        concurrent = bench.combined([row(42, 0, 2), row(142, 0, 2)])
        self.assertEqual(sequential["pairs_s"], concurrent["pairs_s"])
        self.assertEqual(sequential["hours_for_two"], concurrent["hours_for_two"])

    def test_refuse_wrong_comparisons(self):
        a = row(42, 0, 1)
        for b in (
            row(42, 0, 1),
            row(142, 40, 1),
            dict(row(142, 0, 1), gpu_uuid="different"),
            dict(row(142, 0, 1), times=[]),
        ):
            with self.assertRaises(ValueError):
                bench.combined([a, b])

    def test_split_affinity(self):
        a, b = bench.cpu_split(range(56, 84), 2)
        self.assertEqual(len(a), 14)
        self.assertFalse(set(a) & set(b))
        self.assertEqual(sorted(a + b), list(range(56, 84)))
        with self.assertRaises(ValueError):
            bench.cpu_split(range(20), 2)

    def test_plan(self):
        self.assertEqual(bench.PLAN[-1], ("dual14", 14, (42, 142)))
        self.assertEqual({m for _, m, s in bench.PLAN if len(s) == 1}, {12, 14, 21})
        for _, m, seeds in bench.PLAN:
            self.assertFalse(set(seeds) & {43, 44})
            self.assertEqual(84 % m, 0)
