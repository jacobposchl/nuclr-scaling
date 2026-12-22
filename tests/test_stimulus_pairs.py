"""Checks for the continuous 20 s / 120 s positive-pair audit."""
import unittest

import numpy as np

from scripts.audit_stimulus_pairs import DUR, GAP, LIMIT, POST, expected, measures, timeline, unit_matches


class PairTimingTests(unittest.TestCase):
    def test_single_interior_transition(self):
        # The midpoint crossing region is two triangles, each of area limit**2/2.
        valid = [(0., 1020.)]
        epochs = [(0., 510., "left"), (510., 1020., "right")]
        out = measures(expected(epochs, valid))
        self.assertAlmostEqual(out["midpoint_change_pct"], 100*LIMIT/(2*1000))
        self.assertAlmostEqual(out["different_pct"], 100*(LIMIT-DUR)**2/(2*LIMIT*1000))
        self.assertAlmostEqual(out["straddle_pct"], 100*(2*DUR-DUR**2/(2*LIMIT))/1000)
        self.assertAlmostEqual(out["unlabeled_pct"], 0)

    def test_multiple_intervals_and_end_truncation(self):
        # Every partner in either interval is possible. Start widths are 10 and 30.
        valid = [(0., 30.), (60., 110.)]
        out = measures(expected([(0., 30., "left"), (60., 110., "right")], valid))
        self.assertAlmostEqual(out["different_pct"], 100*2*.25*.75)
        self.assertAlmostEqual(out["straddle_pct"], 0)
        # A large gap makes cross-interval partners unreachable.
        valid = [(0., 30.), (300., 350.)]
        out = measures(expected([(0., 30., "left"), (300., 350., "right")], valid))
        self.assertAlmostEqual(out["same_block_pct"], 100)

    def test_vb_spontaneous_overlap(self):
        raw = [(10., 1210., "spontaneous"), (20., 920., "gabor"), (1210., 1510., "flash")]
        t = timeline([(0., 1510.)], raw)
        self.assertEqual([s[2] for s in t], [GAP, "spontaneous", "gabors", POST, "flashes"])
        c = expected(t, [(0., 1510.)])
        self.assertFalse(any({k[0], k[1]} == {"gabors","flashes"} for k in c))

    def test_expected_dropout(self):
        self.assertEqual(unit_matches(2), 2)
        self.assertAlmostEqual(unit_matches(3), 2.5**2/3)
        # n=4: both views retain two with probability 1/9. Of those, 1/6 are disjoint.
        self.assertAlmostEqual(unit_matches(4), 9/4 / (1-1/54))
