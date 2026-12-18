import random
import unittest
from scripts.nuclr_batch_plan import partition


class PlanningTests(unittest.TestCase):
    def test_pair_membership_and_peaks(self):
        rand = random.Random(42)
        for micro in [3, 4, 6, 14, 21]:
            for n in [1, 21, 42, 70, 84]:
                sizes = [rand.randrange(2000) for _ in range(n)]
                sizes[-1] = 0
                base = partition(sizes, micro, "consecutive")
                for method in ("balanced", "budget"):
                    bins = partition(sizes, micro, method, 1500)
                    self.assertEqual(sorted(i for g in bins for i in g), list(range(n)))
                    peak = max(sum(sizes[i] for i in g) for g in bins)
                    if method == "balanced":
                        self.assertEqual(list(map(len, bins)), list(map(len, base)))
                        self.assertLessEqual(peak, max(sum(sizes[i] for i in g) for g in base))
                    else:
                        self.assertLessEqual(peak, max(1500, max(sizes)))

    def test_six_pairs(self):
        sizes = [1200, 1100, 800, 700, 400, 300]
        self.assertEqual(partition(sizes, 2, "balanced"), [[0, 5], [1, 4], [2, 3]])
