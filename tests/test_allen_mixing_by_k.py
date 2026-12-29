import unittest

import numpy as np
from scipy.spatial.distance import cdist

from scripts import allen_mixing_by_k as analysis


class MixingTest(unittest.TestCase):
    def test_all_prefixes_against_exhaustive_search(self):
        x = np.random.default_rng(123).normal(size=(120, 8)).astype(np.float32)
        mice = np.arange(len(x)) // 4
        d = cdist(x, x, "cosine")
        d[mice[:, None] == mice] = np.inf
        expected = np.argsort(d, kind="stable")[:, :100]
        ids = analysis.nearest(x, mice, 100, analysis.grid.merge_tile, 3, 23, 17)
        np.testing.assert_array_equal(ids, expected)
        curve, counts = analysis.mixing(ids, 85)
        for k, value in enumerate(curve, 1):
            vb = (expected[:85, :k] >= 85).mean()
            vc = (expected[85:, :k] < 85).mean()
            self.assertAlmostEqual(value, 50 * (vb + vc))
        expected_counts = ((expected[:, :10] >= 85) != (np.arange(120)[:, None] >= 85)).sum(1)
        np.testing.assert_array_equal(counts, expected_counts)
        self.assertEqual(counts.dtype, np.uint8)

    def test_ties_by_global_index_excluding_all_same_mouse_rows(self):
        x = np.ones((18, 2))
        mice = np.arange(len(x)) % 3
        expected = [np.flatnonzero(mice != mouse)[:10] for mouse in mice]
        for workers in (1, 3):
            ids = analysis.nearest(x, mice, 10, analysis.grid.merge_tile, workers, 5, 4)
            np.testing.assert_array_equal(ids, expected)

    def test_include_same_mouse_excludes_only_self_for_identical_vectors(self):
        x = np.ones((18, 2))
        mice = np.zeros(len(x), dtype=int)
        expected = [np.flatnonzero(np.arange(len(x)) != i)[:10] for i in range(len(x))]
        ids = analysis.nearest(x, mice, 10, analysis.grid.merge_tile, 3, 5, 4,
                               include_same_mouse=True)
        np.testing.assert_array_equal(ids, expected)

    def test_include_same_mouse_all_prefixes_against_exhaustive_search(self):
        x = np.random.default_rng(321).normal(size=(120, 8)).astype(np.float32)
        mice = np.arange(len(x)) // 4
        d = cdist(x, x, "cosine")
        np.fill_diagonal(d, np.inf)
        ids = analysis.nearest(x, mice, 100, analysis.grid.merge_tile, 3, 23, 17,
                               include_same_mouse=True)
        np.testing.assert_array_equal(ids, np.argsort(d, kind="stable")[:, :100])
        self.assertTrue((mice[ids] == mice[:, None]).any())
        d[mice[:, None] == mice] = np.inf
        filtered = np.argsort(d, kind="stable")[:, :100]
        self.assertTrue((analysis.mixing(ids, 84)[0] <= analysis.mixing(filtered, 84)[0]).all())

    def test_inclusive_reference_is_an_upper_bound(self):
        counts = np.zeros(12, np.uint8)
        analysis.check_reference("session", counts, 0.0, include_same_mouse=True)
        with self.assertRaisesRegex(ValueError, "outside"):
            analysis.check_reference("session", counts, 10.0, include_same_mouse=True)

    def test_session_metadata_row_order_eligibility_and_aggregate(self):
        index = [dict(dataset=d, session=s, animal=m, units=5)
                 for d, s, m in [("VB", "2", "a"), ("VB", "1", "a"),
                                 ("VB", "3", "b"), ("VC", "1", "c")]]
        uids = np.array([f"allen_visual_behavior/{s}/unit%2F{i}"
                         for i, s in enumerate(["1", "3", "1", "2"])]
                        + ["allen_visual_coding/1/3"])
        animals = np.array(["a", "b", "a", "a", "c"])
        mice = np.array([0, 1, 0, 0, 2])
        groups, eligible, summary = analysis.session_groups(index, uids, animals, mice, 4)
        np.testing.assert_array_equal(groups, [0, 2, 0, 1, 3])
        np.testing.assert_array_equal(eligible, [True, False, True, True, False])
        self.assertEqual(summary["VB"]["mice_by_session_count"], {"1": 1, "2": 1})
        self.assertEqual(summary["VB"]["queries_with_other_session"], 3)
        self.assertEqual(summary["VC"]["mice_with_multiple_sessions"], 0)
        ids = np.array([[3, 1], [2, 3], [1, 3], [0, 2], [1, 3]])
        report = analysis.session_neighbors(ids, mice, eligible, 4)
        self.assertEqual(report["VB"]["all_queries"], 50)
        self.assertAlmostEqual(report["VB"]["eligible_queries"], 200 / 3)
        self.assertIsNone(report["VC"]["eligible_queries"])
        with self.assertRaisesRegex(ValueError, "Recording metadata"):
            analysis.session_groups(index, uids, animals[::-1], mice, 4)

    def test_exclude_recording_keeps_other_sessions_from_same_mouse(self):
        x = np.random.default_rng(17).normal(size=(120, 8)).astype(np.float32)
        sessions = np.arange(len(x)) // 5
        mice = sessions // 2
        ids = analysis.nearest(x, mice, 100, analysis.grid.merge_tile, 3, 23, 17,
                               exclude_sessions=sessions)
        d = cdist(x, x, "cosine")
        d[sessions[:, None] == sessions] = np.inf
        np.testing.assert_array_equal(ids, np.argsort(d, kind="stable")[:, :100])
        self.assertTrue((mice[ids] == mice[:, None]).any())
        self.assertFalse((sessions[ids] == sessions[:, None]).any())
        with self.assertRaisesRegex(ValueError, "Invalid session exclusion"):
            analysis.nearest(x, mice, 100, analysis.grid.merge_tile, 1,
                             exclude_sessions=sessions, include_same_mouse=True)

    def test_reject_incomplete_neighborhood_and_zero_vectors(self):
        for x in (np.ones((12, 2)), np.zeros((12, 2))):
            with self.assertRaises(ValueError):
                analysis.nearest(x, np.zeros(12), 10, analysis.grid.merge_tile, 1)

    def test_reject_wrong_counts_even_if_score_matches(self):
        with self.assertRaisesRegex(ValueError, "10-NN mismatch"):
            analysis.check_reference("session", np.zeros(10, np.uint8),
                                     analysis.REFERENCE["session"][2])


if __name__ == "__main__":
    unittest.main()
