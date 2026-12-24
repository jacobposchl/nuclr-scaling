"""Exact timestamp lookup on small in-memory HDF5 recordings."""

from contextlib import nullcontext
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from src.datasets import allen_sessions as sessions


class IndexedWindowsTest(unittest.TestCase):
    def setUp(self):
        source = h5py.File("windows.h5", "w", driver="core", backing_store=False)
        self.addCleanup(source.close)
        self.source = source
        self.origin = 2.25
        self.times = np.repeat(self.origin + np.arange(0, 120, .25), 3)
        self.offsets = np.searchsorted(self.times, self.origin + np.arange(121))
        source["spikes/timestamps"] = self.times
        source["spikes/unit_index"] = np.arange(len(self.times)) % 2
        source["spikes/timestamp_indices_1s"] = self.offsets
        for prefix in ("spikes/domain", "domain"):
            source[prefix + "/start"] = [self.origin]
            source[prefix + "/end"] = [self.origin + 120]
        source.create_group("subject").attrs["id"] = "mouse"
        source["units/id"] = [1, 2]
        source["units/probe_id"] = [2, 1]
        source["units/area"] = [1, 1]
        self.cfg = json.dumps({"schema_version": 1, "root": ".", "datasets": {
            "data": {"directory": ".", "domain": "domain", "region_key": "area",
                     "probe_key": "probe_id"}}})
        for p in (patch.object(h5py, "File", return_value=nullcontext(source)),
                  patch.dict(os.environ, NUCLR_INDEXED_WINDOWS="1", NUCLR_VERIFY_INDEXED_WINDOWS="0")):
            p.start()
            self.addCleanup(p.stop)

    def registry(self):
        with patch.object(Path, "read_text", return_value=self.cfg):
            return sessions.AllenRegistry("test.json")

    def test_one_slice_exactly_matches_scalar_hdf5_bounds(self):
        for dtype in (np.float32, np.float64):
            ts = self.source.create_dataset(dtype.__name__, data=self.times.astype(dtype))
            key = self.origin + 10
            for start, end in [(self.origin, key), (key, key + 20), (key + .01, key + .02),
                               (key + 1e-10, key + 20 + 1e-10),
                               (np.float64(key + 1e-10), np.float64(key + 20 + 1e-10)),
                               (key - 1e-10, key + 20 - 1e-10),
                               (self.origin + 100, self.origin + 120)]:
                with self.subTest(dtype=dtype, start=start, end=end):
                    expected = sessions.lower_bound(ts, start), sessions.lower_bound(ts, end)
                    reads = []

                    class Reader:
                        def __len__(self):
                            return len(ts)

                        def __getitem__(self, k):
                            reads.append(k)
                            return ts[k]

                    lo, hi, raw = sessions._indexed_window(Reader(), start, end,
                                                          (self.origin, self.offsets))
                    self.assertEqual(len(reads), 1)
                    self.assertIsInstance(reads[0], slice)
                    self.assertEqual((lo, hi), expected)
                    np.testing.assert_array_equal(raw, ts[lo:hi])

    def test_invalid_brackets_including_duplicate_start_fall_back(self):
        f = self.source
        a, b = self.origin + 10, self.origin + 30
        for slot, delta in [(10, 1), (30, -1)]:
            bad = self.offsets.copy()
            bad[slot] += delta
            f["spikes/timestamp_indices_1s"][:] = bad
            registry = self.registry()
            desc = registry.describe("data", "1")
            self.assertEqual(registry.indexed_session_count, 1)
            self.assertIsNone(sessions._indexed_window(f["spikes/timestamps"], a, b, desc["_window_index"]))
            with patch.dict(os.environ, NUCLR_VERIFY_INDEXED_WINDOWS="1"):
                actual = registry.window("data", "1", a, b, desc).spikes
            self.assertEqual(registry.verified_indexed_windows, 0)
            lo, hi = self.offsets[[10, 30]]
            np.testing.assert_array_equal(actual.timestamps, self.times[lo:hi] - a)
            np.testing.assert_array_equal(actual.unit_index, 1 - np.arange(lo, hi) % 2)

    def test_missing_malformed_and_recording_sized_hints(self):
        f = self.source
        for offsets in (None, [0], [0, 2, 1], [0, 1.5], [0, len(self.times) + 1], [[0, 1]]):
            if "spikes/timestamp_indices_1s" in f:
                del f["spikes/timestamp_indices_1s"]
            if offsets is not None:
                f["spikes/timestamp_indices_1s"] = offsets
            registry = self.registry()
            actual = registry.window("data", "1", self.origin, self.origin + 1)
            self.assertEqual(registry.indexed_session_count, 0)
            np.testing.assert_array_equal(actual.spikes.timestamps, self.times[:12] - self.origin)
        self.assertIsNone(sessions._indexed_window(f["spikes/timestamps"], self.origin,
                                                 self.origin + 1, (self.origin, [0, len(self.times)])))

    def test_opt_in_and_live_comparison(self):
        with patch.dict(os.environ, NUCLR_INDEXED_WINDOWS="0"):
            plain = self.registry()
            expected = plain.window("data", "1", 12., 32.).spikes
            self.assertEqual(plain.indexed_session_count, 0)
        registry = self.registry()
        desc = registry.describe("data", "1")
        registry.window("data", "1", 12., 32., desc)
        self.assertEqual(registry.verified_indexed_windows, 0)
        with patch.dict(os.environ, NUCLR_VERIFY_INDEXED_WINDOWS="1"):
            actual = registry.window("data", "1", 12., 32., desc).spikes
            self.assertEqual(registry.verified_indexed_windows, 1)
            np.testing.assert_array_equal(actual.timestamps, expected.timestamps)
            np.testing.assert_array_equal(actual.unit_index, expected.unit_index)
            with patch.object(sessions, "_indexed_window", return_value=(0, 0, self.times[:0])):
                with self.assertRaisesRegex(AssertionError, "indexed"):
                    registry.window("data", "1", 12., 32., desc)
            self.assertEqual(registry.verified_indexed_windows, 1)
