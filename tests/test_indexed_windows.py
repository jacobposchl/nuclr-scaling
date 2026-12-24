"""Exact timestamp lookup on small in-memory HDF5 recordings."""

from contextlib import nullcontext
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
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

    def test_preload_preserves_scalar_precision_and_reordered_units_without_disk_reads(self):
        for dtype in (np.float32, np.float64):
            del self.source["spikes/timestamps"]
            self.source["spikes/timestamps"] = self.times.astype(dtype)
            with patch.dict(os.environ, NUCLR_INDEXED_WINDOWS="0"):
                registry = self.registry()
            desc = registry.describe("data", "1")
            inputs = [(12. + 1e-10, 32. + 1e-10), (np.float64(12. + 1e-10), np.float64(32. + 1e-10)),
                      (12., 32.), (12.01, 12.02), (self.origin, self.origin + 120)]
            reference = [registry.window("data", "1", a, b, desc).spikes for a, b in inputs]
            expected_bytes = len(self.times) * (np.dtype(dtype).itemsize + 2)
            report = registry.preload_windows({"data/1": ("data", "1", desc)}, max_bytes=expected_bytes)
            json.dumps(report, allow_nan=False)
            self.assertEqual((report["sessions"], report["events"], report["bytes"]),
                             (1, len(self.times), expected_bytes))
            _, times, indices = registry._ram_windows[("data", "1")]
            self.assertEqual((times.dtype, indices.dtype), (dtype, np.uint16))
            self.assertFalse(times.flags.writeable or indices.flags.writeable)
            with patch.object(h5py, "File", side_effect=AssertionError("unexpected disk read")):
                for (a, b), expected in zip(inputs, reference):
                    actual = registry.window("data", "1", a, b).spikes
                    self.assertEqual(actual.timestamps.dtype, expected.timestamps.dtype)
                    np.testing.assert_array_equal(actual.timestamps, expected.timestamps)
                    np.testing.assert_array_equal(actual.unit_index, expected.unit_index)
            self.assertEqual(registry.verified_ram_windows, 0)
            with patch.dict(os.environ, NUCLR_VERIFY_INDEXED_WINDOWS="1"):
                for a, b in inputs:
                    registry.window("data", "1", a, b, desc)
            self.assertEqual(registry.verified_ram_windows, len(inputs))

    def test_ram_live_check_rejects_changed_indices_and_bounds(self):
        registry = self.registry()
        desc = registry.describe("data", "1")
        registry.preload_windows({"data/1": ("data", "1", desc)})
        with patch.dict(os.environ, NUCLR_VERIFY_INDEXED_WINDOWS="1"):
            registry.window("data", "1", self.origin, self.origin + 1)
            self.source["spikes/unit_index"][0] = 1
            with self.assertRaisesRegex(AssertionError, "RAM window"):
                registry.window("data", "1", self.origin, self.origin + 1)
            self.source["spikes/unit_index"][0] = 0
            self.source["spikes/timestamps"][0] = self.origin - 1
            with self.assertRaisesRegex(AssertionError, "RAM window"):
                registry.window("data", "1", self.origin, self.origin + 1)
        self.assertEqual(registry.verified_ram_windows, 1)
        self.assertEqual(registry.verified_indexed_windows, 0)

    def test_preflight_budget_and_source_index_safety(self):
        registry = self.registry()
        desc = registry.describe("data", "1")
        records = {"data/1": ("data", "1", desc)}
        with patch.object(h5py.Dataset, "read_direct", side_effect=AssertionError("read before budget check")):
            with self.assertRaises(MemoryError):
                registry.preload_windows(records, max_bytes=len(self.times) * 10 - 1)
        for bad_index, unit_count in [(-1, 2), (2, 2), (65536, 70000)]:
            desc["source_unit_count"] = unit_count
            self.source["spikes/unit_index"][-1] = bad_index
            with self.assertRaisesRegex(ValueError, "source unit index"):
                registry.preload_windows(records)
            self.assertFalse(registry._ram_windows)

    def test_partial_cache_keeps_unselected_windows_lazy(self):
        registry = self.registry()
        desc = registry.describe("data", "1")
        registry.preload_windows({"data/1": ("data", "1", desc)})
        with patch.object(registry, "_disk_window", wraps=registry._disk_window) as disk:
            cached = registry.window("data", "1", 12., 32., desc)
            other = registry.window("data", "2", 12., 32., desc)
            disk.assert_called_once_with("data", "2", 12., 32., desc)
        np.testing.assert_array_equal(cached.spikes.timestamps, other.spikes.timestamps)
        with self.assertRaisesRegex(RuntimeError, "already"):
            registry.preload_windows({"data/1": ("data", "1", desc)})

    def test_shared_arrays_use_exact_budget_and_preserve_mixed_dtypes(self):
        registry = self.registry()
        desc = registry.describe("data", "1")
        n = len(self.times)
        plan = {("data", str(i)): ("windows.h5", desc, n, np.dtype(dt), np.dtype(np.int64))
                for i, dt in enumerate((np.float32, np.float64, np.float32))}
        required = sum(n * (entry[3].itemsize + 2) for entry in plan.values())
        cache = sessions._shared_spikes(plan, required)
        for key, entry in plan.items():
            del self.source["spikes/timestamps"]
            self.source["spikes/timestamps"] = self.times.astype(entry[3]) + int(key[1])
            sessions._read_spikes(key, entry, *cache[key][1:])
        for key, (_, times, ids) in cache.items():
            self.assertEqual((times.dtype, ids.dtype), (plan[key][3], np.uint16))
            np.testing.assert_array_equal(times, self.times.astype(times.dtype) + int(key[1]))
            np.testing.assert_array_equal(ids, np.arange(n) % 2)

    def test_invalid_reader_counts(self):
        for workers in (0, -1, 1.5, True):
            with self.assertRaisesRegex(ValueError, "workers"):
                self.registry().preload_windows({"one": None}, workers=workers)


@unittest.skipUnless(sys.platform == "linux", "requires Linux fork")
class ForkPreloadTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        path = self.root / "registry.json"
        path.write_text(json.dumps({"schema_version": 1, "root": str(self.root),
                                    "datasets": {"data": {"directory": "."}}}))
        self.registry = sessions.AllenRegistry(path)
        self.records = {}
        self.required = 0
        for i in range(7):
            dtype = np.float32 if i % 2 else np.float64
            n = 31 + i
            with h5py.File(self.root / f"{i}.h5", "w") as f:
                f["spikes/timestamps"] = np.arange(n, dtype=dtype) + i / 4
                f["spikes/unit_index"] = (np.arange(n) + i) % 3
            desc = dict(num_spikes=n, source_unit_count=3, intervals=[(0., 40.)],
                        order=np.array([2, 0]), rows=[dict(unit_uid=str(j), probe_uid="a") for j in (2, 0)])
            self.records[str(i)] = ("data", str(i), desc)
            self.required += n * (np.dtype(dtype).itemsize + 2)
        self.before = {p.pid for p in mp.active_children()}

    def tearDown(self):
        self.assertFalse({p.pid for p in mp.active_children()} - self.before)

    def test_real_hdf5_and_later_forked_loader(self):
        with patch.object(sessions, "_shared_spikes", side_effect=AssertionError("early allocation")):
            with self.assertRaises(MemoryError):
                self.registry.preload_windows(self.records, self.required - 1, workers=3)
        expected = {s: self.registry.window(ds, s, 3.125, 25.01, desc).spikes
                    for ds, s, desc in self.records.values()}
        report = self.registry.preload_windows(self.records, self.required, workers=3)
        self.assertEqual((report["workers"], report["bytes"]), (3, self.required))

        def compare():
            with patch.object(h5py, "File", side_effect=AssertionError("unexpected disk read")):
                for s, ref in expected.items():
                    actual = self.registry.window("data", s, 3.125, 25.01).spikes
                    self.assertEqual(actual.timestamps.dtype, ref.timestamps.dtype)
                    np.testing.assert_array_equal(actual.timestamps, ref.timestamps)
                    np.testing.assert_array_equal(actual.unit_index, ref.unit_index)
                    _, ts, ids = self.registry._ram_windows["data", s]
                    self.assertFalse(ts.flags.writeable or ids.flags.writeable)

        with patch.dict(os.environ, NUCLR_VERIFY_INDEXED_WINDOWS="0"):
            compare()
            loader = mp.get_context("fork").Process(target=compare)
            loader.start()
            loader.join(timeout=10)
            if loader.is_alive():
                loader.kill()
                loader.join()
            self.assertEqual(loader.exitcode, 0)

    def test_failed_child_read_rejects_entire_cache(self):
        with h5py.File(self.root / "2.h5", "r+") as source:
            source["spikes/unit_index"][-1] = 3
        with self.assertRaisesRegex(RuntimeError, "Invalid source unit index"):
            self.registry.preload_windows(self.records, workers=3)
        self.assertFalse(self.registry._ram_windows)

    def test_dead_and_stalled_readers_are_reaped(self):
        plan = {("d", "s"): (None, {}, 2, np.dtype("f8"), np.dtype("i4"))}
        cache = sessions._shared_spikes(plan, 20)
        for behavior, error in ((lambda *args: os._exit(17), RuntimeError),
                                (lambda *args: time.sleep(10), TimeoutError)):
            with patch.object(sessions, "_read_spikes", behavior), self.assertRaises(error):
                sessions._parallel_preload(plan, cache, 1, lambda key: None, timeout=.5)
