"""Metadata-only checks for excluding entire optotagging blocks."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import h5py
import numpy as np

from src.datasets.allen_sessions import AllenRegistry, windows


class OptotaggingIntervalsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.path = root / "1.h5"
        with h5py.File(self.path, "w") as f:
            f.create_group("subject").attrs["id"] = "mouse"
            f["units/id"] = [1]
            f["units/probe_id"] = [1]
            f["units/area"] = np.array(["VISp"], dtype="S")
            f["spikes/timestamps"] = []
            f["spikes/domain/start"], f["spikes/domain/end"] = [0.], [120.]
            f["domain/start"], f["domain/end"] = [0., 80.], [60., 120.]
            f["intervals/blocks/optotagging/start"] = [20., 90.]
            f["intervals/blocks/optotagging/end"] = [40., 100.]
        config = {"schema_version": 1, "root": str(root), "datasets": {
            "test": {"directory": ".", "domain": "domain",
                     "region_key": "area", "probe_key": "probe_id",
                     "optotagging": {"interval_path": "intervals/blocks/optotagging"}}}}
        registry_path = root / "registry.json"
        registry_path.write_text(json.dumps(config))
        self.registry = AllenRegistry(registry_path)
        self.spec = self.registry.spec("test")

    def test_registered_replacement_is_used_for_reads_and_provenance(self):
        replacement = self.path.parent / "private" / self.path.name
        replacement.parent.mkdir()
        replacement.write_bytes(self.path.read_bytes())
        with h5py.File(replacement, "r+") as f:
            del f["spikes/timestamps"]
            f["spikes/timestamps"] = [3., 8.]
            f["spikes/unit_index"] = [0, 0]
        self.spec["session_paths"] = {"1": str(replacement)}
        self.assertEqual(self.registry.sessions("test"), ["1"])
        self.assertEqual(self.registry.path("test", 1), replacement)
        self.assertEqual(self.registry.path("test", 2), self.path.parent / "2.h5")
        self.assertEqual(self.registry.describe("test", "1")["num_spikes"], 2)
        window = self.registry.window("test", "1", 0., 20.)
        np.testing.assert_array_equal(window.spikes.timestamps, [3., 8.])
        record = self.registry.fingerprint("test", ["1"])["files"][0]
        self.assertEqual(record["path"], str(replacement.resolve()))
        replacement.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Missing registered replacement"):
            self.registry.path("test", "1")

    def test_replacement_cannot_redirect_to_another_session(self):
        self.spec["session_paths"] = {"1": str(self.path.parent / "2.h5")}
        with self.assertRaisesRegex(ValueError, "Invalid replacement"):
            self.registry.path("test", "1")

    def test_excludes_whole_blocks_and_preserves_recording_gaps(self):
        desc = self.registry.describe("test", "1")
        self.assertEqual(desc["intervals"], [(0., 20.), (40., 60.), (80., 90.), (100., 120.)])
        self.assertEqual(list(windows(desc["intervals"], 20., 20.)),
                         [(0., 20.), (40., 60.), (100., 120.)])
        for start, end in [(10., 30.), (20., 40.), (50., 90.), (85., 105.)]:
            with self.assertRaisesRegex(ValueError, "gap"):
                self.registry.window("test", "1", start, end, desc)

    def test_session_metadata_excludes_overlapping_and_outside_blocks(self):
        self.spec["optotagging"] = {"intervals_by_session": {
            "1": [[-10., 10.], [20., 40.], [30., 50.], [100., 140.]]}}
        self.assertEqual(self.registry.describe("test", "1")["intervals"],
                         [(10., 20.), (50., 60.), (80., 100.)])

    def test_missing_metadata_fails_closed_but_verified_empty_is_allowed(self):
        self.spec["optotagging"] = {"interval_path": "missing"}
        with self.assertRaisesRegex(ValueError, "Missing optotagging"):
            self.registry.describe("test", "1")
        self.spec["optotagging"] = {"intervals_by_session": {}}
        with self.assertRaisesRegex(ValueError, "Missing optotagging"):
            self.registry.describe("test", "1")
        self.spec["optotagging"]["intervals_by_session"]["1"] = []
        self.assertEqual(self.registry.describe("test", "1")["intervals"],
                         [(0., 60.), (80., 120.)])

    def test_invalid_or_ambiguous_metadata_is_rejected(self):
        for intervals in ([[20., 10.]], [[float("nan"), 20.]], [[10., 20., 30.]]):
            with self.subTest(intervals=intervals):
                self.spec["optotagging"] = {"intervals_by_session": {"1": intervals}}
                with self.assertRaisesRegex(ValueError, "finite, increasing"):
                    self.registry.describe("test", "1")
        self.spec["optotagging"]["interval_path"] = "intervals/blocks/optotagging"
        with self.assertRaisesRegex(ValueError, "exactly one"):
            self.registry.describe("test", "1")

    def test_explicit_missing_timing_fallback_discards_only_the_recording_tail(self):
        with h5py.File(self.path, "r+") as f:
            f["stimulus_epochs/end"] = [30., 105.]
        self.spec["optotagging"] = {"intervals_by_session": {},
                                   "end_at_last_stimulus_sessions": ["1"]}
        desc = self.registry.describe("test", "1")
        self.assertEqual(desc["intervals"], [(0., 60.), (80., 105.)])
        with self.assertRaisesRegex(ValueError, "gap"):
            self.registry.window("test", "1", 90., 110., desc)
        self.spec["optotagging"]["intervals_by_session"]["1"] = []
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.registry.describe("test", "1")
        del self.spec["optotagging"]["intervals_by_session"]["1"]
        with h5py.File(self.path, "r+") as f:
            f["stimulus_epochs/end"][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite stimulus end"):
            self.registry.describe("test", "1")

    def test_both_contrastive_views_stay_outside_tagging(self):
        from torch_brain.data import Interval
        from torch_brain.datasets import DatasetIndex
        from src.datasets.constrastive_wrapper import ContrastiveDatasetWrapper

        selected = self.registry.describe("test", "1")["intervals"]
        intervals = {"test/1": Interval(start=np.array([a for a, b in selected]),
                                        end=np.array([b for a, b in selected]))}
        dataset = SimpleNamespace(get_sampling_intervals=lambda: intervals)
        wrapper = ContrastiveDatasetWrapper(dataset, tokenizer=None)
        wrapper.enable_two_views(max_distance=120., seed=42)
        for start, end in windows(selected, 20., 20.):
            first = DatasetIndex(recording_id="test/1", start=start, end=end)
            for _ in range(30):
                second = wrapper._get_second_view(first)
                self.assertTrue(any(a <= second.start and second.end <= b for a, b in selected))

    def test_verified_sidecar_is_read_only_and_fingerprinted(self):
        from src.datasets.allen_metadata import local_stimulus_digest
        from src.artifacts.store import file_digest

        with h5py.File(self.path, "r+") as f:
            f.create_group("session").attrs["id"] = "1"
            f["natural_scenes/timestamps"] = [5.]
            f["natural_scenes/start"], f["natural_scenes/end"] = [5.], [10.]
            digest = local_stimulus_digest(f)
        record = dict(session_id="1", local_stimulus_sha256=digest,
                      epochs=[dict(start=0., end=105., type="natural_scenes")])
        sidecar = self.path.with_suffix(".json")
        sidecar.write_text(json.dumps(record))
        self.spec["stimulus_epochs_cache"] = str(sidecar.parent)
        self.spec["optotagging"] = {"intervals_by_session": {},
                                   "end_at_last_stimulus_sessions": ["1"]}
        before = file_digest(self.path)
        self.assertEqual(self.registry.describe("test", "1")["intervals"],
                         [(0., 60.), (80., 105.)])
        self.assertEqual(before, file_digest(self.path))
        fingerprint = self.registry.fingerprint("test", ["1"])
        record["epochs"][0]["end"] = 110.
        sidecar.write_text(json.dumps(record))
        self.assertNotEqual(fingerprint, self.registry.fingerprint("test", ["1"]))
        record["local_stimulus_sha256"] = "incorrect"
        sidecar.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.registry.describe("test", "1")
        # Native metadata continues to work without relying on a sidecar.
        with h5py.File(self.path, "r+") as f:
            f["stimulus_epochs/end"] = [100.]
        self.assertEqual(self.registry.describe("test", "1")["intervals"],
                         [(0., 60.), (80., 100.)])


if __name__ == "__main__":
    unittest.main()
