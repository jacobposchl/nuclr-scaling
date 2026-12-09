"""Coordinate and identity checks. Run inside an authorized compute step."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from src.artifacts.ccf_coordinates import build_coordinates, read_session, read_vc_metadata
from src.artifacts.store import file_digest
from src.datasets.ccf_coordinates import ALLEN_FIELDS, CoordinateStore, ccf_to_ibl, ibl_to_ccf, standardize


class CoordinateTests(unittest.TestCase):
    def test_bregma_axis_directions_and_fractional_coordinates(self):
        actual = ibl_to_ccf([[0, 0, 0], [.001, 0, 0], [0, .001, 0], [0, 0, -.001],
                             [.00000025, -.00000075, -.0000005]])
        np.testing.assert_allclose(actual, [[5400, 332, 5739], [5400, 332, 6739],
                                           [4400, 332, 5739], [5400, 1332, 5739],
                                           [5400.75, 332.5, 5739.25]], atol=1e-10)
        xyz = np.array([[.001234567, -.003456789, -.002345678]])
        np.testing.assert_allclose(ccf_to_ibl(ibl_to_ccf(xyz)), xyz, atol=1e-15)

    def test_source_specific_missing_and_alignment_quality(self):
        raw = [[0, 0, 0], [np.nan, 2, 3], [1, 2, 3], [-1, 2, 3], [13200, 2, 3]]
        rows = standardize(list("abcde"), raw, source="allen")
        np.testing.assert_array_equal(rows.available, [False, False, True, True, True])
        np.testing.assert_array_equal(rows.usable(), [False, False, True, False, False])
        self.assertEqual(rows.reason[-1], "outside_atlas_bounds")
        rows = standardize(list("abc"), np.zeros((3, 3)), source="ibl",
                           alignment_quality=["PASS", "FAIL", "WARNING"])
        self.assertTrue(rows.available.all())  # IBL zero is bregma, not missing.
        np.testing.assert_array_equal(rows.usable(), [True, False, True])
        np.testing.assert_array_equal(rows.usable(include_warnings=False), [True, False, False])
        inputs, mask = rows.model_inputs()
        self.assertTrue(np.isfinite(inputs).all())
        np.testing.assert_array_equal(inputs[1], [0, 0, 0])
        self.assertFalse(mask[1])
        self.assertEqual(rows.ccf_apdvml_um[1, 0], 5400)  # Raw evidence retained.

    def test_bad_shapes_duplicate_ids_and_unknown_conventions_fail(self):
        with self.assertRaises(ValueError):
            standardize(["a", "a"], np.zeros((2, 3)), source="ibl")
        with self.assertRaises(ValueError):
            ibl_to_ccf([1, 2, 3])
        with self.assertRaises(ValueError):
            standardize(["a"], [[1, 2, 3]], source="unknown")
        with self.assertRaises(ValueError):
            standardize(["a"], [[1, 2, 3]], source="ibl", alignment_quality=["maybe"])

    def fixture(self, folder):
        root = Path(folder)
        (root / "vb").mkdir()
        (root / "vc").mkdir()
        with h5py.File(root / "vb/123.h5", "w") as handle:
            handle["units/id"] = [11, 22]
            for key, values in zip(ALLEN_FIELDS, [[6000, 0], [2000, 0], [8000, 0]]):
                handle[f"units/{key}"] = values
        with h5py.File(root / "vc/456.h5", "w") as handle:
            handle["units/id"] = np.array(["77/5/33", "77/6/44", "77/7/55"], dtype="S")
        metadata = root / "vc.csv"
        keys = ["unit_id", "session_id", "probe_id", "probe_channel_number", *ALLEN_FIELDS]
        with metadata.open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(keys)
            writer.writerow([33, 456, 77, 5, 7000, 1000, 8000])
            writer.writerow([44, 456, 77, 6, "", "", ""])
        (root / "source.json").write_text(json.dumps({"sha256": file_digest(metadata)}))
        registry = root / "registry.json"
        registry.write_text(json.dumps({"schema_version": 1, "root": str(root), "datasets": {
            "allen_visual_behavior": {"directory": "vb"}, "allen_visual_coding": {"directory": "vc"}}}))
        return root, registry, metadata

    def test_artifact_roundtrip_reorder_subset_missing_id_and_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            root, registry, metadata = self.fixture(folder)
            path = build_coordinates(registry, metadata, artifact_root=root / "artifacts")
            with CoordinateStore(path) as store:
                rows = store.lookup("allen_visual_behavior", "123", ["22", "11"])
                np.testing.assert_array_equal(rows.usable(), [False, True])
                np.testing.assert_array_equal(rows.ccf_apdvml_um[1], [6000, 2000, 8000])
                selected = store.lookup("allen_visual_coding", "456", ["77/7/55", "77/5/33", "77/6/44"])
                self.assertEqual(selected.reason.tolist(), ["metadata_unmatched", "ok", "nonfinite"])
                with self.assertRaises(KeyError):
                    store.lookup("allen_visual_behavior", "123", ["missing"])
                self.assertEqual(len(store.lookup("allen_visual_behavior", "123", []).unit_ids), 0)
            with h5py.File(path / "coordinates.h5", "r+") as handle:
                handle["allen_visual_behavior/123/ccf_apdvml_um"][0, 0] = 123
            with self.assertRaisesRegex(ValueError, "corrupt"):
                CoordinateStore(path)

    def test_vc_join_rejects_wrong_recording_probe_or_channel(self):
        with tempfile.TemporaryDirectory() as folder:
            root, _, metadata = self.fixture(folder)
            vc, _ = read_vc_metadata(metadata)
            for key in ("session_id", "probe_id", "probe_channel_number"):
                original = vc["33"][key]
                vc["33"][key] = "999"
                with self.assertRaisesRegex(ValueError, "identity mismatch"):
                    read_session(root / "vc/456.h5", "allen_visual_coding", vc)
                vc["33"][key] = original


if __name__ == "__main__":
    unittest.main()
