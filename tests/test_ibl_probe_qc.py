"""Probe exclusion must preserve spike-to-unit alignment and data provenance."""

import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from src.datasets.allen_multi import AllenMultiDataset
from src.datasets.allen_sessions import AllenRegistry


class ProbeQCTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "1.h5"
        with h5py.File(self.path, "w") as f:
            f.create_group("subject").attrs["id"] = "mouse"
            f["units/id"] = [10, 11, 12, 13]
            f["units/probe_id"] = [2, 1, 3, 1]
            f["units/area"] = np.array(["VISp"] * 4, dtype="S")
            f["units/qc_neural"] = np.array(["WARNING", "FAIL", "PASS", "FAIL"], dtype="S")
            f["spikes/timestamps"] = [0.1, 0.2, 0.3, 0.4, 0.5]
            f["spikes/unit_index"] = [3, 2, 0, 1, 2]
            f["spikes/domain/start"], f["spikes/domain/end"] = [0.], [30.]
            f["domain/start"], f["domain/end"] = [0.], [30.]
        self.registry_path = self.root / "registry.json"
        self.registry_path.write_text(json.dumps({"schema_version": 1, "root": str(self.root),
            "datasets": {"ibl": {"directory": ".", "domain": "domain", "subject_namespace": "ibl",
                                 "region_key": "area", "probe_key": "probe_id"}}}))
        self.manifest = self.root / "split.json"
        self.manifest.write_text(json.dumps({"schema_version": 1, "partitions": {
            "pretrain": [{"dataset_id": "ibl", "sessions": ["1"]}], "eval": []}}))

    def dataset(self, **kwargs):
        kwargs.setdefault("probe_qc", "exclude_fail")
        return AllenMultiDataset(self.root, "pretrain", "train+val", self.registry_path,
                                 self.manifest, **kwargs)

    def test_training_policy_removes_failed_units_and_spikes(self):
        ds = self.dataset()
        registry = ds.registry
        desc = registry.describe("ibl", "1")
        self.assertEqual([row["unit_id"] for row in desc["rows"]], ["10", "12"])
        self.assertEqual([row["qc_neural"] for row in desc["rows"]], ["WARNING", "PASS"])
        window = registry.window("ibl", "1", 0., 1., desc)
        np.testing.assert_allclose(window.spikes.timestamps, [.2, .3, .5])
        np.testing.assert_array_equal(window.spikes.unit_index, [1, 0, 1])
        self.assertEqual(ds.provenance["sources"][0]["spec"]["probe_qc"], "exclude_fail")

    def test_historical_registry_and_explicit_source_policy_preserve_units(self):
        self.assertEqual(len(AllenRegistry(self.registry_path).describe("ibl", "1")["rows"]), 4)
        ds = self.dataset(probe_qc="source")
        self.assertEqual(len(ds.get_unit_ids()), 4)
        self.assertEqual(ds.provenance["probe_qc"], "source")

    def test_missing_qc_is_rejected_instead_of_silently_ignored(self):
        with h5py.File(self.path, "r+") as f:
            del f["units/qc_neural"]
        with self.assertRaisesRegex(ValueError, "Missing units/qc_neural"):
            self.dataset()

    def test_mixed_labels_within_probe_are_rejected(self):
        with h5py.File(self.path, "r+") as f:
            f["units/qc_neural"][3] = b"PASS"
        with self.assertRaisesRegex(ValueError, "Inconsistent neural QC"):
            self.dataset()

    def test_all_fail_session_is_rejected_with_cohort_guidance(self):
        with h5py.File(self.path, "r+") as f:
            f["units/qc_neural"][:] = np.array(["FAIL"] * 4, dtype="S")
        with self.assertRaisesRegex(ValueError, "QC-eligible session manifest"):
            self.dataset()


if __name__ == "__main__":
    unittest.main()
