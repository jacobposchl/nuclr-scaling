"""Region interventions must preserve identity and exclude held-out animals from fitting."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from src.artifacts.store import ArtifactStore, write_json
from src.artifacts.zen_region_components import fit_components, project_components, derive_component
from scripts.run_zen_vb_region_queue import verify_component_baseline, verify_validation


class RegionComponentsTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.rows, values = [], []
        self.protocol = dict(recording_ids={}, subjects={})
        self.mapping = dict(A="A", B="B", C="C")
        for split, count in (("train", 6), ("val", 2), ("test", 2)):
            self.protocol["recording_ids"][split], self.protocol["subjects"][split] = [], []
            for animal in range(count):
                subject = f"{split}{animal}"
                self.protocol["subjects"][split].append(subject)
                self.protocol["recording_ids"][split].append(subject)
                for region, label in enumerate(self.mapping):
                    for neuron in range(8):
                        value = rng.normal(size=8)
                        value[region] += 2
                        values.append(value)
                        uid = f"{subject}/{label}{neuron}"
                        self.rows.append(dict(dataset_id="allen_visual_behavior", session_id=subject,
                            subject_id=subject, subject_uid=subject, unit_uid=uid, unit_id=uid,
                            brain_region=label, firing_rate_hz=1.))
        self.values = np.array(values)

    def fit(self, values=None, rows=None, protocol=None):
        return fit_components(self.values if values is None else values,
            self.rows if rows is None else rows, self.protocol if protocol is None else protocol,
            self.mapping, min_neurons=5, min_animals=3)

    def test_split_reconstructs_and_removes_only_fitted_score_contrasts(self):
        fitted = self.fit()
        parts = project_components(self.values, fitted)
        mean = fitted["mean"]
        np.testing.assert_allclose(parts["region"] + parts["residual"] - mean, self.values, atol=1e-12)
        np.testing.assert_allclose((parts["residual"] - mean) @ fitted["contrasts"].T, 0, atol=1e-12)
        np.testing.assert_allclose(parts["region"] @ fitted["contrasts"].T,
                                   self.values @ fitted["contrasts"].T, atol=1e-12)
        np.testing.assert_allclose(fitted["region_basis"].T @ fitted["residual_basis"], 0, atol=1e-12)
        self.assertEqual(fitted["region_basis"].shape, (8, 2))
        for part in parts.values():
            self.assertEqual(part.shape, self.values.shape)
            np.testing.assert_allclose(part[fitted["splits"]["train"]].mean(axis=0), mean, atol=1e-12)

    def test_heldout_values_and_labels_cannot_change_projection(self):
        first = self.fit()
        values, rows = self.values.copy(), copy.deepcopy(self.rows)
        for i in np.concatenate([first["splits"]["val"], first["splits"]["test"]]):
            values[i] *= 1000
            rows[i]["brain_region"] = "UNSEEN_HELDOUT_LABEL"
        second = self.fit(values, rows)
        for key in ("mean", "region_basis", "residual_basis", "selected", "classes"):
            np.testing.assert_array_equal(first[key], second[key])

    def test_animal_overlap_and_missing_recordings_are_rejected(self):
        rows, protocol = copy.deepcopy(self.rows), copy.deepcopy(self.protocol)
        for row in rows:
            if row["subject_id"] == "val0":
                row["subject_id"] = "train0"
        protocol["subjects"]["val"][0] = "train0"
        with self.assertRaisesRegex(ValueError, "leakage"):
            self.fit(rows=rows, protocol=protocol)
        protocol = copy.deepcopy(self.protocol)
        protocol["recording_ids"]["test"].append("absent")
        with self.assertRaisesRegex(ValueError, "coverage"):
            self.fit(protocol=protocol)

    def test_derived_collection_preserves_metadata_counts_and_source(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(ArtifactStore, "_published"):
            store = ArtifactStore(folder)
            recipe = dict(checkpoint_id="encoder", sampling=dict(protocol={"guard_seconds": 20}))
            rows, values = self.rows[:24], self.values[:24]
            with store.build("collections", recipe) as (stage, parent):
                shard = stage / "session-0"
                shard.mkdir()
                write_json(shard / "units.json", rows)
                write_json(shard / "windows.json", [[0, 20]])
                write_json(stage / "index.json", dict(dimension=8, sessions=[dict(shard="session-0", units=24)]))
                with h5py.File(shard / "embeddings.h5", "w") as f:
                    f["unit_mean"] = values.astype(np.float32)
                    f["observation_count"] = np.arange(1, 25)
            original = store.read("collections", parent)
            child = derive_component(store, parent, "a" * 64, "residual", values * .5, rows)
            derived = store.read("collections", child)
            self.assertEqual(derived["recipe"]["sampling"], recipe["sampling"])
            self.assertEqual(derived["recipe"]["parent_collection"], parent)
            for filename in ("index.json", "session-0/units.json", "session-0/windows.json"):
                key = str(Path(filename))  # ArtifactStore uses the writing host's path separators.
                self.assertEqual(original["files"][key], derived["files"][key])
            with h5py.File(store.path("collections", child) / "session-0/embeddings.h5") as f:
                np.testing.assert_array_equal(f["observation_count"][:], np.arange(1, 25))
                np.testing.assert_allclose(f["unit_mean"][:], values * .5, rtol=1e-6)
            self.assertEqual(store.read("collections", parent), original)

    def test_runner_accepts_only_collection_change_and_complete_validation(self):
        baseline = dict(seed=42, batch_size=128, micro_batch_size=None,
                        unit_encoder=dict(collection_id="original", missing_policy="error"))
        current = copy.deepcopy(baseline)
        current["unit_encoder"]["collection_id"] = "residual"
        verify_component_baseline(baseline, current)
        current["batch_size"] = 64
        with self.assertRaisesRegex(ValueError, "batch_size"):
            verify_component_baseline(baseline, current)
        coverage = {"test": dict(missing_units=0, units=10)}
        validation = dict(status="passed", zen_reference_behavior=True, reward_protocol="change_aligned",
            context_window=.8, batch_size=128, num_workers=25, persistent_workers=True,
            split_counts={"train": 73}, embedding_source=dict(collection_id="new", recipe={}, coverage=coverage))
        verify_validation(validation, dict(recording_counts={"train": 73}), dict(coverage=coverage), "new", {})
        validation["status"] = "failed"
        with self.assertRaisesRegex(ValueError, "Validation differs"):
            verify_validation(validation, dict(recording_counts={"train": 73}), dict(coverage=coverage), "new", {})


if __name__ == "__main__":
    unittest.main()
