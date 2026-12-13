"""Categorical region controls must exclude held-out fitting and NuCLR values."""

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from src.artifacts.store import ArtifactStore, write_json
from src.artifacts.zen_region_ids import build_region_id_collection, region_codes
from src.models.decoders.patched_transformer_v2a import PatchedTransformerV2a


class RegionIdTests(unittest.TestCase):
    def setUp(self):
        self.protocol = dict(dataset_id="allen_visual_behavior", task="reward", recording_ids={}, subjects={})
        self.mapping = dict(A="A", A1="A", B="B", C="C", outside=None)
        self.rows = []
        for split, labels in (("train", ["B", "A", "A1", "outside"]),
                              ("val", ["A1", "C"]), ("test", ["B", "outside", "C"])):
            self.protocol["recording_ids"][split] = [split]
            self.protocol["subjects"][split] = [split]
            for i, label in enumerate(labels):
                self.rows.append(dict(dataset_id="allen_visual_behavior", session_id=split, subject_id=split,
                    unit_id=str(i), unit_uid=f"{split}/{i}", brain_region=label, firing_rate_hz=float(i)))

    def encode(self, rows=None, dimension=256):
        return region_codes(self.rows if rows is None else rows, self.protocol, self.mapping, dimension)

    def test_training_only_vocabulary_retains_rare_and_silent_neurons(self):
        values, summary = self.encode()
        self.assertEqual(summary["classes"], ["A", "B"])
        self.assertEqual(summary["active_dimensions"], 3)
        self.assertEqual(values.shape, (len(self.rows), 256))
        self.assertEqual(values.dtype, np.float32)
        np.testing.assert_array_equal(values.sum(axis=1), 1)
        self.assertFalse(values[:, 3:].any())
        changed = copy.deepcopy(self.rows)
        for row in changed[4:]:
            row["brain_region"] = "B"
        other, fitted = self.encode(changed)
        self.assertEqual(fitted["classes"], summary["classes"])
        np.testing.assert_array_equal(other[:4], values[:4])

    def test_same_region_codes_are_identical_across_animals_and_rates(self):
        values, _ = self.encode()
        np.testing.assert_array_equal(values[1], values[2])
        np.testing.assert_array_equal(values[1], values[4])
        changed = copy.deepcopy(self.rows)
        for row in changed:
            row["firing_rate_hz"] = 10000.
        np.testing.assert_array_equal(self.encode(changed)[0], values)

    def test_unseen_and_outside_gray_regions_share_explicit_other_code(self):
        values, summary = self.encode()
        self.assertEqual(summary["other_index"], 2)
        self.assertEqual(summary["splits"]["val"]["unseen_regions"], {"C": 1})
        self.assertEqual(summary["splits"]["test"]["other_neurons"], 2)
        for index in (3, 5, 7, 8):
            self.assertEqual(values[index, 2], 1.)

    def test_unknown_acronyms_insufficient_dimension_and_animal_overlap_fail(self):
        changed = copy.deepcopy(self.rows)
        changed[-1]["brain_region"] = "typo"
        with self.assertRaisesRegex(ValueError, "Unrecognized"):
            self.encode(changed)
        with self.assertRaisesRegex(ValueError, "dimension"):
            self.encode(dimension=2)
        protocol = copy.deepcopy(self.protocol)
        protocol["subjects"]["test"] = ["train"]
        changed = copy.deepcopy(self.rows)
        for row in changed:
            if row["session_id"] == "test":
                row["subject_id"] = "train"
        with self.assertRaisesRegex(ValueError, "leakage"):
            region_codes(changed, protocol, self.mapping, 256)

    def test_collection_preserves_order_and_sampling_without_reading_nuclr_values(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(ArtifactStore, "_published"), \
                patch("src.artifacts.zen_region_ids.beryl_gray_mapping", return_value=self.mapping):
            root = Path(folder)
            store = ArtifactStore(root / "artifacts")
            sampling = dict(protocol=dict(guard_seconds=20, window=20, stride=10))
            with store.build("collections", dict(sampling=sampling)) as (stage, source_id):
                sessions = []
                for split in ("train", "val", "test"):
                    rows = [row for row in self.rows if row["session_id"] == split]
                    shard = stage / split
                    shard.mkdir()
                    write_json(shard / "units.json", rows)
                    write_json(shard / "windows.json", [dict(index=0, start=0., end=20.)])
                    # Deliberately omit unit_mean: the builder must not read NuCLR values.
                    with h5py.File(shard / "embeddings.h5", "w") as handle:
                        handle["observation_count"] = np.ones(len(rows), dtype=np.int64)
                    sessions.append(dict(session_id=split, shard=split, units=len(rows), windows=1))
                write_json(stage / "index.json", dict(dimension=256, sessions=sessions))
            write_json(root / "embeddings.json", dict(collection_id=source_id))
            write_json(root / "protocol.json", self.protocol)
            for name in ("allen_structure_tree.csv", "beryl.npy", "source.txt"):
                (root / name).write_text("fixture")
            produced = build_region_id_collection(store, root, root)
            manifest = store.read("collections", produced["collection_id"])
            self.assertEqual(manifest["recipe"]["sampling"], sampling)
            self.assertIs(manifest["recipe"]["nuclr_values_used"], False)
            self.assertNotIn("checkpoint_id", manifest["recipe"])
            source = store.path("collections", source_id)
            target = store.path("collections", produced["collection_id"])
            for name in ("index.json", "train/units.json", "val/units.json", "test/units.json", "test/windows.json"):
                self.assertEqual((source / name).read_bytes(), (target / name).read_bytes())
            self.assertEqual(json.loads((target / "decoder_protocol.json").read_text()), self.protocol)
            arrays = []
            for split in ("train", "val", "test"):
                with h5py.File(target / split / "embeddings.h5") as handle:
                    arrays.append(handle["unit_mean"][:])
                    np.testing.assert_array_equal(handle["observation_count"][:], 1)
            np.testing.assert_array_equal(np.concatenate(arrays), self.encode()[0])

    def test_region_code_readin_receives_gradients_with_unchanged_input_dimension(self):
        torch.manual_seed(42)
        decoder = PatchedTransformerV2a(ctx_duration=.8, bin_size=.02, patch_size=.2,
            encoder=SimpleNamespace(emb_dim=256), dim_out=1, dim=16, num_heads=2,
            enc_layers=1, dec_layers=1, lin_dropout=0., rot_tmin=.02)
        values, _ = self.encode()
        output = decoder(uembs=torch.from_numpy(values[:4]), bins=torch.randint(0, 3, (4, 40)),
            unit_seqlen=torch.tensor([4]), query_ts=torch.tensor([.4]), query_seqlen=torch.tensor([1]))
        output.sum().backward()
        readin = decoder.uemb_readin[0]
        self.assertEqual(readin.in_features, 256)
        self.assertTrue(torch.isfinite(readin.weight.grad).all())
        self.assertGreater(readin.weight.grad[:, :3].abs().sum().item(), 0.)
        self.assertEqual(readin.weight.grad[:, 3:].abs().sum().item(), 0.)


if __name__ == "__main__":
    unittest.main()
