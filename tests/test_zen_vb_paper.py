"""Paper-cache compatibility must preserve neuron identity and protocol checks."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hydra import compose, initialize_config_dir
import numpy as np
import torch

from src.decoding.protocol import decoder_protocol
from src.decoding.vb_protocol import audit_paper_embedding_cache
from src.models.unit_encoders.emb_table import EmbTable


PROJECT = Path(__file__).resolve().parents[1]


class PaperCacheTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "paper.pt"
        self.splits = {"train": ["1"], "val": ["2"], "test": ["3"]}
        self.cache = dict(
            meta=dict(dataset="AllenVisualBehaviorBenchmark", guard=20., window_length=20.,
                      step=10., domains="active block, cut before the test block in eval recordings"),
            train_uids=["1/a", "2/b"], eval_uids=["3/c"],
            train_embs=torch.arange(512, dtype=torch.float64).reshape(2, 256),
            eval_embs=torch.ones(1, 256, dtype=torch.float64))

    def audit(self):
        torch.save(self.cache, self.path)
        return audit_paper_embedding_cache(self.path, self.splits, self.directory.name)

    def test_paper_values_and_vb_coverage_without_ibl_qc(self):
        audit = self.audit()
        self.assertFalse(audit["exact_extraction_timestamps_verified"])
        table = EmbTable(embs_path=self.path, dataset_id="allen_visual_behavior")
        torch.testing.assert_close(table.embs[:2], self.cache["train_embs"].float())
        self.assertEqual(table.provenance["sha256"], audit["sha256"])
        units = SimpleNamespace(id=np.array(["2/b", "1/a"]))
        dataset = SimpleNamespace(split="train", recording_ids=["1"],
                                  get_recording=lambda rid: SimpleNamespace(units=units))
        table.connect_datasets(dataset)
        self.assertEqual(table.provenance["coverage"]["train"]["missing_units"], 0)
        units.id = np.array(["1/missing"])
        with self.assertRaisesRegex(ValueError, "no QC-retained neurons matched"):
            table.connect_datasets(dataset)

    def test_cache_rejects_wrong_splits_duplicate_ids_and_nonfinite_values(self):
        self.cache["eval_uids"] = ["1/a"]
        with self.assertRaisesRegex(ValueError, "Duplicate neuron"):
            self.audit()
        self.cache["eval_uids"] = ["4/c"]
        with self.assertRaisesRegex(ValueError, "recording split"):
            self.audit()
        self.cache["eval_uids"] = ["3/c"]
        self.cache["eval_embs"][0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            self.audit()

    def test_cache_metadata_and_existing_collection_guard_remain_required(self):
        self.cache["meta"]["guard"] = 0.
        with self.assertRaisesRegex(ValueError, "extraction metadata"):
            self.audit()
        with initialize_config_dir(version_base="1.2", config_dir=str(PROJECT / "configs")):
            cfg = compose(config_name="train_zen_vb", overrides=["unit_encoder.collection_id=" + "a" * 64,
                "dataset.reward_protocol=filtered_0.7s", "dataset.context_window=0.7",
                "zen_reference_behavior=false"])
        with patch("src.decoding.vb_protocol.split_manifest", return_value={}), \
             patch("src.artifacts.store.ArtifactStore.read", return_value={"recipe": {}}):
            with self.assertRaisesRegex(ValueError, "audited pre-test embedding collection"):
                decoder_protocol(cfg)

    def test_paper_protocol_records_unverified_extraction_domains(self):
        self.audit()
        with initialize_config_dir(version_base="1.2", config_dir=str(PROJECT / "configs")):
            cfg = compose(config_name="train_zen_vb", overrides=[
                "unit_encoder=zen_vb_paper", f"unit_encoder.embs_path={self.path}"])
        with patch("src.decoding.vb_protocol.split_manifest", return_value={"recording_ids": self.splits}):
            protocol = decoder_protocol(cfg)
        self.assertEqual(protocol["recording_ids"], self.splits)
        self.assertFalse(protocol["embedding_extraction"]["exact_extraction_timestamps_verified"])


if __name__ == "__main__":
    unittest.main()
