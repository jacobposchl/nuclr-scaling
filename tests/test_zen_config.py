"""Lightweight config and split audits; no numeric imports or recording reads."""

import ast
import hashlib
import json
from pathlib import Path
import unittest

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.decoding.protocol import split_manifest


PROJECT = Path(__file__).resolve().parents[1]


class ZenConfigTests(unittest.TestCase):
    def test_ibl_defaults_use_explicit_cache_and_reference_evaluation(self):
        with initialize_config_dir(version_base="1.2", config_dir=str(PROJECT / "configs")):
            for name in ("train_zen_ibl", "train_zen_ibl_ccf"):
                cfg = compose(config_name=name)
                self.assertTrue(OmegaConf.is_missing(cfg.unit_encoder, "embs_path"))
                cfg = compose(config_name=name, overrides=["unit_encoder.embs_path=ibl.pt"])
                self.assertEqual(cfg.unit_encoder.embs_path, "ibl.pt")
                self.assertEqual(cfg.unit_encoder.missing_policy, "zero")
                self.assertTrue(cfg.unit_encoder.reference_ibl_cache)
                self.assertEqual(cfg.unit_encoder.ctx_duration, 20.)
                self.assertFalse(cfg.unit_encoder_train.enable)
                self.assertTrue(cfg.zen_reference_behavior)
                self.assertTrue(cfg.model_ema.enable)
                self.assertIsNone(cfg.micro_batch_size)
                self.assertEqual(cfg.dataset.schema, "bwb_v0.1.0")
                legacy = compose(config_name=name, overrides=[
                    "unit_encoder=zen_nuclr_ibl_e10", "zen_reference_behavior=false"])
                self.assertFalse(legacy.zen_reference_behavior)
                self.assertEqual(legacy.unit_encoder.missing_policy, "error")

    def test_all_tasks_and_embedding_presets_match_reference_protocol(self):
        references = json.loads((PROJECT / "configs/references/zen_ibl_may01.json").read_text())["runs"]
        with initialize_config_dir(version_base="1.2", config_dir=str(PROJECT / "configs")):
            for task, run in references.items():
                for embeddings in ("zen_ibl_cache", "zen_reference", "zen_nuclr_ibl_e10", "zen_nuclr_scaled_e10", "zen_nuclr_42m_e10",
                                   "zen_nuclr_42m_deep_e5", "zen_nuclr_42m_deep_e10"):
                    cfg = OmegaConf.to_container(compose(config_name="train_zen_ibl", overrides=[
                        f"task={task}", f"unit_encoder={embeddings}"]), resolve=True)
                    for key, value in run["config"].items():
                        if key == "unit_encoder":
                            continue  # The intended experimental variable.
                        if key == "dataset":
                            self.assertEqual({k: cfg[key][k] for k in value}, value)
                        else:
                            self.assertEqual(cfg[key], value, (task, embeddings, key))
                    self.assertFalse(cfg["unit_encoder_train"]["enable"])
                    self.assertTrue(cfg["ckpt"]["enable"])

    def test_split_counts_and_disjoint_animals(self):
        result = split_manifest()
        self.assertEqual(result["recording_counts"], {"train": 288, "val": 40, "test": 29})
        self.assertEqual(result["subject_counts"], {"train": 94, "val": 12, "test": 13})

    def test_decoder_architecture_matches_source(self):
        references = json.loads((PROJECT / "configs/references/zen_ibl_may01.json").read_text())
        tree = ast.parse((PROJECT / "src/models/decoders/patched_transformer_v2a.py").read_text())
        decoder = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                       and node.name == "PatchedTransformerV2a")
        self.assertEqual(hashlib.sha256(ast.dump(decoder).encode()).hexdigest(),
                         references["reference_decoder_class_ast_sha256"])


if __name__ == "__main__":
    unittest.main()
