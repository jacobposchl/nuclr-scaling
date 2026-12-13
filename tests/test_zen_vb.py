"""VB port checks. Run on authorized compute after embedding extraction ends."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
from hydra import compose, initialize_config_dir
import numpy as np
from omegaconf import OmegaConf
import torch
from torch_brain.batching import collate
from torch_brain.data import Data, Interval

from scripts.validate_zen_decoder import require_completed_extraction
from src.datasets.allen_vb_benchmark import AllenVisualBehaviorBenchmark
from src.decoding.protocol import decoder_protocol
from src.decoding import vb_protocol
from src.models.unit_encoders.emb_table import EmbTable


PROJECT = Path(__file__).resolve().parents[1]


class ZenVBTests(unittest.TestCase):
    def config(self):
        with initialize_config_dir(version_base="1.2", config_dir=str(PROJECT / "configs")):
            return compose(config_name="train_zen_vb", overrides=[
                "unit_encoder.collection_id=" + "a" * 64])

    def test_reference_recipe_and_explicit_vb_embedding_source(self):
        cfg = self.config()
        reference = json.loads(vb_protocol.REFERENCE.read_text())["recipe"]
        for key in ("batch_size", "num_epochs", "seed", "lr", "wd", "model_ema",
                    "early_stopping", "unit_dropout_min_units"):
            actual = OmegaConf.to_container(cfg[key]) if OmegaConf.is_config(cfg[key]) else cfg[key]
            self.assertEqual(actual, reference[key], key)
        self.assertEqual(cfg.dataset.context_window, .8)
        self.assertEqual(cfg.dataset.reward_protocol, "change_aligned")
        self.assertTrue(cfg.zen_reference_behavior)
        self.assertIsNone(cfg.micro_batch_size)
        self.assertEqual(cfg.num_workers, 25)
        self.assertTrue(cfg.persistent_workers)
        self.assertEqual(cfg.unit_encoder.dataset_id, "allen_visual_behavior")
        self.assertFalse(cfg.unit_encoder_train.enable)
        self.assertFalse(cfg.wandb_upload_code)
        self.assertNotIn("recording_level_qc", cfg.dataset)
        self.assertNotIn("schema", cfg.dataset)
        self.assertNotIn("ccf", cfg)
        splits, hashes = vb_protocol.recording_splits()
        self.assertEqual({s: len(ids) for s, ids in splits.items()}, reference["recording_counts"])
        self.assertEqual(len(hashes), 3)

    def test_ibl_manifest_remains_compatible_and_qc_required(self):
        with initialize_config_dir(version_base="1.2", config_dir=str(PROJECT / "configs")):
            cfg = compose(config_name="train_zen_ibl")
        with patch("src.decoding.protocol.split_manifest", return_value={"existing": "manifest"}):
            self.assertEqual(decoder_protocol(cfg), {"existing": "manifest",
                "data_schema": "bwb_v0.1.0", "evaluation_domain": "ts1_test_domain"})
            cfg.dataset.recording_level_qc = "neural"
            with self.assertRaisesRegex(ValueError, "recording_level_qc"):
                decoder_protocol(cfg)

    def test_vb_dispatch_does_not_use_ibl_and_rejects_wrong_domains(self):
        cfg = self.config()
        cfg.dataset.reward_protocol = "change_aligned"
        cfg.dataset.context_window = .8
        manifest = {"recipe": {"sampling": {"protocol": {
            "name": "zen_vbn_reward_change_aligned_pretest_v1", "reward_window": [0., .8],
            "guard_seconds": 20., "window_seconds": 20., "step_seconds": 10., "sessions": []}}}}
        with (patch("src.decoding.vb_protocol.split_manifest", return_value={"vb": True, "recordings": {}}) as vb,
              patch("src.artifacts.store.ArtifactStore.read", return_value=manifest)):
            self.assertEqual(decoder_protocol(cfg), {"vb": True, "recordings": {}})
            vb.assert_called_once_with(cfg.data_root, cfg.dataset.dirname, reward_protocol="change_aligned")
        cfg.unit_encoder.dataset_id = "ibl_brain_wide_bench_2026"
        with self.assertRaisesRegex(ValueError, "VB embedding"):
            decoder_protocol(cfg)
        cfg.unit_encoder.dataset_id = "allen_visual_behavior"
        cfg.dataset.split_pretrain_across_trials = True
        with self.assertRaisesRegex(ValueError, "recording splits"):
            decoder_protocol(cfg)

    def metadata_file(self, folder, rid="1", subject="mouse1"):
        path = Path(folder) / f"{rid}.h5"
        starts = np.arange(10., 110., 10.)
        with h5py.File(path, "w") as handle:
            handle.create_group("session").attrs["id"] = rid
            handle.create_group("subject").attrs["id"] = subject
            handle["units/id"] = [1, 2]
            handle["behavior/trials/change_time"] = starts
            handle["behavior/trials/reward_time"] = np.where(np.arange(10) % 2, starts + .3, np.nan)
            handle["intervals/blocks/active/start"] = [0.]
            handle["intervals/blocks/active/end"] = [120.]
        return path

    def test_reward_counts_and_final_40_percent_trial_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.metadata_file(folder)
            train = vb_protocol.reward_metadata(path, "train")
            test = vb_protocol.reward_metadata(path, "test")
            np.testing.assert_array_equal(train["starts"], np.arange(10., 110., 10.))
            np.testing.assert_array_equal(test["starts"], [70., 80., 90., 100.])
            np.testing.assert_array_equal(test["labels"], [False, True, False, True])
            self.assertEqual(test["all_windows"], 10)
            with h5py.File(path, "r+") as handle:
                handle["behavior/trials/change_time"][0] = np.nan
            self.assertEqual(len(vb_protocol.reward_metadata(path, "train")["starts"]), 9)

    def test_reference_collection_rejects_old_protocol_and_insufficient_guard(self):
        cfg = self.config()
        with tempfile.TemporaryDirectory() as folder:
            cfg.data_root, cfg.dataset.dirname = folder, "."
            metadata = vb_protocol.reward_metadata(self.metadata_file(folder), "test")
            source = dict(session_id="1", decoder_split="test", last_embedding_end=50.,
                          trial_metadata_sha256=metadata["trial_metadata_sha256"])
            sampling = dict(name="zen_vbn_reward_change_aligned_pretest_v1", reward_window=[0., .8],
                            guard_seconds=20., window_seconds=20., step_seconds=10., sessions=[source])
            manifest = {"recipe": {"sampling": {"protocol": sampling}}}
            protocol = {"recordings": {"test": {"1": {
                "trial_metadata_sha256": metadata["trial_metadata_sha256"]}}}}
            with (patch("src.decoding.vb_protocol.split_manifest", return_value=protocol),
                  patch("src.artifacts.store.ArtifactStore.read", return_value=manifest)):
                self.assertEqual(decoder_protocol(cfg), protocol)
                source["last_embedding_end"] = 50.1
                with self.assertRaisesRegex(ValueError, "held-out guard"):
                    decoder_protocol(cfg)
                source["last_embedding_end"] = 50.
                sampling["name"] = "zen_vbn_reward_0.7s_pretest_v1"
                with self.assertRaisesRegex(ValueError, "trial protocol"):
                    decoder_protocol(cfg)

    def test_protocol_rejects_animal_overlap_and_records_trial_fingerprints(self):
        with tempfile.TemporaryDirectory() as folder:
            for rid in ("1", "2", "3"):
                self.metadata_file(folder, rid, subject="mouse" + rid)
            splits = {"train": ["1"], "val": ["2"], "test": ["3"]}
            with patch.object(vb_protocol, "recording_splits", return_value=(splits, {})):
                result = vb_protocol.split_manifest(folder, ".")
                self.assertEqual(result["subject_counts"], {"train": 1, "val": 1, "test": 1})
                self.assertEqual(result["counts_before_context_and_inactive_unit_rejection"]["test"]["windows"], 4)
                self.assertEqual(len(result["recordings"]["train"]["1"]["trial_metadata_sha256"]), 64)
                with h5py.File(Path(folder) / "2.h5", "r+") as handle:
                    handle["subject"].attrs["id"] = "mouse1"
                with self.assertRaisesRegex(ValueError, "Overlapping VB train/val animals"):
                    vb_protocol.split_manifest(folder, ".")

    def test_reference_loader_change_windows_and_sliced_targets(self):
        ds = AllenVisualBehaviorBenchmark.__new__(AllenVisualBehaviorBenchmark)
        ds.task, ds.regime, ds.split = "reward", "pretrain", "train"
        ds.reward_protocol = "change_aligned"
        ds.split_pretrain_across_trials = False
        ds.CONTEXT_WINDOW = .8
        ds.task_cfg = {"type": "classification"}
        starts = np.arange(10., 110., 10.)
        rec = Data(domain=Interval(0., 120.), session=Data(id="1"),
            behavior=Data(domain=Interval(0., 120.), trials=Interval(
                start=starts - 2., end=starts + 2., change_time=starts,
                reward_time=np.where(np.arange(10) % 2, starts + .3, np.nan),
                timekeys=["start", "end", "change_time", "reward_time"])),
            intervals=Data(domain=Interval(0., 120.), blocks=Data(
                domain=Interval(0., 120.), active=Interval(0., 120.))))
        domain = ds._get_behavior_sampling_domain(rec, "train")
        np.testing.assert_allclose(domain.start, starts)
        ds.regime = "eval"
        test = ds._get_behavior_sampling_domain(rec, "test")
        np.testing.assert_allclose(test.start, [70., 80., 90., 100.])
        targets = collate([ds.get_target(rec.slice(s, e)) for s, e in zip(test.start, test.end)])
        torch.testing.assert_close(targets["values"].reshape(-1), torch.tensor([0., 1., 0., 1.]))
        np.testing.assert_allclose(targets["ts"], [.4] * 4)

    def test_filtered_reward_windows_labels_and_change_time_query(self):
        ds = AllenVisualBehaviorBenchmark.__new__(AllenVisualBehaviorBenchmark)
        ds.task, ds.regime, ds.split = "reward", "pretrain", "train"
        ds.reward_protocol, ds.CONTEXT_WINDOW = "filtered_0.7s", .7
        ds.task_cfg = {"type": "classification"}
        starts = np.array([10., 20., 30.]) - .45
        domain = Interval(0., 40.)
        all_trials = Interval(start=starts, end=starts + .7, target=np.array([1., 0., 1.]))
        rec = Data(domain=domain, session=Data(id="1"), intervals=Data(domain=domain,
            benchmark=Data(domain=domain, reward=Data(domain=domain,
                all=all_trials, test=all_trials.select_by_mask(np.array([False, False, True]))))))
        np.testing.assert_allclose(ds._get_behavior_sampling_domain(rec, "train").start, starts)
        ds.regime = "eval"
        selected = ds._get_behavior_sampling_domain(rec, "test")
        np.testing.assert_allclose(selected.start, starts[-1:])
        target = collate([ds.get_target(rec.slice(selected.start[0], selected.end[0]))])
        np.testing.assert_allclose(target["values"], [[1.]])
        np.testing.assert_allclose(target["ts"], [.45])

    def test_coverage_without_ibl_qc_retains_all_vb_neurons(self):
        # Use the real coverage method with an in-memory table; no model needed.
        table = SimpleNamespace(provenance={"dataset_id": "allen_visual_behavior"},
                                id_to_idx_map={"1/a": 0, "1/b": 1}, missing_policy="error")
        units = SimpleNamespace(id=np.array(["1/b", "1/a"]))
        ds = SimpleNamespace(split="train", recording_ids=["1"],
                             get_recording=lambda rid: SimpleNamespace(units=units))
        EmbTable.connect_datasets(table, ds)
        self.assertEqual(table.provenance["coverage"]["train"]["required_units"], 2)
        table.id_to_idx_map = {"1/a": 0}
        with self.assertRaisesRegex(ValueError, "missing 1"):
            EmbTable.connect_datasets(table, ds)
        table.provenance = {"dataset_id": "ibl_brain_wide_bench_2026"}
        with self.assertRaisesRegex(ValueError, "missing neural-QC"):
            EmbTable.connect_datasets(table, ds)
        units.qc_neural = np.array(["FAIL", "PASS"])
        EmbTable.connect_datasets(table, ds)
        self.assertEqual(table.provenance["coverage"]["train"]["required_units"], 1)

    def test_validation_gate_rejects_running_or_failed_extraction(self):
        with tempfile.TemporaryDirectory() as folder:
            status = Path(folder) / "status.json"
            for state in ("extraction_step_running", "failed", "waiting_for_training"):
                status.write_text(json.dumps({"state": state}))
                with self.assertRaisesRegex(RuntimeError, "not completed"):
                    require_completed_extraction(status)
            status.write_text(json.dumps({"state": "completed"}))
            require_completed_extraction(status)


if __name__ == "__main__":
    unittest.main()
