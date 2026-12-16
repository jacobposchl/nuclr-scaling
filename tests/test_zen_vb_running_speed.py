"""CPU checks for the reference VB running-speed task."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from hydra import compose, initialize_config_dir

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.decoding import vb_protocol
from src.decoding.protocol import decoder_protocol


class RunningSpeedTests(unittest.TestCase):
    def config(self):
        with initialize_config_dir(version_base="1.2", config_dir=str(PROJECT / "configs")):
            return compose(config_name="train_zen_vb", overrides=[
                "task=running_speed", "unit_encoder=zen_vb_paper", "unit_encoder.embs_path=paper.pt",
                "wandb.tags=[zen,decoding,vb,running_speed]"])

    def test_speed_protocol_preserves_split_and_replaces_discrete_targets(self):
        cfg = self.config()
        self.assertEqual(cfg.dataset.task, "running_speed")
        self.assertEqual((cfg.seed, cfg.batch_size, cfg.dataset.context_window), (42, 128, .8))
        self.assertFalse(cfg.unit_encoder_train.enable)
        self.assertNotIn("ccf", cfg)
        record = dict(windows=4, rewarded=2)
        counts = dict(record, unrewarded=2)
        protocol = dict(reward_label="hit", query_offset_seconds=.4, task="reward",
                        recording_ids={"test": ["x"]}, recordings={"test": {"x": record}},
                        counts_before_context_and_inactive_unit_rejection={"test": counts})
        with patch.object(vb_protocol, "split_manifest", return_value=protocol), \
             patch.object(vb_protocol, "audit_paper_embedding_cache", return_value={"sha256": "abc"}) as audit:
            result = decoder_protocol(cfg)
        audit.assert_called_once_with("paper.pt", {"test": ["x"]}, cfg.artifact_root)
        self.assertEqual(result["task"], "running_speed")
        self.assertEqual(result["loss"], "mse")
        self.assertEqual(result["query_timestamps"], "behavior.running_speed.timestamps")
        self.assertEqual(result["recordings"]["test"]["x"], {"windows": 4})
        self.assertEqual(result["counts_before_context_and_inactive_unit_rejection"]["test"], {"windows": 4})
        self.assertNotIn("reward_label", result)
        self.assertNotIn("query_offset_seconds", result)

    def test_rejects_wrong_task_or_window(self):
        for key, value in (("task", "reward"), ("reward_protocol", "filtered_0.7s"),
                           ("context_window", .7), ("split_pretrain_across_trials", True)):
            cfg = self.config()
            cfg.dataset[key] = value
            with self.assertRaises(ValueError):
                decoder_protocol(cfg)

    def test_normalization_precedes_test_and_uses_native_timestamps(self):
        from src.datasets.allen_vb_benchmark.allen_vb_benchmark import AllenVisualBehaviorBenchmark, TASK_CFG
        from torch_brain.data import Data, Interval
        from src.decoding.behavior_wrapper import ZenBehaviorDatasetWrapper

        starts = np.arange(10., 110., 10.)
        record = Data(domain=Interval(0., 120.), behavior=Data(domain=Interval(0., 120.),
                      trials=Interval(start=starts - 1, end=starts + 1, change_time=starts,
                                      timekeys=["start", "end", "change_time"])),
                      intervals=Data(domain=Interval(0., 120.), blocks=Data(
                          domain=Interval(0., 120.), active=Interval(0., 120.))))

        def sample(start, end):
            speed = SimpleNamespace(speed=np.array([start, start + 1]), timestamps=np.array([.05, .7]))
            return SimpleNamespace(session=SimpleNamespace(id="x"), _absolute_start=start,
                                   behavior=SimpleNamespace(running_speed=speed),
                                   get_nested_attribute=lambda name: getattr(speed, name.split(".")[-1]))

        rec = SimpleNamespace(behavior=record.behavior, intervals=record.intervals, slice=sample)
        ds = AllenVisualBehaviorBenchmark.__new__(AllenVisualBehaviorBenchmark)
        ds.task, ds.task_cfg, ds.reward_protocol = "running_speed", TASK_CFG["running_speed"], "change_aligned"
        ds.regime, ds.split, ds.CONTEXT_WINDOW = "eval", "test", .8
        ds.split_pretrain_across_trials = False
        ds.get_recording = lambda rid: rec
        with patch.object(AllenVisualBehaviorBenchmark, "recording_ids", ["x"], create=True):
            wrapped = ZenBehaviorDatasetWrapper(ds)
            calibration = np.array([10., 11., 20., 21., 30., 31., 40., 41.])
            np.testing.assert_allclose(ds.normalization_coeffs["x"], [calibration.mean(), calibration.std()])
            np.testing.assert_allclose(wrapped.get_sampling_intervals()["x"].start, starts[-4:])
            with patch.object(vb_protocol, "reward_metadata", return_value={"starts": starts}):
                report = vb_protocol.audit_speed_targets(wrapped, ".", ".")
                self.assertEqual(report, dict(recordings=1, windows=4, target_checks=2))
                ds.normalization_coeffs["x"] = (calibration.mean(), 0.)
                with self.assertRaisesRegex(ValueError, "normalization"):
                    vb_protocol.audit_speed_targets(wrapped, ".", ".")

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux launcher uses fcntl")
    def test_validation_gate(self):
        from scripts.run_zen_vb_running_speed import check_validation
        counts = dict(train=73, val=15, test=15)
        windows = dict(train=19974, val=4520, test=1596)
        report = dict(status="passed", task="running_speed", dataset="vb", ccf=None,
                      zen_reference_behavior=True, context_window=.8, batch_size=128,
                      num_workers=25, persistent_workers=True, split_counts=counts,
                      embedding_source=dict(sha256="hash", dimension=256,
                                            coverage={k: dict(missing_units=0) for k in counts}),
                      running_speed_audit={k: dict(recordings=n, windows=windows[k]) for k, n in counts.items()},
                      batches={k: dict(queries=96, samples=2) for k in counts})
        check_validation(report, "hash")
        with self.assertRaises(ValueError):
            check_validation(report, "other")
        report["batches"]["test"]["queries"] = 2
        with self.assertRaisesRegex(ValueError, "targets"):
            check_validation(report, "hash")


if __name__ == "__main__":
    unittest.main()
