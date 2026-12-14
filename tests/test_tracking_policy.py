"""Local regression tests. No Penn resources, credentials or W&B connection."""

import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src.artifacts.store import ArtifactStore
from src.artifacts.tracking import tracked_execution
from src.training_tracking import scalar_metrics, start_training_run, training_mode


class TrackingPolicyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = {"wandb": {"job_type": "pretraining", "mode": "online",
                              "dir": str(self.root / "wandb"), "project": "pretraining"}}
        self.sdk = Mock()
        self.enterContext(patch.dict(sys.modules, {"wandb": self.sdk}))
        self.enterContext(patch.dict(os.environ, WANDB_MODE="online"))

    def test_only_training_can_initialize_tracking(self):
        for activity in ("analysis", "embedding_extraction", "validation", "benchmark", "unknown"):
            with self.subTest(activity=activity):
                self.cfg["wandb"].update(job_type=activity, mode="online")
                self.assertIsNone(start_training_run(self.cfg))
        self.cfg["wandb"]["job_type"] = "decoding"
        for overrides in ({"eval_only": True}, {"debug": "tokenizer"}, {"purpose": "validation_only"}):
            self.cfg["wandb"]["mode"] = "online"
            self.assertIsNone(start_training_run(dict(self.cfg, **overrides)))
        self.assertFalse((self.root / "wandb").exists())
        self.sdk.init.assert_not_called()

    def test_saved_config_cannot_enable_disabled_launch(self):
        with patch.dict(os.environ, WANDB_MODE="disabled"):
            self.assertIsNone(start_training_run(self.cfg))
        self.assertEqual(self.cfg["wandb"]["mode"], "disabled")
        self.cfg["wandb"]["mode"] = "online"
        with patch.dict(os.environ, WANDB_MODE="offline"):
            self.assertEqual(training_mode(self.cfg), "offline")
        self.cfg["wandb"]["mode"] = "disabled"
        self.assertIsNone(start_training_run(self.cfg))
        self.sdk.init.assert_not_called()

    def test_both_training_types_keep_charts_without_file_capture(self):
        for activity in ("decoding", "pretraining"):
            with self.subTest(activity=activity):
                self.sdk.reset_mock()
                self.cfg["wandb"].update(job_type=activity, save_code=True, settings={"console": "auto"})
                run = start_training_run(self.cfg)
                self.sdk.init.assert_called_once()
                self.assertFalse(self.sdk.init.call_args.kwargs["save_code"])
                self.sdk.Settings.assert_called_once_with(
                    disable_code=True, disable_git=True, disable_job_creation=True,
                    x_save_requirements=False, x_disable_meta=True, console="off")
                run.define_metric.assert_any_call("*", step_metric="train/step")
                run.log_code.assert_not_called()
                run.log_artifact.assert_not_called()

    def test_metrics_exclude_data_and_media(self):
        scalar = SimpleNamespace(ndim=0, item=lambda: 0.5)
        values = {"loss": scalar, "epoch": 3, "array": [1, 2], "image": object(),
                  "path": "weights.pt", "table": {"rows": []}}
        self.assertEqual(scalar_metrics(values), {"loss": 0.5, "epoch": 3})

    def test_local_lineage_cache_hits_and_execution_records(self):
        store = ArtifactStore(self.root / "artifacts")
        weights = self.root / "model.pt"
        weights.write_bytes(b"fixture")
        checkpoint = store.publish_checkpoint(weights, {"completed_epochs": 1})
        parent = {"kind": "checkpoints", "id": checkpoint}
        for kind, activity in (("collections", "embedding_extraction"), ("analyses", "analysis")):
            recipe = {"operation": activity, "source": parent["id"]}
            with tracked_execution(store, activity, recipe):
                with store.build(kind, recipe, parents=[parent]) as (stage, aid):
                    (stage / "result.json").write_text("{}")
                with store.build(kind, recipe, parents=[parent]) as (stage, cached):
                    self.assertIsNone(stage)
                    self.assertEqual(cached, aid)
                self.assertEqual(store.read(kind, aid, verify=True)["parents"], [parent])
            parent = {"kind": kind, "id": aid}
        with self.assertRaises(ValueError):
            with tracked_execution(store, "validation", {"api_key": "secret"}):
                raise ValueError("fixture")
        logs = [json.loads(p.read_text()) for p in
                (store.root / ".working" / "executions").glob("*/execution.json")]
        self.assertCountEqual([row["computation_status"] for row in logs], ["completed", "completed", "failed"])
        self.assertTrue(all(row["tracking_status"] == "disabled" for row in logs))
        self.assertNotIn("secret", json.dumps(logs))
        self.assertFalse((store.root / "catalog" / "wandb").exists())
        self.assertTrue((store.root / "catalog" / "checkpoints.json").is_file())
        from scripts.publish_artifact_catalog import rebuild_inventory, validate_catalog

        catalog = validate_catalog(store, rebuild_inventory(store).read_bytes(), expected_count=3)
        self.assertEqual(catalog["summary"]["by_receipt_status"], {"local_only": 3})
        self.assertEqual(self.sdk.mock_calls, [])


if __name__ == "__main__":
    unittest.main()
