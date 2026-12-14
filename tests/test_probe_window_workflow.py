"""Check the joint preset and local extraction records without a GPU or W&B."""

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts import run_joint_probe_window_pipeline as pipeline
from src.artifacts.store import ArtifactStore


class ProbeWindowWorkflowTests(unittest.TestCase):
    def test_inductive_split_preserves_all_three_sources(self):
        root = Path(__file__).resolve().parents[1]
        split = json.loads((root / "configs/splits/allen_ibl_inductive_pretrain_probe_qc.json").read_text())
        expected = {"pretrain": [], "eval": []}
        for source, checksum in split["sources"].items():
            data = (root / source).read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(hashlib.sha256(data).hexdigest(), checksum)
            for name, rows in json.loads(data)["partitions"].items():
                expected[name].extend(rows)
        self.assertEqual(split["partitions"], expected)
        self.assertEqual([len(row["sessions"]) for row in expected["pretrain"]], [88, 42, 391])
        self.assertEqual([len(row["sessions"]) for row in expected["eval"]], [15, 16, 29])

    def test_extraction_records_local_products_without_wandb(self):
        with tempfile.TemporaryDirectory() as folder:
            bundle = Path(folder)
            store = ArtifactStore(bundle / "artifacts")
            work = bundle / "extraction"
            work.mkdir()
            plan = dict(output=folder, extraction_work=str(work), artifact_root=str(store.root),
                        job_id="42", epochs=1, batch_size=126, micro_batch_size=63,
                        steps_per_epoch=1, samples_per_epoch=12, total_steps=1,
                        sessions=["VB"], extraction_sessions=2, extraction_settings={},
                        extraction_cohort={"VB/pretrain": 1, "VB/eval": 1})
            status = dict(state="complete", job_id="42", target_epochs=1, completed_epochs=1,
                          batch_size=126, micro_batch_size=63, steps_per_epoch=1,
                          samples_per_epoch=12, run_id="training-id", checkpoint_dir=folder,
                          last_epoch={"train_step": 1})
            pipeline.write_json(bundle / "status.json", status)
            pipeline.write_json(bundle / "split_manifest.json", {
                "partitions": {key: [{"dataset_id": "VB", "session_id": key}]
                               for key in ("pretrain", "eval")}})
            checkpoint = bundle / "epoch_1.pt"
            checkpoint.write_bytes(b"fixture")
            cid = store.publish_checkpoint(checkpoint, {"completed_epochs": 1}, remove_source=True)
            pipeline.write_json(bundle / "checkpoint_artifacts.json", {"checkpoints": {
                "1": dict(role="epoch", epoch=1, path=str(store.checkpoint_path(cid)), artifact_id=cid)}})
            sdk = Mock()
            registry = Mock()
            registry.describe.side_effect = lambda dataset, session: {
                "intervals": [], "rows": [{"subject_uid": session}] * 2}

            def fake_worker(config):
                self.assertEqual(config["checkpoints"][0]["checkpoint_id"], cid)
                with store.build("collections", {"checkpoint_id": cid},
                                 parents=[{"kind": "checkpoints", "id": cid}]) as (stage, aid):
                    (stage / "index.json").write_text("{}")
                products = [dict(epoch=1, collection_id=aid, path=str(store.path("collections", aid)))]
                pipeline.write_json(work / "collections.json", products)
                pipeline.write_json(work / "completed.json", {"collections": products})
                pipeline.write_json(work / "status.json", dict(state="completed", collections=1, sessions=2))

            modules = {
                "wandb": sdk,
                "torch": SimpleNamespace(load=Mock(return_value=dict(run_id="training-id", epoch=0, train_step=1))),
                "src.artifacts.collections": SimpleNamespace(expand_selection=lambda registry, rows: rows),
                "src.artifacts.parallel_extract": SimpleNamespace(extract_many_parallel=fake_worker),
                "src.datasets.allen_sessions": SimpleNamespace(
                    AllenRegistry=Mock(return_value=registry), windows=lambda *args: [True]),
                "src.utils.run_resources": SimpleNamespace(check_free_storage=Mock(), require_idle_gpu=Mock()),
            }
            with patch.dict(sys.modules, modules), patch.dict(
                    os.environ, SLURM_JOB_ID="42", SLURM_STEP_ID="1", WANDB_MODE="online"):
                pipeline.extract(bundle, plan)

            receipt = json.loads((bundle / "extraction-receipt.json").read_text())
            self.assertEqual(receipt["tracking_status"], "disabled")
            self.assertEqual(receipt["run_id"], "training-id")
            self.assertEqual(receipt["products"], pipeline.collections_complete(plan))
            self.assertEqual(sdk.mock_calls, [])
            self.assertFalse((bundle / "extraction-wandb.json").exists())
            self.assertFalse((store.root / "catalog" / "wandb").exists())


if __name__ == "__main__":
    unittest.main()
