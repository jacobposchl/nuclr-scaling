import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import run_steinmetz_baseline as baseline


class TestSteinmetzBaseline(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name).resolve()
        self.manifest = self.out / "eden-artifacts.json"
        self.dataset = dict(collectionId="dataset", versionId="processed")
        self.final = dict(collectionId="nuclr-steinmetz-only-s42-50k-checkpoints", versionId="final")
        self.train = dict(inputs=[self.dataset], outputs=[self.final])
        self.manifest.write_text(json.dumps(self.train))

    def run_driver(self, state):
        (self.out / "summary.json").write_text(json.dumps(dict(state=state, checkpoint_id="final")))
        ref = self.out / "reference.csv.gz"
        ref.touch()
        command = ["driver", "--root", "processed", "--artifact-root", "store",
                   "--joint-predictions", str(ref), "--minutes", "120"]
        with patch.dict(os.environ, EDEN_OUTPUT_DIR=str(self.out), WANDB_MODE="online"), \
                patch.object(baseline.sys, "argv", command), \
                patch.object(baseline, "REFERENCE_SHA", baseline.hashlib.sha256(b"").hexdigest()), \
                patch.object(baseline.subprocess, "run") as launch:
            baseline.main()
        return launch.call_args_list

    def stage_evaluation(self, checkpoint):
        folder = self.out / "evaluation"
        folder.mkdir()
        records = []
        for name in ("metrics", "heads", "predictions", "embeddings"):
            (folder / name).touch()
            records.append(dict(path=name, versionId=name))
        payload = dict(inputs=[self.dataset, checkpoint], outputs=records)
        (folder / self.manifest.name).write_text(json.dumps(payload))

    def test_time_limit_preserves_training(self):
        calls = self.run_driver("time_limit")
        self.assertEqual(len(calls), 1)
        self.assertEqual(json.loads(self.manifest.read_text()), self.train)

    def test_unexpected_checkpoint_rejected(self):
        self.stage_evaluation({**self.final, "versionId": "intermediate"})
        with self.assertRaisesRegex(ValueError, "disagree"):
            self.run_driver("complete")
        self.assertEqual(json.loads(self.manifest.read_text()), self.train)

    def test_end_to_end_receipts_and_tracking(self):
        self.stage_evaluation(self.final)
        training, evaluation = self.run_driver("complete")
        self.assertIn("scripts.run_steinmetz_pretraining", training.args[0])
        self.assertIn("scripts.evaluate_steinmetz_only", evaluation.args[0])
        self.assertEqual(evaluation.kwargs["env"]["WANDB_MODE"], "disabled")
        receipt = json.loads(self.manifest.read_text())
        self.assertEqual(receipt["inputs"], [self.dataset])
        self.assertEqual(receipt["outputs"][0], self.final)
        self.assertEqual(len(receipt["outputs"]), 5)
        self.assertTrue(all(r["path"].startswith("evaluation/") for r in receipt["outputs"][1:]))
