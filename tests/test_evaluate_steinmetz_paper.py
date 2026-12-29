"""Exercise the five-epoch probe driver without a GPU or research data."""

from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

import numpy as np

with (patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}) if sys.platform == "win32"
      else nullcontext()):
    from scripts import evaluate_steinmetz_paper as driver


class TestPaperDriver(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = Mock(root=self.root)
        self.store.checkpoint_path.side_effect = lambda cid: self.root / cid
        self.probes = ["train_p0", "cori_p0"]
        group = dict(dataset_id=driver.DATASET, sessions=["train_p0"])
        split = dict(manifest_sha256=driver.DATA_SHA, test_mice=["cori", "forssmann", "hench"],
                     partitions=dict(pretrain=[group], eval=[]))
        model = dict(dim=256, ctx_duration=20, bin_size=0.02, latent_step=1,
                     st_layers=4, t_layers=2, self_heads=4, dim_head=64)
        cfg = dict(seed=42, data_provenance=dict(split_manifest=split), model=model)
        ids = {str(e): f"c{e}" for e in driver.EPOCHS}
        self.summary = dict(state="complete", seed=42, epoch=424, target_epochs=424, target_steps=50000,
                            train_step=50032, steps_per_epoch=118, checkpoint_ids=ids, checkpoint_id="c424",
                            keep_epochs=driver.EPOCHS, split=split, run_id="6ryqx3eg")
        self.training = {}
        self.receipts = []
        for e in driver.EPOCHS:
            cid = ids[str(e)]
            self.training[cid] = dict(model="nuclr", run_id="6ryqx3eg", config=cfg,
                                      completed_epochs=e, train_step=118 * e)
            self.receipts.append(dict(collectionId=driver.CHECKPOINTS, versionId=cid,
                                      seed=42, epoch=e, step=118 * e))
        self.receipts.append(dict(collectionId=driver.EMBEDDINGS, versionId=driver.FINAL,
                                  seed=42, epoch=424, step=50032))
        self.store.read.side_effect = lambda kind, cid, verify: {"recipe": {"training": self.training[cid]}}
        self.baseline = self.root / "baseline"
        self.baseline.mkdir()
        self.pin_fixtures()

    def pin_fixtures(self):
        for filename, value, attr in (("summary.json", self.summary, "SUMMARY_SHA"),
                                      ("eden-artifacts.json", dict(outputs=self.receipts), "MANIFEST_SHA")):
            path = self.baseline / filename
            driver.write_json(path, value)
            self.enterContext(patch.object(driver, attr, driver.file_digest(path)))

    def test_reject_changed_baseline_and_wrong_epoch(self):
        def verify():
            return driver.checkpoints(self.store, self.baseline, self.probes, self.summary["split"]["test_mice"])

        with patch.dict(self.training["c170"], train_step=1), self.assertRaisesRegex(ValueError, "epoch 170"):
            verify()
        (self.baseline / "summary.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Wrong baseline"):
            verify()
        self.receipts.pop()
        self.pin_fixtures()
        with self.assertRaisesRegex(ValueError, "baseline receipts"):
            verify()

    def test_one_forward_pass_and_final_reuse(self):
        output = self.root / "results"
        output.mkdir()
        multi, probe = Mock(), Mock()
        multi.extract_many.side_effect = lambda config, **kwargs: [
            dict(epoch=i["epoch"], label=i["label"], collection_id=f"v{i['epoch']}")
            for i in config["checkpoints"]]

        def evaluate(datasets, folder):
            entries = [entry for entry, _ in datasets]
            self.assertEqual([e["epoch"] for e in entries], [85, 170, 254, 339, 424])
            self.assertEqual([e["target_id"] for e in entries], ["v85", "v170", "v254", "v339", driver.FINAL])
            (folder / "heads.npz").write_bytes(b"heads")
            (folder / "predictions.csv.gz").write_bytes(b"predictions")
            return dict(winning_epoch=170, scores={})

        probe.evaluate_epochs.side_effect = evaluate
        modules = {"src.artifacts.multi_extract": multi, "scripts.steinmetz_paper_probe": probe}
        counts = dict(probes=92, clusters=48661, windows=14871)
        units = {p: {"probe": p} for p in self.probes}
        argv = ["run", "--store", str(self.root), "--processed", str(self.root), "--baseline", str(self.baseline)]
        with (patch.dict(sys.modules, modules), patch.object(sys, "argv", argv),
              patch.dict(os.environ, EDEN_OUTPUT_DIR=str(output)),
              patch.object(driver, "ArtifactStore", return_value=self.store),
              patch.object(driver, "load_units", return_value=units),
              patch.object(driver, "verify_source", return_value=(units, {}, counts)),
              patch.object(driver, "verify_collection") as verified,
              patch.object(driver, "target_data", return_value=(np.zeros((2, 256), dtype=np.float32),))):
            driver.main()
        multi.extract_many.assert_called_once()
        config = multi.extract_many.call_args.args[0]
        self.assertEqual([i["epoch"] for i in config["checkpoints"]], [85, 170, 254, 339])
        self.assertEqual((config["output"], config["step_seconds"]), ("unit_mean", 20.0))
        self.assertEqual([c.args[1] for c in verified.call_args_list], [driver.FINAL, "v85", "v170", "v254", "v339"])
        probe.evaluate_epochs.assert_called_once()
        records = json.loads((output / "eden-artifacts.json").read_text())
        self.assertEqual(len(records["inputs"]), 7)
        self.assertIn(dict(collectionId=driver.EMBEDDINGS, versionId=driver.FINAL), records["inputs"])
        self.assertEqual(len(records["outputs"]), 7)
        self.assertEqual([r["epoch"] for r in records["outputs"] if r["kind"] == "embeddings"],
                         [85, 170, 254, 339])
        self.assertTrue(all((output / r["path"]).is_file() for r in records["outputs"]))
