"""Saved-score comparisons must use validation selection and identical cohorts."""

import json
from pathlib import Path
import tempfile
import unittest

from omegaconf import OmegaConf

from src.decoding.vb_epoch_comparison import METRICS, SCIENCE_KEYS, load_comparison, summarize_reference_runs


class VBEpochComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.results = self.folder / "results"
        self.results.mkdir()
        self.config = {"runs": [], "baseline": dict(epoch=112, collection_id="collection", output=str(self.folder))}
        (self.folder / "exit_code").write_text("0\n")
        self.write(self.folder / "published_results.json", dict(path=str(self.results), run_id="test"))
        cfg = dict.fromkeys(SCIENCE_KEYS)
        cfg.update(seed=42, batch_size=128, micro_batch_size=64, num_epochs=30,
                   unit_encoder=dict(collection_id="collection"))
        OmegaConf.save(OmegaConf.create(cfg), self.results / "config.yaml")
        self.write(self.results / "protocol.json", {"recording_ids": {"val": ["a", "b"], "test": ["c", "d"]}})
        self.write(self.results / "embeddings.json", dict(collection_id="collection",
            coverage={"test": {"missing_units": 0}}, recipe={"sampling": {"protocol": {
                "checkpoint_id": "checkpoint", "encoder_train_step": 50176}}}))
        best = dict(best_epoch=0, best_epoch_1based=1)
        for split, ids in (("val", ("a", "b")), ("test", ("c", "d"))):
            for epoch in (1, 2):
                score = {"val": (.8, .7), "test": (.6, .9)}[split][epoch-1]
                means = {f"{split}/avg_{metric}": score for metric in METRICS}
                self.write(self.results / f"{split}_epoch_{epoch:03d}.json", dict(epoch=epoch,
                    split=split, means=means, per_recording={metric: dict.fromkeys(ids, score) for metric in METRICS}))
                if epoch == 1:
                    best.update(means)
        self.write(self.results / "best.json", best)

    def write(self, path, data):
        path.write_text(json.dumps(data))

    def test_selection_uses_validation_even_when_test_prefers_another_epoch(self):
        self.config["baseline"]["label"] = "Residual"
        runs, selected, curves, recordings, _ = load_comparison(self.config)
        self.assertEqual(runs[0]["label"], "Residual")
        self.assertTrue(all(row["label"] == "Residual" for row in selected + curves + recordings))
        self.assertEqual(runs[0]["selected_epoch"], 1)
        self.assertAlmostEqual(runs[0]["selected"]["test"]["means"]["test/avg_binary_bacc"], .6)
        self.assertEqual((len(selected), len(curves), len(recordings)), (8, 16, 16))

    def test_reference_direct_batch_and_all_runs_without_legacy_baseline(self):
        cfg = OmegaConf.load(self.results / "config.yaml")
        cfg.zen_reference_behavior, cfg.micro_batch_size = True, None
        OmegaConf.save(cfg, self.results / "config.yaml")
        self.config["runs"] = [self.config.pop("baseline")]
        runs, *_ = load_comparison(self.config)
        self.assertEqual(runs[0]["epoch"], 112)
        cfg.micro_batch_size = 64
        OmegaConf.save(cfg, self.results / "config.yaml")
        with self.assertRaisesRegex(ValueError, "protocol-matched accumulation"):
            load_comparison(self.config)

    def test_test_selected_checkpoint_is_rejected(self):
        path = self.results / "best.json"
        best = json.loads(path.read_text())
        best.update(best_epoch=1, best_epoch_1based=2)
        for split in ("val", "test"):
            best.update(json.loads((self.results / f"{split}_epoch_002.json").read_text())["means"])
        self.write(path, best)
        with self.assertRaisesRegex(ValueError, "maximum validation"):
            load_comparison(self.config)

    def test_inconsistent_recording_mean_is_rejected(self):
        path = self.results / "test_epoch_001.json"
        scores = json.loads(path.read_text())
        scores["means"]["test/avg_binary_bacc"] = .99
        self.write(path, scores)
        with self.assertRaisesRegex(ValueError, "Saved mean"):
            load_comparison(self.config)

    def test_missing_recording_is_rejected(self):
        path = self.results / "test_epoch_001.json"
        scores = json.loads(path.read_text())
        del scores["per_recording"]["binary_bacc"]["c"]
        self.write(path, scores)
        with self.assertRaisesRegex(ValueError, "cohorts differ"):
            load_comparison(self.config)

    def test_reference_summary_uses_matched_epochs_and_retains_validation_selection(self):
        runs = [dict(epoch=5, selected_epoch=2,
                     curves=dict(val=[.5, .87, .869, .868], test=[.5, .77, .85, .85])),
                dict(epoch=10, selected_epoch=4,
                     curves=dict(val=[.5, .86, .87, .88, .875], test=[.5, .81, .83, .84, .83]))]
        rows = summarize_reference_runs(runs, plateau_start=3)
        self.assertEqual([(r["common_start_epoch"], r["common_end_epoch"]) for r in rows], [(3, 4), (3, 4)])
        self.assertEqual(rows[0]["held_out_selected_pct"], 77.)
        self.assertEqual(rows[0]["held_out_common_mean_pct"], 85.)
        self.assertEqual(rows[0]["near_best_epoch_count"], 3)
        self.assertEqual(rows[0]["held_out_near_best_min_pct"], 77.)
        self.assertEqual(rows[0]["held_out_near_best_max_pct"], 85.)
        runs[0]["selected_epoch"] = 3
        with self.assertRaisesRegex(ValueError, "selected by validation"):
            summarize_reference_runs(runs, plateau_start=3)


if __name__ == "__main__":
    unittest.main()
