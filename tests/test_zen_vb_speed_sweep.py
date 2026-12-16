"""CPU coverage of reward-to-speed source matching and sequential CCF scheduling."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from scripts import run_zen_vb_speed_sweep as sweep
from scripts.run_zen_vb_running_speed import check_validation


class SpeedSweepTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.store = sweep.ArtifactStore(self.root / "store")
        self.coords = self.artifact("analyses", dict(operation="coordinates"))
        training = dict(run_id="encoder", completed_epochs=4, train_step=100)
        weights = self.root / "fixture.pt"
        weights.write_bytes(b"fixture")
        checkpoint = self.store.publish_checkpoint(weights, training)
        protocol = dict(name="zen_vbn_reward_change_aligned_pretest_v1", encoder_train_step=100)
        recipe = dict(checkpoint_id=checkpoint, sampling=dict(protocol=protocol))
        collection = self.artifact("collections", recipe)
        self.embedding = dict(kind="collection", dimension=256, dataset_id="allen_visual_behavior",
                              collection_id=collection, recipe=recipe, consumed_unit_means_sha256="fixture")
        self.plain = self.reward()
        self.paired = self.reward(ccf=True)

    def artifact(self, kind, recipe, **files):
        with self.store.build(kind, recipe) as (folder, artifact):
            if folder:
                for filename, data in files.items():
                    sweep.atomic_json(folder / filename, data)
        return artifact

    def reward(self, ccf=False, seed=42, digest="fixture"):
        embedding = dict(self.embedding, consumed_unit_means_sha256=digest)
        cfg = dict(task="reward", dataset=dict(task="reward", context_window=.8, reward_protocol="change_aligned"),
                   data_root="data", zen_reference_behavior=True, unit_encoder_train=dict(enable=False),
                   unit_encoder=dict(collection_id=embedding["collection_id"]), seed=seed)
        files = {"config.yaml": cfg, "embeddings.json": embedding}
        if ccf:
            files["ccf.json"] = cfg["ccf"] = dict(artifact_id=self.coords)
        recipe = dict(operation="zen_decoder_training", task="reward", embedding=embedding, seed=seed, ccf=ccf)
        return self.artifact("analyses", recipe, **files)

    def test_match_exact_checkpoint_and_pair(self):
        result = sweep.prepare(self.store, "joint", "encoder", 4, self.plain, self.paired)
        self.assertEqual((result["steps"], result["ccf_artifact"]), (100, self.coords))
        for run, epoch in (("different", 4), ("encoder", 5)):
            with self.assertRaisesRegex(ValueError, "Wrong encoder"):
                sweep.prepare(self.store, "joint", run, epoch, self.plain)
        for source in (self.paired, self.reward(seed=43)):
            with self.assertRaisesRegex(ValueError, "matching frozen"):
                sweep.prepare(self.store, "joint", "encoder", 4, source)
        with self.assertRaisesRegex(ValueError, "different embeddings"):
            sweep.prepare(self.store, "joint", "encoder", 4, self.plain, self.reward(ccf=True, digest="other"))

    def test_duplicate_checkpoint_rejected(self):
        args = SimpleNamespace(vb_run=None, vb=[], joint_run="encoder", joint=[["4", self.plain]] * 2)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            sweep.plan(self.store, args)

    def test_validation_gate_compares_consumed_embeddings(self):
        counts = dict(train=73, val=15, test=15)
        windows = dict(train=19974, val=4520, test=1596)
        embedding = dict(self.embedding, coverage={k: dict(missing_units=0) for k in counts})
        report = dict(status="passed", task="running_speed", dataset="vb", ccf=None, batch_size=128,
                      reward_protocol="change_aligned", context_window=.8, zen_reference_behavior=True,
                      split_counts=counts, num_workers=25, persistent_workers=True, embedding_source=embedding,
                      running_speed_audit={k: dict(recordings=n, windows=windows[k]) for k, n in counts.items()},
                      batches={k: dict(queries=50, samples=1) for k in counts})
        check_validation(report, embedding=embedding)
        with self.assertRaisesRegex(ValueError, "reward embedding"):
            check_validation(report, embedding=dict(embedding, consumed_unit_means_sha256="other"))

    def test_only_requested_pairs_and_preserve_finished_runs(self):
        plain = sweep.prepare(self.store, "joint", "encoder", 4, self.plain)
        paired = sweep.prepare(self.store, "joint", "encoder", 4, self.plain, self.paired)
        result = dict(run_id="speed", results=str(self.root / "selected"), selected_checkpoint="best",
                      selected_decoder_epoch=5, validation_r2=.5, test_r2=.45)
        with (patch.object(sweep, "verify_source"), patch.object(sweep, "run_speed", return_value=result) as fit,
              patch.object(sweep, "run_pair", side_effect=RuntimeError("failed CCF")) as pair):
            sweep.execute(self.root, self.store, [plain], "commit")
            pair.assert_not_called()
            self.assertEqual(fit.call_args.kwargs["embedding"], self.embedding)
            with self.assertRaisesRegex(RuntimeError, "failed CCF"):
                sweep.execute(self.root / "second", self.store, [paired], "commit")
            self.assertEqual(pair.call_args.kwargs, dict(expected_epoch=4, expected_analysis="selected"))
            self.assertEqual(pair.call_args.args[0].ccf_artifact, self.coords)
        state = json.loads((self.root / "second/queue-status.json").read_text())
        self.assertEqual((state["total"], state["state"], state["current"]), (2, "failed", "joint-e4-ccf"))
        self.assertEqual([x["test_r2"] for x in state["completed"]], [.45])


if __name__ == "__main__":
    # Also exercise the two shared launchers when run as a standalone CPU check.
    from test_zen_vb_running_speed import RunningSpeedTests
    from test_zen_vb_ccf_queue import CCFQueueTests, PaperCCFTests

    unittest.main(verbosity=2)
