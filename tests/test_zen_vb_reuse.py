"""Synthetic, CPU-only checks for reuse of published VB reward scores."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch

from scripts.run_zen_vb_progress import DATASET, WINDOWS
from scripts.zen_vb_reuse import verify_existing_reward


class ReuseTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        splits = {s: [f"{s}{i}" for i in range(15)] for s in WINDOWS}
        ref = patch("scripts.zen_vb_reuse.recording_splits", return_value=(splits, {}))
        ref.start()
        self.addCleanup(ref.stop)
        self.entry = dict(checkpoint_id="weights", epoch=112, train_step=50176)
        sessions = [dict(session_id=rid, decoder_split=s, trial_metadata_sha256=rid,
                         first_test_start=120, last_embedding_end=100) for s, ids in splits.items() for rid in ids]
        proto = dict(name="zen_vbn_reward_change_aligned_pretest_v1", sessions=sessions,
                     checkpoint_id="weights", encoder_train_step=50176, reward_window=[0, .8],
                     guard_seconds=20, window_seconds=20, step_seconds=10)
        collection = dict(checkpoint_id="weights", sampling=dict(protocol=proto))
        self.source = dict(collection_id="collection", recipe=collection, dataset_id=DATASET, dimension=256,
                           consumed_unit_means_sha256="fingerprint", coverage={s: dict(missing_units=0) for s in splits})
        self.cfg = dict(task="reward", zen_reference_behavior=True, seed=42, batch_size=128,
                        num_workers=25, persistent_workers=True, num_epochs=30, precision="bf16",
                        unit_encoder_train=dict(enable=False), unit_encoder=dict(collection_id="collection"),
                        dataset=dict(reward_protocol="change_aligned", context_window=.8),
                        model_ema=dict(enable=True), early_stopping=dict(enable=True, patience=10))
        self.write("protocol.json", dict(task="reward", data_schema="allen_vb_change_aligned",
                   recording_ids=splits, split_files_sha256={}, context_window_seconds=.8,
                   recordings={s: {rid: dict(trial_metadata_sha256=rid) for rid in ids} for s, ids in splits.items()},
                   counts_before_context_and_inactive_unit_rejection={s: dict(windows=n) for s, n in WINDOWS.items()}))
        self.best = dict(best_epoch_1based=1, best_val_metric=.8, best_test_metric=.7)
        self.write("best.json", self.best)
        for epoch in range(1, 12):
            for split in ("val", "test"):
                score = .8 if split == "val" and epoch == 1 else .7
                self.write(f"{split}_epoch_{epoch:03d}.json", dict(epoch=epoch, split=split,
                           per_recording=dict(binary_bacc=dict.fromkeys(splits[split], score)),
                           means={f"{split}/avg_binary_bacc": score}))
        self.store = Mock()
        self.store.path.return_value = self.folder
        self.store.read.side_effect = [
            dict(recipe=dict(operation="zen_decoder_training", task="reward", embedding=self.source,
                             completed_epochs=11, files={}), files={}, parents=[dict(kind="collections", id="collection")]),
            dict(recipe=collection, parents=[dict(kind="checkpoints", id="weights")])]

    def write(self, name, value):
        (self.folder / name).write_text(json.dumps(value))

    def verify(self):
        self.write("config.yaml", self.cfg)
        self.write("embeddings.json", self.source)
        return verify_existing_reward(self.store, self.entry, "published")

    def test_verifies_both_artifacts(self):
        self.assertEqual(self.verify(), dict(analysis_id="published", collection_id="collection",
                         results=str(self.folder.resolve()), best=self.best, unit_means_sha256="fingerprint"))
        self.assertEqual(self.store.read.call_args_list, [call("analyses", "published", verify=True),
                                                         call("collections", "collection", verify=True)])

    def test_wrong_weight(self):
        self.entry["checkpoint_id"] = "different"
        with self.assertRaises(ValueError):
            self.verify()

    def test_anatomy(self):
        self.cfg["ccf"] = {"bands": 12}
        with self.assertRaises(ValueError):
            self.verify()

    def test_short_guard(self):
        self.source["recipe"]["sampling"]["protocol"]["sessions"][-1]["last_embedding_end"] += 1
        with self.assertRaises(ValueError):
            self.verify()

    def test_wrong_decoder_seed(self):
        self.cfg["seed"] = 43
        with self.assertRaises(ValueError):
            self.verify()

    def test_inconsistent_score(self):
        self.write("best.json", {**self.best, "best_test_metric": .9})
        with self.assertRaises(ValueError):
            self.verify()
