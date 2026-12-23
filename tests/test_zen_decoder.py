"""Run on an authorized compute node; these tests import the numeric stack."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
import numpy as np
from omegaconf import OmegaConf
import torch
from torch_brain.batching import collate
from torch_brain.data import Data, Interval, IrregularTimeSeries

from src.artifacts.store import ArtifactStore
from src.decoding.protocol import split_manifest
from src.decoding.behavior_wrapper import ZenBehaviorDatasetWrapper
from src.datasets.ibl_benchmark import IBLBrainWideBench2026
from src.metrics.metrics import METRIC_DICT, LOSS_DICT
from src.models.decoders.patched_transformer_v2a import PatchedTransformerV2a
from src.models.unit_encoders.emb_table import EmbTable
from src.trainers.zeroshot_base import ZeroshotBehaviorTrainer
from src.trainers.nuclr_behavior import NuCLRBehaviorTrainer
from src.trainers.base import Trainer
from src.utils.stitcher import stitch


class ZenDecoderTests(unittest.TestCase):
    def test_best_checkpoint_can_defer_publication_without_losing_local_model(self):
        for publish in (None, True, False):
            with self.subTest(publish=publish), tempfile.TemporaryDirectory() as folder:
                ckpt = {} if publish is None else {"publish_best": publish}
                calls = []
                trainer = SimpleNamespace(rank=0, ckpt_dir=Path(folder), epoch=3, train_step=12,
                    cfg=OmegaConf.create({"ckpt": ckpt}), to_ckpt={},
                    logger=SimpleNamespace(run_id="test"),
                    _publish_retained_checkpoint=lambda *args, **kwargs: calls.append((args, kwargs)))
                with patch("src.trainers.base.save_ckpt", side_effect=lambda **kw: kw["filepath"]) as save:
                    Trainer._save_best_checkpoint(trainer)
                save.assert_called_once()
                self.assertEqual(trainer.best_ckpt_path, Path(folder) / "best.pt")
                self.assertEqual(len(calls), int(publish is not False))

    def test_evaluation_disables_ema_dropout(self):
        trainer = SimpleNamespace(
            cfg=OmegaConf.create({"model_ema": {"enable": True}}),
            unit_encoder=torch.nn.Identity(), decoder=torch.nn.Dropout(.5),
            ema_decoder=torch.nn.Dropout(.5))
        NuCLRBehaviorTrainer.set_model_mode(trainer, "eval")
        self.assertFalse(trainer.decoder.training)
        self.assertFalse(trainer.ema_decoder.training)
        first = trainer.ema_decoder(torch.ones(8))
        torch.testing.assert_close(first, trainer.ema_decoder(torch.ones(8)))

    def test_eval_only_uses_saved_epoch_without_training_or_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            calls = []
            trainer = SimpleNamespace(
                cfg=OmegaConf.create({"eval_only": True, "ckpt": {"load_from": "epoch_1.pt", "resume": True},
                                      "model_ema": {"enable": True}, "test": {"enable": True}}),
                epoch=1, result_dir=Path(folder), val_loader="val", test_loader="test",
                set_model_mode=lambda mode: calls.append(mode),
                inference_epoch=lambda loader, split: (.5, {split: .5}), push_logs=lambda: None,
                logger=SimpleNamespace(finish=lambda: None))
            result = ZeroshotBehaviorTrainer.train(trainer)
            self.assertEqual(result["epoch"], 1)
            self.assertEqual(calls, ["eval"])
            self.assertFalse(result["dropout_enabled"])
            self.assertTrue((Path(folder) / "evaluation.json").is_file())

    def test_release_reward_uses_causal_test_partition(self):
        ds = IBLBrainWideBench2026.__new__(IBLBrainWideBench2026)
        ds.schema, ds.regime, ds.task = "bwb_v0.1.0", "eval", "reward"
        ds.split_pretrain_across_trials = False
        ds.enable_behavior()
        self.assertFalse(ds.normalize_behavior)
        rec = Data(domain=Interval(0., 10.),
                   ts1_test_domain=Interval(6., 10.), ts2_test_domain=Interval(0., 4.),
                   task_aligned_intervals=Data(domain=Interval(0., 10.),
                       reward=Interval(start=np.array([1., 7.]), end=np.array([2., 8.]))))
        intervals = ds._get_behavior_sampling_domain(rec, "test")
        np.testing.assert_array_equal(intervals.start, [7.])
        # Decoder training continues to use the entire training recording.
        ds.regime = "pretrain"
        intervals = ds._get_behavior_sampling_domain(rec, "train")
        np.testing.assert_array_equal(intervals.start, [1., 7.])

    def test_release_normalizes_per_recording_with_reference_domains(self):
        # Wheel statistics come from movement windows only. The target session
        # has a validation window with a large value that must not affect them.
        def recording(rid, offset):
            domain = Interval(0., 8.)
            times = np.array([.1, .6, 1.5, 3.1, 7.1])
            movement = Interval(start=np.array([0., 3., 7.]), end=np.array([1., 4., 8.]))
            return Data(
                domain=domain, session=Data(id=rid),
                ts1_train_domain=Interval(0., 2.), ts1_test_domain=Interval(7., 8.),
                task_aligned_intervals=Data(domain=domain, movement_window=movement),
                wheel=IrregularTimeSeries(timestamps=times, domain=domain,
                                          wheel_speed=np.array([1., 3., 100., 40., 5.]) + offset),
                whisker=IrregularTimeSeries(timestamps=times, domain=domain,
                                            whisker_motion_energy=np.array([1., 2., 3., 4., 9.]) + offset),
                ts1_normalize=Data(whisker=Data(whisker_motion_energy=Data(mean=3. + offset, std=2.))),
                pretrain_normalize=Data(whisker=Data(whisker_motion_energy=Data(mean=5. + offset, std=4.))))

        recordings = {"a": recording("a", 0.), "b": recording("b", 12.)}
        for regime, split in [("eval", "test"), ("pretrain", "train"), ("pretrain", "val")]:
            for task in ("wheel_speed", "whisker"):
                with self.subTest(regime=regime, split=split, task=task):
                    ds = IBLBrainWideBench2026.__new__(IBLBrainWideBench2026)
                    ds.schema, ds.regime, ds.task = "bwb_v0.1.0", regime, task
                    ds.split_pretrain_across_trials = False
                    ds.split, ds._recording_ids = split, list(recordings)
                    ds.get_recording = recordings.__getitem__
                    ds.enable_behavior()
                    if task == "wheel_speed":
                        vals = [1., 3.] if regime == "eval" else [1., 3., 40., 5.]
                        expected = (5. - np.mean(vals)) / np.std(vals)
                    else:
                        expected = 3. if regime == "eval" else 1.
                    for rec in recordings.values():
                        y = collate([ds.get_target(rec.slice(7., 8.))])
                        torch.testing.assert_close(y["values"], torch.tensor([[expected]], dtype=torch.float32))

    def test_one_epoch_pilot_preserves_full_schedule_and_saves(self):
        with tempfile.TemporaryDirectory() as folder:
            calls = []
            trainer = SimpleNamespace(
                cfg=OmegaConf.create({"num_epochs": 30, "stop_after_epochs": 1,
                                      "val": {"first": False, "every_n_epochs": 1}}),
                epoch=0, rank=0, result_dir=Path(folder), _early_stopping_dict={},
                logger=SimpleNamespace(info=lambda x: None,
                    finish=lambda: calls.append("finish")),
                train_epoch=lambda: calls.append("train"),
                val_epoch=lambda: calls.append("eval"),
                _save_checkpoint=lambda: calls.append("checkpoint"),
                _save_last_checkpoint=lambda: calls.append("last"))
            ZeroshotBehaviorTrainer.train(trainer)
            self.assertEqual(calls, ["train", "eval", "checkpoint", "last", "finish"])
            self.assertEqual(trainer.cfg.num_epochs, 30)
            self.assertTrue((Path(folder) / "timing_epoch_001.json").is_file())

    def test_fully_rejected_batch_and_empty_neurons(self):
        self.assertIsNone(ZenBehaviorDatasetWrapper.collate_fn([None, None]))
        with tempfile.TemporaryDirectory() as folder:
            table = self.legacy_table(folder)
            self.assertIsNone(table.tokenize(SimpleNamespace(units=SimpleNamespace(id=np.array([])))))

    def legacy_table(self, folder, ids=("session/u1", "session/u2"), **kwargs):
        path = Path(folder) / "cache.pt"
        torch.save({"train_embs": torch.tensor([[1., 2.]]), "eval_embs": torch.tensor([[3., 4.]]),
                    "train_uids": [ids[0]], "eval_uids": [ids[1]]}, path)
        return EmbTable(embs_path=path, **kwargs)

    def test_exact_recording_and_subject_splits(self):
        manifest = split_manifest()
        self.assertEqual(manifest["recording_counts"], {"train": 288, "val": 40, "test": 29})
        self.assertEqual(manifest["subject_counts"], {"train": 94, "val": 12, "test": 13})

    def test_table_uses_ids_not_row_order_and_is_frozen(self):
        with tempfile.TemporaryDirectory() as folder:
            table = self.legacy_table(folder)
            data = SimpleNamespace(units=SimpleNamespace(id=np.array(["session/u2", "session/u1"])))
            indices = collate([table.tokenize(data)])["unit_idx"]
            torch.testing.assert_close(table(indices), torch.tensor([[3., 4.], [1., 2.]]))
            self.assertEqual(list(table.parameters()), [])
            self.assertFalse(table.embs.requires_grad)

    def test_missing_units_fail_unless_legacy_padding_explicit(self):
        data = SimpleNamespace(units=SimpleNamespace(id=np.array(["missing"])))
        with tempfile.TemporaryDirectory() as folder:
            table = self.legacy_table(folder)
            with self.assertRaisesRegex(ValueError, "Missing embeddings"):
                table.tokenize(data)
            table = self.legacy_table(folder, missing_policy="zero")
            indices = collate([table.tokenize(data)])["unit_idx"]
            torch.testing.assert_close(table(indices), torch.zeros(1, 2))

    def test_duplicate_neurons_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                self.legacy_table(folder, ids=("same", "same"))

    def test_ibl_cache_pads_missing_ids_and_nan_coordinates_even_for_unmatched_split(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cache.pt"
            meta = {"dataset": "IBLBrainWideBench2026", "domains": "train+val",
                    "window_length": 20., "step": 10.}
            torch.save({"train_embs": torch.tensor([[float("nan"), 2.]], dtype=torch.float64),
                        "eval_embs": torch.tensor([[3., 4.]], dtype=torch.float64),
                        "train_uids": ["a/u1"], "eval_uids": ["b/u1"], "meta": meta}, path)
            config_dir = Path(__file__).resolve().parents[1] / "configs"
            with initialize_config_dir(version_base="1.2", config_dir=str(config_dir)):
                cfg = compose(config_name="train_zen_ibl",
                              overrides=[f"unit_encoder.embs_path='{path.as_posix()}'"])
            table = instantiate(cfg.unit_encoder)
            self.assertFalse(table.embs.requires_grad)
            rec = SimpleNamespace(units=SimpleNamespace(id=np.array(["c/u1", "c/u2"]),
                                                        qc_neural=np.array(["PASS", "FAIL"])))
            ds = SimpleNamespace(split="test", recording_ids=["c"], get_recording=lambda rid: rec)
            table.connect_datasets(ds)
            self.assertEqual(table.provenance["coverage"]["test"]["missing_units"], 1)
            self.assertEqual(json.loads(json.dumps(table.provenance))["extraction_metadata"], meta)
            data = SimpleNamespace(units=SimpleNamespace(id=np.array(["b/u1", "c/u1", "a/u1"])))
            indices = collate([table.tokenize(data)])["unit_idx"]
            torch.testing.assert_close(table(indices), torch.tensor([[3., 4.], [0., 0.], [0., 2.]]))
            for dataset in ("ibl_brain_wide_bench_2026", "allen_visual_behavior"):
                with self.assertRaisesRegex(ValueError, "no QC-retained neurons matched"):
                    EmbTable(embs_path=path, missing_policy="zero", dataset_id=dataset).connect_datasets(ds)
            with self.assertRaisesRegex(ValueError, "Reference IBL"):
                EmbTable(embs_path=path, reference_ibl_cache=True, missing_policy="zero",
                         dataset_id="allen_visual_behavior")

    def test_collection_means_and_namespace(self):
        with tempfile.TemporaryDirectory() as folder:
            store = ArtifactStore(folder)
            with store.build("collections", {"test": "zen"}) as (stage, identifier):
                (stage / "index.json").write_text(json.dumps({"dimension": 2, "sessions": [{
                    "dataset_id": "ibl", "session_id": "session", "shard": "s0", "units": 2}]}))
                (stage / "s0").mkdir()
                (stage / "s0/units.json").write_text(json.dumps([
                    {"dataset_id": "ibl", "session_id": "session", "unit_id": uid}
                    for uid in ("u2", "u1")]))
                with h5py.File(stage / "s0/embeddings.h5", "w") as handle:
                    handle["unit_mean"] = [[3., 4.], [1., 2.]]
                    handle["observation_count"] = [2, 2]
                    # Deliberately no per-window payload: reading it is unnecessary.
            table = EmbTable(collection_id=identifier, artifact_root=folder, dataset_id="ibl")
            self.assertEqual(table.id_to_idx_map, {"session/u2": 0, "session/u1": 1})
            torch.testing.assert_close(table(torch.tensor([1, 0])), torch.tensor([[1., 2.], [3., 4.]]))
            (store.path("collections", identifier) / "s0/units.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "Corrupt collection metadata"):
                EmbTable(collection_id=identifier, artifact_root=folder, dataset_id="ibl")

    def test_decoder_segments_do_not_share_neural_activity(self):
        torch.manual_seed(7)
        decoder = PatchedTransformerV2a(
            ctx_duration=1., bin_size=.02, patch_size=.2,
            encoder=SimpleNamespace(emb_dim=4), dim_out=1, dim=16, num_heads=2,
            enc_layers=1, dec_layers=1, lin_dropout=0., rot_tmin=.02)
        decoder.eval()
        embeddings = torch.randn(3, 4)
        bins = torch.randint(0, 3, (3, 50), dtype=torch.int16)
        output = decoder(embeddings, bins, torch.tensor([2, 1]),
                         torch.tensor([.2, .6, .5]), torch.tensor([2, 1]))
        separate = torch.cat([
            decoder(embeddings[:2], bins[:2], torch.tensor([2]),
                    torch.tensor([.2, .6]), torch.tensor([2])),
            decoder(embeddings[2:], bins[2:], torch.tensor([1]),
                    torch.tensor([.5]), torch.tensor([1])),
        ])
        torch.testing.assert_close(output, separate, rtol=1e-4, atol=1e-5)
        for loss_fn in (LOSS_DICT["mse"], LOSS_DICT["bce"]):
            decoder.zero_grad()
            loss_fn(output, torch.ones_like(output)).backward(retain_graph=True)
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in decoder.parameters() if p.grad is not None))

    def test_reference_binning_and_complete_patches(self):
        decoder = PatchedTransformerV2a(
            ctx_duration=.8, bin_size=.02, patch_size=.2,
            encoder=SimpleNamespace(emb_dim=4), dim_out=1, dim=16, num_heads=2,
            enc_layers=1, dec_layers=1, lin_dropout=0., rot_tmin=.02)
        data = SimpleNamespace(units=SimpleNamespace(id=["u"]), spikes=SimpleNamespace(
            timestamps=np.array([0., .61, .69, .79, .8]), unit_index=np.zeros(5, dtype=int)))
        bins = collate([decoder.tokenize(data)])["bins"]
        self.assertEqual(bins.shape, (1, 40))
        self.assertEqual(int(bins.sum()), 4)
        self.assertEqual(int(bins[0, 34]), 1)
        self.assertEqual(int(bins[0, 39]), 1)
        prediction = decoder(torch.zeros(1, 4), bins, torch.tensor([1]),
                             torch.tensor([.4]), torch.tensor([1]))
        self.assertEqual(prediction.shape, (1, 1))
        self.assertTrue(torch.isfinite(prediction).all())
        with self.assertRaises(AssertionError):
            PatchedTransformerV2a(ctx_duration=.7, bin_size=.02, patch_size=.2,
                encoder=SimpleNamespace(emb_dim=4), dim_out=1, dim=16, num_heads=2,
                enc_layers=1, dec_layers=1, lin_dropout=0., rot_tmin=.02)

    def test_overlapping_predictions_are_averaged(self):
        times, values = stitch(torch.tensor([.5, .2, .5]), torch.tensor([[2.], [4.], [6.]]))
        torch.testing.assert_close(times, torch.tensor([.2, .5]))
        torch.testing.assert_close(values, torch.tensor([[4.], [4.]]))

    def test_best_checkpoint_is_selected_by_validation_only(self):
        with tempfile.TemporaryDirectory() as folder:
            trainer = SimpleNamespace(
                cfg=OmegaConf.create({"early_stopping": {"enable": True, "patience": 2, "min_epochs": None}}),
                _early_stopping_dict={"best_val_metric": float("-inf"), "best_epoch": -1},
                epoch=0, rank=0, result_dir=Path(folder),
                logger=SimpleNamespace(log_dict=lambda x: None), push_logs=lambda: None)
            saved = []
            trainer._save_best_checkpoint = lambda: saved.append(trainer.epoch)
            method = ZeroshotBehaviorTrainer.should_early_stop
            self.assertFalse(method(trainer, .4, .2))
            trainer.epoch = 1
            self.assertFalse(method(trainer, .3, .99))
            trainer.epoch = 2
            self.assertTrue(method(trainer, .2, 1.))
            self.assertEqual(saved, [0])
            self.assertEqual(trainer._early_stopping_dict["best_test_metric"], .2)

    def test_perfect_reward_predictions(self):
        pred = torch.tensor([[-2.], [-1.], [1.], [2.]])
        labels = torch.tensor([[0.], [0.], [1.], [1.]])
        for metric in ("binary_bacc", "binary_macro_aurpc", "auroc", "binary_macrof1"):
            self.assertAlmostEqual(METRIC_DICT[metric](pred, labels).item(), 1.)


if __name__ == "__main__":
    unittest.main()
