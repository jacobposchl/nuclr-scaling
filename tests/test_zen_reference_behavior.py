"""Protect intentional reference quirks and keep prior decoder settings isolated."""

from contextlib import nullcontext
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from omegaconf import OmegaConf
import torch

from src.trainers.nuclr_behavior import NuCLRBehaviorTrainer
from src.trainers.zeroshot_base import ZeroshotBehaviorTrainer
from src.decoding.protocol import IBL_TARGET
from src.utils.ema import get_model_copy
from tests.test_zen_accumulation import make_batch, make_trainer


class ZenReferenceBehaviorTests(unittest.TestCase):
    def test_ibl_reference_accepts_fixed_split_and_evaluates_ema_with_dropout(self):
        with tempfile.TemporaryDirectory() as folder:
            trainer = make_trainer([make_batch(0, 4)], folder)
            trainer.cfg.dataset = {"_target_": IBL_TARGET}
            trainer.cfg.zen_reference_behavior = True
            trainer.cfg.precision = "bf16"
            trainer.cfg.debug = None
            trainer.cfg.test = {"enable": True}
            trainer.cfg.ckpt.load_from = "epoch_1.pt"
            trainer.cfg.eval_only = True
            with (patch("src.trainers.zeroshot_base.decoder_protocol", return_value={}),
                  patch.object(trainer, "setup_train_loader"),
                  patch.object(trainer, "setup_val_loader"),
                  patch.object(trainer, "setup_test_loader")):
                ZeroshotBehaviorTrainer.setup(trainer, None)
            trainer.ema_decoder = torch.nn.Dropout(.5)
            trainer.val_loader, trainer.test_loader = "val", "test"
            visited = []

            def check_eval(loader, split):
                visited.append(split)
                self.assertFalse(trainer.decoder.training)
                self.assertTrue(trainer.ema_decoder.training)
                return .5, {split: .5}

            trainer.inference_epoch = check_eval
            trainer.should_early_stop = lambda *args: False
            trainer.ema_decoder.eval()
            trainer.val_epoch()
            trainer.epoch = 1
            trainer.ema_decoder.eval()
            self.assertTrue(trainer.train()["dropout_enabled"])
            self.assertEqual(visited, ["val", "test", "val", "test"])

    def test_reference_keeps_ema_dropout_active_but_other_runs_remain_deterministic(self):
        with tempfile.TemporaryDirectory() as folder:
            trainer = make_trainer([make_batch(0, 4)], folder)
            trainer.decoder = torch.nn.Sequential(torch.nn.Dropout(.5), torch.nn.Linear(3, 1))
            trainer.ema_decoder = get_model_copy(trainer.decoder)
            trainer.cfg.zen_reference_behavior = True
            trainer.set_model_mode("eval")
            self.assertFalse(trainer.decoder.training)
            self.assertTrue(trainer.ema_decoder.training)
            values = torch.ones(64, 3)
            first = trainer.ema_decoder(values)
            self.assertFalse(torch.equal(first, trainer.ema_decoder(values)))
            trainer.cfg.zen_reference_behavior = False
            trainer.set_model_mode("eval")
            self.assertFalse(trainer.ema_decoder.training)
            self.assertTrue(torch.equal(trainer.ema_decoder(values), trainer.ema_decoder(values)))

    def test_reference_metrics_preserve_bfloat16_sigmoid_threshold(self):
        with tempfile.TemporaryDirectory() as folder:
            trainer = make_trainer([make_batch(0, 4)], folder)
            trainer.cfg.plot_every = None
            trainer.barrier = lambda: None
            trainer.forward = lambda x, y: torch.tensor([[-.01], [.001], [.005], [.01]], dtype=torch.bfloat16)
            dataset = SimpleNamespace(recording_ids=["r"], metric_names=["binary_bacc"],
                                      get_sampling_intervals=lambda: {"r": [1]})
            batch = ({}, dict(values=torch.tensor([[0.], [1.], [1.], [1.]]),
                              session_id=["r"], seqlen=torch.tensor([4]),
                              ts=torch.arange(4).float(), absolute_time=torch.tensor([0.])))
            loader = SimpleNamespace(dataset=dataset)
            trainer.logger.get_pbar.side_effect = lambda *args: [batch]
            with patch("src.trainers.zeroshot_base.torch.autocast", side_effect=lambda **kwargs: nullcontext()):
                trainer.cfg.zen_reference_behavior = True
                reference, _ = trainer.inference_epoch(loader, "test")
                trainer.cfg.zen_reference_behavior = False
                corrected, _ = trainer.inference_epoch(loader, "test")
            self.assertAlmostEqual(reference, 2 / 3, places=6)
            self.assertEqual(corrected, 1.)

    def test_reference_rejects_accumulation_and_nonreference_windows(self):
        with tempfile.TemporaryDirectory() as folder:
            trainer = make_trainer([make_batch(0, 2), make_batch(2, 2)], folder, micro_batch_size=2)
            trainer.cfg.zen_reference_behavior = True
            with self.assertRaisesRegex(ValueError, "direct batches"):
                trainer.setup(None)
            trainer.cfg.micro_batch_size = None
            with self.assertRaisesRegex(ValueError, "0.8s change-aligned"):
                trainer.setup(None)

    def test_resume_rejects_changed_reference_behavior(self):
        with tempfile.TemporaryDirectory() as folder:
            trainer = make_trainer([make_batch(0, 4)], folder)
            trainer.cfg.dataset = dict(reward_protocol="change_aligned", context_window=.8)
            trainer.cfg.zen_reference_behavior = False
            previous = OmegaConf.to_container(trainer.cfg, resolve=True)
            trainer.cfg.zen_reference_behavior = True
            checkpoint = dict(cfg=previous, decoder_protocol={})
            with patch("src.trainers.zeroshot_base.decoder_protocol", return_value={}):
                with self.assertRaisesRegex(ValueError, "Cannot change zen_reference_behavior"):
                    trainer.setup(checkpoint)


if __name__ == "__main__":
    unittest.main()
