"""Effective decoder batches must preserve updates, clipping, EMA, and schedule."""

from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from omegaconf import OmegaConf
import torch

from src.trainers.gradient_accumulation import pretraining_batch_settings
from src.trainers.nuclr_behavior import NuCLRBehaviorTrainer
from src.utils.ema import get_model_copy, ema_update


class ToyDecoder(torch.nn.Linear):
    def forward(self, embeddings, **kwargs):
        return super().forward(embeddings)


class BatchList(list):
    sampler = SimpleNamespace(set_epoch=lambda epoch: None)


def make_batch(start, count):
    values = torch.arange(start * 3, (start + count) * 3, dtype=torch.float64).reshape(count, 3) / 10
    return {"encoder_input": {"input": values}, "decoder_input": {}}, {
        "values": (torch.arange(start, start + count) % 2).double()[:, None],
        "ts": torch.full((count,), .45), "seqlen": torch.ones(count, dtype=torch.long)}


def combine(batches):
    batches = [batch for batch in batches if batch is not None]
    if not batches:
        return None
    return {"encoder_input": {"input": torch.cat([b[0]["encoder_input"]["input"] for b in batches])},
            "decoder_input": {}}, {key: torch.cat([b[1][key] for b in batches]) for key in batches[0][1]}


def make_trainer(batches, directory, micro_batch_size=None):
    torch.manual_seed(42)
    trainer = NuCLRBehaviorTrainer.__new__(NuCLRBehaviorTrainer)
    trainer.cfg = OmegaConf.create({
        "batch_size": 4, "micro_batch_size": micro_batch_size, "num_epochs": 3,
        "lr": {"peak": .01, "rise": 1, "min_factor": .01}, "wd": .1,
        "unit_encoder_train": {"enable": False}, "model_ema": {"enable": True, "beta": .5, "elastic": False},
        "grad_clip": {"enable": True, "max_norm": .01}, "gradual_unfreeze": {"epoch": None},
        "ckpt": {"resume": True}, "finetune_rid": None, "progress_every_n_batches": 1,
        "dataset": {}, "unit_encoder": {}, "decoder": {}, "data_root": ".", "seed": 42})
    trainer.rank = trainer.epoch = trainer.train_step = 0
    trainer.world_size = 1
    trainer.device = torch.device("cpu")
    trainer.precision = SimpleNamespace(dtype=torch.bfloat16)
    trainer.result_dir = Path(directory)
    trainer.to_ckpt = {}
    trainer.logger = MagicMock()
    trainer.logger.get_pbar.side_effect = lambda loader, *args: loader
    trainer.log_lr = trainer.log_grad_stats = trainer.push_logs = lambda: None
    trainer.unit_encoder = torch.nn.Identity()
    trainer.decoder = ToyDecoder(3, 1).double()
    trainer.ema_decoder = get_model_copy(trainer.decoder)
    trainer.train_dataset = SimpleNamespace(loss_name="bce")
    trainer.train_loader = BatchList(batches)
    trainer.micro_batch_size, trainer.accumulation_steps = pretraining_batch_settings(trainer.cfg, 1)
    trainer.optimizer_steps_per_epoch = len(batches) // trainer.accumulation_steps
    trainer._setup_optimizer(None)
    return trainer


def run_epoch(trainer):
    with patch("src.trainers.nuclr_behavior.torch.autocast", side_effect=lambda **kwargs: nullcontext()):
        trainer.train_epoch()


class ZenAccumulationTests(unittest.TestCase):
    def assert_same_state(self, direct, accumulated):
        self.assertEqual(direct.train_step, accumulated.train_step)
        self.assertEqual(direct.lr_scheduler.state_dict(), accumulated.lr_scheduler.state_dict())
        for model in ("decoder", "ema_decoder"):
            for a, b in zip(getattr(direct, model).parameters(), getattr(accumulated, model).parameters()):
                torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
        for a, b in zip(direct.optimizer.state.values(), accumulated.optimizer.state.values()):
            for key in a:
                torch.testing.assert_close(a[key], b[key], rtol=1e-12, atol=1e-12)

    def test_unequal_micro_batches_match_combined_loss_clipping_ema_and_schedule(self):
        micro = [make_batch(0, 2), make_batch(2, 1), make_batch(3, 1), make_batch(4, 2)]
        with tempfile.TemporaryDirectory() as directory:
            direct = make_trainer([combine(micro[:2]), combine(micro[2:])], directory)
            accumulated = make_trainer(micro, directory, micro_batch_size=2)
            run_epoch(direct)
            with patch("src.trainers.nuclr_behavior.ema_update", wraps=ema_update) as ema, \
                 patch.object(accumulated, "grad_clip", wraps=accumulated.grad_clip) as clip:
                run_epoch(accumulated)
            self.assertEqual(ema.call_count, 2)
            self.assertEqual(clip.call_count, 2)
            self.assertEqual(accumulated.train_step, 2)
            self.assertEqual(accumulated.lr_scheduler.last_epoch, 2)
            self.assert_same_state(direct, accumulated)

    def test_incomplete_effective_batch_is_dropped_like_direct_training(self):
        micro = [make_batch(i, 2) for i in range(0, 10, 2)]
        with tempfile.TemporaryDirectory() as directory:
            direct = make_trainer([combine(micro[:2]), combine(micro[2:4])], directory)
            accumulated = make_trainer(micro, directory, micro_batch_size=2)
            run_epoch(direct)
            run_epoch(accumulated)
            self.assert_same_state(direct, accumulated)
            self.assertEqual(accumulated.optimizer_steps_per_epoch, 2)

    def test_rejected_samples_preserve_group_boundaries_and_actual_loss_weight(self):
        micro = [None, make_batch(0, 1), None, None, make_batch(1, 2), make_batch(3, 1)]
        with tempfile.TemporaryDirectory() as directory:
            direct = make_trainer([combine(micro[i:i + 2]) for i in range(0, 6, 2)], directory)
            accumulated = make_trainer(micro, directory, micro_batch_size=2)
            run_epoch(direct)
            run_epoch(accumulated)
            self.assert_same_state(direct, accumulated)
            self.assertEqual(accumulated.train_step, 2)

    def test_resume_rejects_changed_micro_batch_size(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = make_trainer([make_batch(0, 2)] * 2, directory, micro_batch_size=2)
            previous = deepcopy(trainer.cfg)
            previous.micro_batch_size = None
            with patch("src.trainers.zeroshot_base.decoder_protocol", return_value={}):
                with self.assertRaisesRegex(ValueError, "Cannot change micro_batch_size"):
                    trainer.setup({"cfg": previous, "decoder_protocol": {}})


if __name__ == "__main__":
    unittest.main()
