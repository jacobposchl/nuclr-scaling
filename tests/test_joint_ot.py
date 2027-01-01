"""CPU checks for the student update, independent of data files and teacher fitting."""

from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from omegaconf import OmegaConf
import torch
import torch.nn.functional as F

from src.datasets.allen_sessions import UnitTable
from src.datasets.stimulus_pairs import VB, VC
from src.losses.nuclr_probe_grouped import GroupedProbeLoss
from src.models.unit_encoders.nuclr import NuCLR
from src.trainers.joint_ot import OTCheckComplete, _tokenize_pair, symmetric_ot_loss
from src.trainers.nuclr_pretrainer import NuCLRPreTrainer
from src.trainers.probe_window_pretrainer import ProbeWindowPreTrainer


class Encoder(torch.nn.Linear):
    """Use NuCLR's real tokenizer and a tiny encoder to check the whole update."""
    ctx_duration, bin_size, num_latents, bins_per_latent = 20, 5, 4, 1
    tokenize = NuCLR.tokenize

    def forward(self, bins, spax_seqlen=None):
        return super().forward(bins.to(self.weight.dtype))


def window(dataset, bins):
    prefix = dataset + "/session/"
    units = UnitTable(np.array([prefix + str(i) for i in range(len(bins))]),
                      np.array([prefix + "probe"] * len(bins)))
    indices, times = np.nonzero(bins)
    spikes = SimpleNamespace(unit_index=indices, timestamps=times * 5. + .5)
    return SimpleNamespace(units=units, spikes=spikes)


class Pairs:
    blocks = ("gabors", "matched_spontaneous", "flashes")
    vb = [[1, 0, 1, 0], [0, 1, 0, 0]]
    vc = [[0, 0, 0, 1], [1, 1, 0, 0], [0, 0, 0, 0]]

    def __init__(self):
        self.visited = []
        self.mass = np.array([[.4, .1, .2], [.05, .25, 0]], dtype=np.float32)

    def sample(self, i):
        self.visited.append(i)
        return window(VB, self.vb), window(VC, self.vc), self.mass


class Batches(list):
    sampler = SimpleNamespace(set_epoch=lambda epoch: None)


def batch(n):
    return dict(model_inputs={"bins": torch.randn(4 * n, 4, generator=torch.Generator().manual_seed(n))},
                unit_seqlen=torch.tensor([2, 2] * n), unit_ids=np.array(["x", "y", "y", "x"] * n),
                probe_ids=np.array(["ibl/probe"] * (4 * n)))


def trainer(batches, *, start=0, limit=None, enabled=True, dtype=torch.float64):
    torch.manual_seed(3)
    t = ProbeWindowPreTrainer.__new__(ProbeWindowPreTrainer)
    t.cfg = OmegaConf.create(dict(ckpt=dict(resume=bool(start)), seed=42, micro_batch_size=2,
                                  data_provenance={}, ot_teacher="teacher.npz" if enabled else None,
                                  ot_sha256="digest", ot_check_steps=limit))
    t.model = Encoder(4, 8).to(dtype)
    t.ssl_loss = GroupedProbeLoss(8, .3, True, weighting="equal_probe").to(dtype)
    t.optimizer = torch.optim.SGD([*t.model.parameters(), *t.ssl_loss.parameters()], lr=.1)
    t.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(t.optimizer, lambda _: 1.)
    t.device = torch.device("cpu")
    t.precision = SimpleNamespace(dtype=torch.bfloat16)
    t.train_loader = Batches(batches)
    t.train_dataset = SimpleNamespace(dataset=object())
    t.doing_eval = t.is_distributed = False
    t.accumulation_steps, t.train_step, t.epoch = 2, start, 0
    t.logger = MagicMock()
    t.logger.get_pbar.side_effect = lambda batches, **kw: batches
    # Replace only the production data and setup, keeping the trainer loop,
    # grouped loss, optimizer callbacks, scheduler and gradient accumulator.
    source = SimpleNamespace(OTWindowPairs=MagicMock(return_value=Pairs()))
    with patch.object(NuCLRPreTrainer, "setup"), patch.dict("sys.modules", {"src.datasets.joint_ot_pairs": source}):
        t.setup({"cfg": t.cfg} if start else None)
    return t


class JointOTTests(unittest.TestCase):
    def test_rectangular_mass_matches_two_cross_entropies_and_gradients(self):
        projected = torch.randn(5, 7, dtype=torch.float64, requires_grad=True)
        mass = torch.tensor(Pairs().mass, dtype=torch.float64)
        vb, vc = F.normalize(projected, dim=-1).split([2, 3])
        logits = (vb @ vc.T) / .3
        expected = .5 * (F.cross_entropy(logits, mass, reduction="sum")
                         + F.cross_entropy(logits.T, mass.T, reduction="sum"))
        actual = symmetric_ot_loss(projected, mass, 1 / .3)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, projected), torch.autograd.grad(expected, projected))

    def test_full_update_matches_normalized_base_plus_one_weighted_ot_loss(self):
        a, b = batch(2), batch(1)
        t = trainer([a, b], start=3)
        pairs = t.ot.pairs
        base = 0.
        for count, data in ((2, a), (1, b)):
            features = t.model(**data["model_inputs"])
            loss, _ = t.ssl_loss(features, data["unit_seqlen"], data["unit_ids"], data["probe_ids"])
            base = base + count * loss / 3
        x = t.model(torch.tensor(pairs.vb + pairs.vc))
        vb, vc = F.normalize(t.ssl_loss.projector(x), dim=-1).split([2, 3])
        logits = vb @ vc.T / t.ssl_loss.tau
        mass = torch.tensor(pairs.mass, dtype=torch.float64)
        auxiliary = .5 * (F.cross_entropy(logits, mass, reduction="sum")
                          + F.cross_entropy(logits.T, mass.T, reduction="sum"))
        target = base + .1 * auxiliary
        parameters = [*t.model.parameters(), *t.ssl_loss.parameters()]
        expected = torch.autograd.grad(target, parameters)
        seen = []
        t.optimizer.register_step_pre_hook(lambda *_: seen.extend(p.grad.clone() for p in parameters))
        t.train_epoch()
        self.assertEqual(t.train_step, 4)
        self.assertEqual(t.lr_scheduler.last_epoch, 1)
        self.assertEqual(pairs.visited, [0])
        torch.testing.assert_close(seen, list(expected))
        self.assertAlmostEqual(t.ot.last["total_loss"], target.item())
        self.assertAlmostEqual(t.ot.last["ot_loss"], auxiliary.item())

    def test_before_first_ot_update_matches_disabled_path_exactly(self):
        batches = [batch(2), batch(1)] * 3
        baseline, enabled = trainer(batches, enabled=False), trainer(batches)
        self.assertFalse(hasattr(baseline, "ot"))
        baseline.train_epoch()
        enabled.train_epoch()
        for name in ("model", "ssl_loss"):
            torch.testing.assert_close(getattr(baseline, name).state_dict(), getattr(enabled, name).state_dict(),
                                       rtol=0., atol=0.)
        self.assertFalse(enabled.ot.pairs.visited)
        self.assertEqual(baseline.lr_scheduler.state_dict(), enabled.lr_scheduler.state_dict())

    def test_rotation_crosses_epoch_and_full_gradient_checks_end_after_one_cycle(self):
        t = trainer([batch(1)] * 15)
        ordinary = []
        t.ssl_loss.register_forward_hook(lambda *_: ordinary.append(t.train_step))
        for epoch in range(2):
            t.epoch = epoch
            t.train_epoch()
        self.assertEqual(len(ordinary), 30)
        self.assertEqual(t.train_step, 16)
        self.assertEqual(t.ot.pairs.visited, [0, 1, 2, 3])
        stats = t.ot.summary()["stats"]
        self.assertEqual(stats["grad_norm"]["count"], 12)
        self.assertEqual(stats["ot_grad_norm"]["count"], 4)
        self.assertEqual(stats["warm_step_seconds_with_ot"]["count"], 1)
        self.assertEqual(stats["warm_step_seconds_without_ot"]["count"], 3)

    def test_skips_partial_tail_rotation_resume_and_clean_stop(self):
        # Resume with one prior OT pair. Empty batches must not trigger pair 1.
        t = trainer([None, None] + [batch(2)] * 17, start=7, limit=9, dtype=torch.float32)
        captured = []
        t.optimizer.register_step_post_hook(lambda *_: captured.append(t.ot.last.copy()))
        with self.assertRaises(OTCheckComplete):
            t.train_epoch()
        self.assertEqual(t.train_step, 16)
        self.assertEqual(t.logger.push.call_count, 9)
        self.assertEqual(t.lr_scheduler.last_epoch, 9)
        self.assertEqual(t.ot.pairs.visited, [1, 2, 3])
        self.assertEqual([step["ot_pair_index"] for step in captured], [1, None, None, None, 2, None, None, None, 3])
        summary = t.ot.summary()
        self.assertEqual(summary["by_stimulus"], dict.fromkeys(Pairs.blocks, 1))
        self.assertEqual(summary["stats"]["step_seconds_without_ot"]["count"], 6)
        self.assertEqual(summary["stats"]["step_seconds_with_ot"]["count"], 3)
        for key, count in (("ot_loss", 3), ("ot_grad_norm", 3), ("grad_norm", 9)):
            self.assertEqual(summary["stats"][key]["count"], count)
            self.assertGreater(summary["stats"][key]["min"], 0.)

    def test_invalid_mass_and_zero_auxiliary_gradient_abort_before_optimizer(self):
        for bad_mass in (True, False):
            t = trainer([batch(1)], start=3)
            if bad_mass:
                t.ot.pairs.mass[0, 0] = np.nan
            else:
                with torch.no_grad():
                    t.ssl_loss.projector[-1].weight.zero_()
            with self.assertRaises(ValueError if bad_mass else FloatingPointError):
                t.train_epoch()
            self.assertEqual(t.train_step, 3)
            self.assertEqual(t.ot.summary()["updates"], 0)

    def test_resume_rejects_a_different_teacher(self):
        t = trainer([], start=3)
        with self.assertRaisesRegex(ValueError, "ot_sha256"):
            t.setup({"cfg": {**t.cfg, "ot_sha256": "different"}})

    def test_rejects_mismatched_probe_or_unit_ids_before_tokenization(self):
        vb, vc, mass = Pairs().sample(0)
        tokenizer = MagicMock()
        with self.assertRaisesRegex(ValueError, "single"):
            _tokenize_pair((vc, vb, mass.T), tokenizer)
        vb.units.id[0] = vb.units.id[1]
        with self.assertRaisesRegex(ValueError, "unique"):
            _tokenize_pair((vb, vc, mass), tokenizer)
        tokenizer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
