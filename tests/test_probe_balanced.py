"""Sampling, equal-probe gradients, dropout, and accumulation; compute-node only."""

from collections import Counter
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hydra import compose, initialize_config_dir
import numpy as np
import torch
from torch_brain.data import Interval
from torch_brain.datasets import DatasetIndex

from src.datasets.probe_balanced import (ProbeBalancedDataset, ProbeUnitDropout,
                                         ProbeContrastiveDatasetWrapper)
from src.datasets.allen_sessions import UnitTable, SpikeTable
from src.utils.data import apply_unit_mask_
from src.losses.nuclr_loss import NuCLRLoss
from src.models.unit_encoders.nuclr import NuCLR
from src.samplers.probe_balanced import ProbeBalancedWindowSampler
from src.trainers.probe_balanced_pretrainer import ProbeBalancedPreTrainer
from test_artifacts import fixture
from test_gradient_accumulation import example_pairs, combine, make_trainer, run_epoch
from test_nuclr import reference_loss


class ProbeSamplingTests(unittest.TestCase):
    def sampler(self, **overrides):
        intervals = {
            "a/probe": Interval(start=np.array([0., 100.]), end=np.array([30., 150.])),
            "b/probe": Interval(start=np.array([0.]), end=np.array([2000.])),
            "c/probe": Interval(start=np.array([7.]), end=np.array([27.])),
        }
        return ProbeBalancedWindowSampler(**(dict(sampling_intervals=intervals,
            window_length=20., samples_per_epoch=101, seed=42) | overrides))

    def test_quota_does_not_depend_on_duration_and_windows_respect_gaps(self):
        sampler = self.sampler()
        samples = list(sampler)
        self.assertEqual(len(samples), 101)
        self.assertEqual(sorted(Counter(s.recording_id for s in samples).values()), [33, 34, 34])
        for sample in samples:
            lower, upper = sampler.domains[sample.recording_id]
            self.assertTrue(np.any((sample.start >= lower) & (sample.start <= upper)))
            self.assertAlmostEqual(sample.end - sample.start, 20.)

    def test_epoch_resume_and_remainder_redraw(self):
        def keys(sampler):
            return [(s.recording_id, s.start, s.end) for s in sampler]
        sampler = self.sampler()
        first = keys(sampler)
        sampler.set_epoch(2)
        second = keys(sampler)
        restored = self.sampler()
        restored.set_epoch(2)
        self.assertNotEqual(first, second)
        self.assertEqual(second, keys(restored))
        extra = Counter()
        for epoch in range(20):
            sampler.set_epoch(epoch)
            extra.update(k for k, n in Counter(s.recording_id for s in sampler).items() if n == 34)
        self.assertEqual(set(extra), set(sampler.domains))

    def test_time_is_uniform_over_valid_starts(self):
        sampler = self.sampler(sampling_intervals={"p": Interval(start=np.array([0., 100.]),
                                                                  end=np.array([30., 150.]))},
                               samples_per_epoch=4000)
        later = sum(s.start >= 100 for s in sampler) / len(sampler)
        self.assertTrue(.72 < later < .78, later)  # Start widths are 10 and 30 seconds.

    def test_invalid_budget_or_domain_is_rejected(self):
        for value in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                self.sampler(samples_per_epoch=value)
        with self.assertRaisesRegex(ValueError, "no complete window"):
            self.sampler(window_length=21.)
        with self.assertRaises(ValueError):
            self.sampler(sampling_intervals={})


class EqualProbeLossTests(unittest.TestCase):
    def test_equal_probe_objective_and_gradients_with_unequal_neurons(self):
        generator = torch.Generator().manual_seed(8)
        lengths, ids, probes = [2, 2, 5, 5], [], []
        for probe, count in (("small", 2), ("large", 5)):
            ids.extend([f"{probe}/{i}" for i in range(count)] * 2)
            probes.extend([probe] * (2 * count))
        ids, probes = np.array(ids), np.array(probes)
        x = torch.randn(14, 8, generator=generator, dtype=torch.float64, requires_grad=True)
        reference = x.detach().clone().requires_grad_(True)
        objective = NuCLRLoss(8, .2, True, projector=False, weighting="equal_probe")
        actual, logs = objective(x, torch.tensor(lengths), ids, probes)
        expected = (reference_loss(reference[:4], [2, 2], ids[:4], probes[:4], .2, True)
                    + reference_loss(reference[4:], [5, 5], ids[4:], probes[4:], .2, True)) / 2
        self.assertEqual(logs["loss_weight"], 2)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        expected.backward()
        torch.testing.assert_close(x.grad, reference.grad)

    def test_multiple_probes_per_pair_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "exactly one probe"):
            NuCLRLoss(8, .2, True, weighting="equal_probe")(
                torch.randn(4, 8), torch.tensor([2, 2]),
                np.array(["a", "b", "a", "b"]), np.array(["p", "q", "p", "q"]))

    def test_unusable_pairs_have_zero_weight_and_finite_gradients(self):
        pairs = example_pairs()
        data = combine([pairs[0], pairs[1]])
        x = data["model_inputs"]["input"].clone().requires_grad_(True)
        objective = NuCLRLoss(5, .2, True, projector=False, weighting="equal_probe")
        actual, logs = objective(x, data["unit_seqlen"], data["unit_ids"], data["probe_ids"])
        self.assertEqual(logs["loss_weight"], 1)
        actual.backward()
        torch.testing.assert_close(x.grad[:4], torch.zeros_like(x.grad[:4]))
        self.assertTrue(torch.isfinite(x.grad).all())
        empty, logs = objective(x[:4], torch.tensor([2, 2]), data["unit_ids"][:4], data["probe_ids"][:4])
        self.assertEqual(empty.item(), 0.)
        self.assertEqual(logs["loss_weight"], 0)

    def test_accumulation_and_partial_updates_match_combined_batches(self):
        pairs = example_pairs()
        full = make_trainer([combine(pairs[:4]), combine(pairs[4:])])
        micro = make_trainer(pairs, micro_batch_size=1, batch_size=4)
        for trainer in (full, micro):
            trainer.ssl_loss.weighting = "equal_probe"
        run_epoch(full)
        run_epoch(micro)
        for first, second in zip(list(full.model.parameters()) + list(full.ssl_loss.parameters()),
                                 list(micro.model.parameters()) + list(micro.ssl_loss.parameters())):
            torch.testing.assert_close(first, second, rtol=1e-7, atol=1e-9)


class ProbeDatasetTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        _, self.registry = fixture(self.root)
        self.manifest = self.root / "split.json"
        self.manifest.write_text(json.dumps({"schema_version": 1, "partitions": {
            "pretrain": [{"dataset_id": "behavior", "sessions": ["1"]},
                         {"dataset_id": "coding", "sessions": ["3"]}], "eval": []}}))
        self.dataset = ProbeBalancedDataset(self.root, "pretrain", "train+val", self.registry,
                                            self.manifest, window_length=2., transform=ProbeUnitDropout())

    def test_probe_filtering_precedes_dropout_and_preserves_spike_remapping(self):
        self.assertEqual(len(self.dataset.recording_ids), 2)
        self.assertEqual(len(self.dataset.probe_sources), 4)
        self.assertEqual(len(self.dataset.get_unit_ids()), 8)
        for probe, rid in self.dataset.probe_sources.items():
            index = DatasetIndex(probe, 0., 2.)
            data = self.dataset[index]
            self.assertEqual(set(data.units.probe_id), {probe})
            self.assertEqual(len(data.units), 2)
            dataset, session, desc = self.dataset._recordings[rid]
            whole = self.dataset.registry.window(dataset, session, 0., 2., desc)
            for i, uid in enumerate(data.units.id):
                source_i = np.flatnonzero(whole.units.id == uid)[0]
                np.testing.assert_array_equal(data.spikes.timestamps[data.spikes.unit_index == i],
                    whole.spikes.timestamps[whole.spikes.unit_index == source_i])

    def test_small_probes_survive_dropout_and_have_one_loss_weight_each(self):
        model = NuCLR(ctx_duration=2., latent_step=1., bin_size=.25, dim=16,
                      self_heads=2, dim_head=8, lin_dropout=0., t_layers=1, st_layers=1)
        wrapper = ProbeContrastiveDatasetWrapper(self.dataset, model.tokenize)
        wrapper.enable_two_views(4., 42)
        samples = [wrapper[DatasetIndex(probe, 0., 2.)] for probe in self.dataset.probe_sources]
        batch = wrapper.collate(samples, two_view=True)
        objective = NuCLRLoss(16, .2, True, weighting="equal_probe")
        loss, logs = objective(model(**batch["model_inputs"]), batch["unit_seqlen"],
                              batch["unit_ids"], batch["probe_ids"])
        self.assertEqual(logs["loss_weight"], 4)
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_disjoint_dropout_is_retried_without_redrawing_times(self):
        raw = SimpleNamespace(units=UnitTable(np.array(["a", "b", "c", "d"]), np.array(["p"] * 4)),
                              spikes=SpikeTable(np.array([.1, .2, .3, .4]), np.arange(4)))
        masks = iter([[True, True, False, False], [False, False, True, True],
                      [True, True, False, False], [True, False, True, False]])
        dataset = SimpleNamespace(
            get_sampling_intervals=lambda: {"p": Interval(start=np.array([0.]), end=np.array([10.]))},
            get_raw_window=lambda index: raw,
            transform=lambda data: apply_unit_mask_(data, np.array(next(masks))),
        )
        wrapper = ProbeContrastiveDatasetWrapper(dataset, lambda data: {})
        wrapper.enable_two_views(4., 42)
        with patch.object(dataset, "get_raw_window", wraps=dataset.get_raw_window) as read:
            first, second = wrapper[DatasetIndex("p", 0., 2.)]
        self.assertEqual(read.call_count, 2)
        self.assertEqual(set(first["unit_ids"]) & set(second["unit_ids"]), {"a"})

    def test_loader_keeps_remainder_and_records_probe_provenance(self):
        with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base="1.2"):
            cfg = compose(config_name="train_nuclr_allen_ibl_parcc_probe_balanced_30epochs")
        self.assertEqual(cfg.model.dim, 256)
        self.assertFalse(cfg.model.get("rate_separation", False))
        self.assertEqual(cfg.num_epochs, 30)
        self.assertEqual(cfg.samples_per_epoch, 179306)
        self.assertFalse(cfg.ckpt.resume)
        cfg.samples_per_epoch, cfg.num_workers = 17, 0
        cfg.batch_size, cfg.micro_batch_size = 8, 4
        trainer = SimpleNamespace(cfg=cfg, world_size=1,
                                  model=SimpleNamespace(ctx_duration=2., tokenize=lambda d: {}),
                                  logger=SimpleNamespace(info=lambda s: None))
        with patch("src.trainers.probe_balanced_pretrainer.instantiate", side_effect=[None, self.dataset]):
            ProbeBalancedPreTrainer.setup_train_loader(trainer)
        batches = list(trainer.train_loader.batch_sampler)
        self.assertEqual([len(batch) for batch in batches], [4, 4, 4, 4, 1])
        self.assertEqual(cfg.data_provenance.eligible_probes, 4)
        self.assertEqual(cfg.data_provenance.samples_per_epoch, 17)
        self.assertEqual(trainer.accumulation_steps, 2)


if __name__ == "__main__":
    unittest.main()
