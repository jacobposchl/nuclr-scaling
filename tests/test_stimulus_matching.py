"""Stimulus eligibility and integration with both production timing streams."""

from collections import Counter
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import h5py
import numpy as np

from src.datasets.stimulus_pairs import (GAP, POST, VB, VC, StimulusDomain,
                                         annotations, stimulus_domains, timeline)


class DomainTests(unittest.TestCase):
    def test_preset_inherits_joint_recipe_and_repaired_registry(self):
        import json
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf

        root = Path(__file__).resolve().parents[1]
        with initialize_config_dir(config_dir=str(root / "configs"), version_base="1.2"):
            base = compose(config_name="train_nuclr_joint_inductive_probe_window_150k")
            cfg = compose(config_name="train_nuclr_joint_stimulus_150k")
        original, variant = (OmegaConf.to_container(c, resolve=False) for c in (base, cfg))
        self.assertEqual(variant.pop("triton_kernels"), "temporal")
        self.assertEqual(variant["views"].pop("same_stimulus_datasets"), [VB, VC])
        for key in ("name", "tags"):
            variant["wandb"].pop(key)
            original["wandb"].pop(key)
        self.assertEqual(variant, original)
        self.assertEqual(cfg.views.max_distance, 120.)
        registry = json.loads((root / cfg.dataset.registry).read_text())
        self.assertIn("816200189", registry["datasets"][VC]["session_paths"])

    def test_repeats_are_weighted_by_available_starts(self):
        d = StimulusDomain([(0., 30., "movie"), (40., 990., "shuffled"),
                            (1000., 1050., "movie")], 20.)
        rng = np.random.default_rng(42)
        draws = np.array([d.partner(5., 25., rng) for _ in range(4000)])
        self.assertTrue(((draws <= 10) | ((draws >= 1000) & (draws <= 1030))).all())
        self.assertAlmostEqual((draws >= 1000).mean(), .75, delta=.025)
        self.assertEqual(d.label(1030., 1050.), "movie")
        self.assertLess(d.partner(40., 60., rng), 990.)

    def test_missing_and_partial_labels_cannot_supply_pairs(self):
        with self.assertRaisesRegex(ValueError, "No complete"):
            StimulusDomain([(0., 2000., GAP), (2000., 2019., "brief")], 20.)
        d = StimulusDomain([(0., 30., "active"), (30., 50., "passive")], 20.)
        with self.assertRaisesRegex(ValueError, "full window"):
            d.partner(15., 35., np.random.default_rng(1))
        self.assertEqual(d.partner(30., 50., np.random.default_rng(1)), 30.)
        with self.assertRaises(ValueError):
            stimulus_domains(None, ["ibl_brain_wide_bench_2026"], 20.)

    def test_vb_blocks_and_verified_vc_reader(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "session.h5"
            with h5py.File(path, "w") as f:
                for name, start, end in [("spontaneous", 10., 1210.), ("gabor", 20., 920.),
                                         ("flash", 1210., 1510.), ("optotagging", 1600., 1700.)]:
                    g = f.create_group("intervals/blocks/" + name)
                    g["start"], g["end"] = [start], [end]
            registry = Mock()
            registry.path.return_value = path
            registry.stimulus_epochs.return_value = dict(
                start=np.array([20., 920., 1210.]), end=np.array([920., 1210., 1510.]),
                type=np.array([b"gabors", b"spontaneous", b"flashes"]))
            valid = [(0., 200.), (240., 1700.)]
            for source in [VB, VC]:
                raw = annotations(registry, source, "1")
                epochs = timeline(valid, raw)
                d = StimulusDomain(epochs, 20.)
                self.assertEqual(d.labels, ("gabors", "gabors", POST, "flashes"))
                with self.assertRaises(ValueError):
                    d.label(185., 205.)
            registry.stimulus_epochs.assert_called_once()
            registry.spec.assert_called_once_with(VC)
            records = {s + "/1": (s, "1", {"intervals": valid}) for s in (VB, VC, "ibl")}
            dataset = SimpleNamespace(registry=registry, _recordings=records,
                                      probe_sources={r + "/p": r for r in records})
            domains = stimulus_domains(dataset, [VB, VC], 20.)
            self.assertEqual(set(domains), {VB + "/1/p", VC + "/1/p"})
            registry.stimulus_epochs.side_effect = ValueError("stale sidecar")
            with self.assertRaisesRegex(ValueError, "stale sidecar"):
                stimulus_domains(dataset, [VB, VC], 20.)

    def test_timing_streams_and_ibl_are_preserved(self):
        from src.datasets.probe_balanced import ProbeContrastiveDatasetWrapper
        from src.samplers.probe_window import ProbeWindowSampler

        probes = [source + "/s/p" for source in [VB, VC, "ibl_brain_wide_bench_2026"]]
        intervals = {p: SimpleNamespace(start=np.array([0., 900.]), end=np.array([800., 1800.]))
                     for p in probes}
        base = SimpleNamespace(get_sampling_intervals=lambda: intervals)
        domain = StimulusDomain([(0., 500., "active"), (500., 800., GAP),
                                 (900., 1800., "passive")], 20.)
        matched = {p: domain for p in probes[:2]}

        def draw(domains):
            ds = ProbeContrastiveDatasetWrapper(base, None)
            ds.enable_two_views(120., 42, stimulus_domains=domains)
            sampler = ProbeWindowSampler(sampling_intervals=intervals, window_length=20.,
                                         batch_size=12, seed=42, stimulus_domains=domains)
            return [(x.recording_id, x.start, ds._get_second_view(x).start) for x in sampler]

        baseline, actual = draw(None), draw(matched)
        self.assertEqual(actual, draw(matched))
        self.assertEqual(Counter(p for p, _, _ in actual), dict.fromkeys(probes, 85))
        distant = set()
        for row, original in zip(actual, baseline, strict=True):
            p, a, b = row
            self.assertEqual(p, original[0])
            if p in matched:
                self.assertTrue((0 <= a <= 480 and 0 <= b <= 480) or
                                (900 <= a <= 1780 and 900 <= b <= 1780))
                if abs(a - b) > 120:
                    distant.add(p)
            else:
                self.assertEqual(row, original)
                self.assertLessEqual(abs(a - b), 120)
        self.assertEqual(distant, set(probes[:2]))
