"""Rate features must respect time boundaries, neuron identity and training splits."""

import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import h5py
import numpy as np
import torch

from src.artifacts.store import write_json
from src.artifacts.zen_rate_statistics import rate_statistics, fit_rate_transform, transform_rates, extract_session
from src.models.decoders.patched_transformer_ccf import PatchedTransformerCCF
from scripts.run_zen_vb_rate_ccf import verify_rate_ccf_baseline


class RateStatisticsTests(unittest.TestCase):
    def test_known_counts_and_no_artificial_window_pairs(self):
        # Alternating 0/2 spikes per second has mean 1, Fano 1 and correlation -1.
        timestamps = np.array([second + offset for second in range(1, 30, 2) for offset in (.2, .4)])
        actual = rate_statistics(timestamps, [[0, 20], [10, 30]])
        np.testing.assert_allclose(actual, [1, 0, 1, .5, -1], atol=1e-12)
        constant = rate_statistics(np.arange(20) + .2, [[0, 20]])
        np.testing.assert_allclose(constant[:4], [1, 0, 0, 0])
        self.assertTrue(np.isnan(constant[4]))
        # Cross-window pairing would create nonconstant pairs; within each window
        # one side is constant here, so the correlation remains undefined.
        isolated = np.r_[np.arange(20) + .2, np.arange(100, 120) + .2]
        self.assertTrue(np.isnan(rate_statistics(isolated, [[0, 20], [100, 120]])[4]))

    def test_overlap_weighting_and_exclusive_window_ends(self):
        timestamps = np.array([0., 5., 10., 19.999, 20., 29.999, 30., 100.])
        bounds = [[0, 20], [10, 30]]
        actual = rate_statistics(timestamps, bounds)
        means = [np.sum((timestamps >= a) & (timestamps < b)) / 20 for a, b in bounds]
        self.assertAlmostEqual(actual[0], np.mean(means))
        self.assertAlmostEqual(actual[1], np.std(means))
        with self.assertRaises(ValueError):
            rate_statistics(timestamps, [[0, 19]])

    def test_normalization_excludes_heldout_and_marks_undefined_features(self):
        raw = np.array([[0, 0, np.nan, 1, np.nan], [2, 1, 3, .2, .4], [4, 2, 1, .1, -.1], [1e5, 30, 10, .9, .7]])
        train = np.array([0, 1, 2])
        fitted = fit_rate_transform(raw, train)
        changed = raw.copy()
        changed[3] *= 1000
        self.assertEqual(fitted, fit_rate_transform(changed, train))
        values = transform_rates(raw, fitted)
        self.assertEqual(values.shape, (4, 7))
        self.assertTrue(np.isfinite(values).all())
        np.testing.assert_allclose(values[train, :5].mean(axis=0), 0, atol=1e-7)
        np.testing.assert_array_equal(values[:, 5:], [[1, 1], [0, 0], [0, 0], [0, 0]])

    def test_source_join_and_heldout_cutoff(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "session-0").mkdir()
            timestamps = np.r_[np.arange(30) + .2, [50., 51.]]
            with h5py.File(root / "123.h5", "w") as f:
                f["units/id"] = [11, 22]
                f["spikes/timestamps"] = timestamps
                f["spikes/unit_index"] = np.zeros(len(timestamps), dtype=int)
            rows = [dict(unit_id="22", firing_rate_hz=0.), dict(unit_id="11", firing_rate_hz=1.)]
            write_json(root / "session-0/units.json", rows)
            write_json(root / "session-0/windows.json", [dict(start=0., end=20.), dict(start=10., end=30.)])
            session = dict(shard="session-0", session_id="123")
            expected = dict(embedding_windows=2, last_embedding_end=30., decoder_split="test", first_test_start=50.)
            features, _ = extract_session((str(root), session, str(root), expected))
            np.testing.assert_array_equal(features[:, 0], [0, 1])
            self.assertTrue(np.isnan(features[0, 2]))
            expected["first_test_start"] = 49.9
            with self.assertRaisesRegex(ValueError, "held-out"):
                extract_session((str(root), session, str(root), expected))

    def test_rate_and_ccf_readins_both_receive_gradients(self):
        torch.manual_seed(42)
        decoder = PatchedTransformerCCF(ccf_wavelengths_um=[32000, 4000, 500],
            ctx_duration=.8, bin_size=.02, patch_size=.2, encoder=SimpleNamespace(emb_dim=7),
            dim_out=1, dim=16, num_heads=2, enc_layers=1, dec_layers=1, lin_dropout=0., rot_tmin=.02)
        output = decoder(uembs=torch.randn(3, 7), bins=torch.randint(0, 3, (3, 40)),
            unit_seqlen=torch.tensor([3]), query_ts=torch.tensor([.4]), query_seqlen=torch.tensor([1]),
            ccf_apdvml_um=torch.rand(3, 3) * 6000, ccf_valid=torch.ones(3, dtype=torch.bool))
        output.sum().backward()
        for parameter in [decoder.uemb_readin.embedding_readin[0].weight, decoder.uemb_readin.ccf_projection.weight]:
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0.)

    def test_science_settings_and_coordinates_must_match(self):
        baseline = dict(ccf=dict(artifact_id="coordinates"), seed=42, batch_size=128,
                        unit_encoder=dict(collection_id="nuclr", ctx_duration=20.))
        current = copy.deepcopy(baseline)
        current["unit_encoder"]["collection_id"] = "rates"
        verify_rate_ccf_baseline(baseline, current)
        current["ccf"]["artifact_id"] = "other"
        with self.assertRaisesRegex(ValueError, "ccf"):
            verify_rate_ccf_baseline(baseline, current)


if __name__ == "__main__":
    unittest.main()
