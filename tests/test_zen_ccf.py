"""Bounded numerical CCF/decoder checks; run in an authorized compute step."""

from pathlib import Path
import pickle
from types import SimpleNamespace
import unittest

from hydra import compose, initialize_config_dir
import numpy as np
import torch
from torch_brain.batching import collate

from src.decoding.ccf import CCFDecoderTokenizer
from src.models.decoders.patched_transformer_ccf import CCFSinusoidalEmbedding, PatchedTransformerCCF
from src.models.decoders.patched_transformer_v2a import PatchedTransformerV2a


class CCFDecoderTests(unittest.TestCase):
    def decoder(self, ccf):
        args = dict(ctx_duration=1., bin_size=.02, patch_size=.2, encoder=SimpleNamespace(emb_dim=4),
                    dim_out=1, dim=16, num_heads=2, enc_layers=1, dec_layers=1,
                    lin_dropout=0., rot_tmin=.02)
        torch.manual_seed(7)
        return (PatchedTransformerCCF(ccf_wavelengths_um=[32000, 4000, 500], **args)
                if ccf else PatchedTransformerV2a(**args))

    def inputs(self):
        return dict(uembs=torch.randn(3, 4), bins=torch.randint(0, 3, (3, 50)),
                    unit_seqlen=torch.tensor([2, 1]), query_ts=torch.tensor([.2, .6, .5]),
                    query_seqlen=torch.tensor([2, 1]))

    def test_fourier_physical_wavelengths_axes_and_missing(self):
        encoding = CCFSinusoidalEmbedding([1000])
        actual = encoding(torch.tensor([[250., 0., 0.], [1250., 0., 0.],
                                        [float("nan"), float("inf"), 1.]]), torch.tensor([True, True, False]))
        torch.testing.assert_close(actual[0], torch.tensor([1., 0., 0., 1., 0., 1.]), atol=1e-6, rtol=0)
        torch.testing.assert_close(actual[0], actual[1], atol=1e-6, rtol=0)
        torch.testing.assert_close(actual[2], torch.zeros(6))
        for wavelengths in ([], [0], [-1], [1, 1], [float("nan")]):
            with self.assertRaises(ValueError):
                CCFSinusoidalEmbedding(wavelengths)

    def test_disabled_anatomy_matches_reference_and_shared_initialization(self):
        baseline, decoder = self.decoder(False).eval(), self.decoder(True).eval()
        inputs = self.inputs()
        # Unknown location starts at zero, so all-missing anatomy matches reference.
        output = decoder(**inputs, ccf_apdvml_um=torch.full((3, 3), float("nan")),
                         ccf_valid=torch.zeros(3, dtype=torch.bool))
        torch.testing.assert_close(output, baseline(**inputs), atol=1e-6, rtol=1e-5)
        with torch.no_grad():
            decoder.uemb_readin.ccf_projection.weight.zero_()
        torch.testing.assert_close(decoder(**inputs, ccf_apdvml_um=torch.rand(3, 3) * 5000,
                                          ccf_valid=torch.ones(3, dtype=torch.bool)), baseline(**inputs))

    def test_anatomy_changes_predictions_gradients_and_missing_is_invariant(self):
        decoder = self.decoder(True).eval()
        inputs = self.inputs()
        ccf = torch.tensor([[6000., 1000., 7000.], [6500., 2000., 8000.], [float("nan")] * 3])
        valid = torch.tensor([True, True, False])
        output = decoder(**inputs, ccf_apdvml_um=ccf, ccf_valid=valid)
        changed = ccf.clone()
        changed[:2] += 133.
        changed_output = decoder(**inputs, ccf_apdvml_um=changed, ccf_valid=valid)
        self.assertGreater(float((output[:2] - changed_output[:2]).abs().max()), 1e-7)
        changed = ccf.clone()
        changed[2] = 99999
        torch.testing.assert_close(output, decoder(**inputs, ccf_apdvml_um=changed, ccf_valid=valid))
        torch.nn.functional.binary_cross_entropy_with_logits(output, torch.ones_like(output)).backward()
        for parameter in (decoder.uemb_readin.ccf_projection.weight, decoder.uemb_readin.unknown_location):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.abs().sum()), 0.)
        replica = self.decoder(True).eval()
        replica.load_state_dict(decoder.state_dict())
        torch.testing.assert_close(output, replica(**inputs, ccf_apdvml_um=ccf, ccf_valid=valid))

    def test_cpu_tokenizer_follows_dropped_reordered_neurons_and_collates(self):
        tokenizer = CCFDecoderTokenizer({"s/a": 0, "s/b": 1, "s/c": 2},
                                        np.array([[1, 2, 3], [4, 5, 6], [0, 0, 0]], np.float32),
                                        np.array([True, True, False]), 1., .02, 5, 10)
        tokenizer = pickle.loads(pickle.dumps(tokenizer))
        data = SimpleNamespace(units=SimpleNamespace(id=np.array(["s/c", "s/a"])),
                               spikes=SimpleNamespace(timestamps=np.array([.1, .2]), unit_index=np.array([0, 1])))
        batch = collate([tokenizer(data), tokenizer(data)])
        torch.testing.assert_close(batch["ccf_apdvml_um"], torch.tensor([[0, 0, 0], [1, 2, 3]] * 2, dtype=torch.float32))
        self.assertEqual(batch["ccf_valid"].tolist(), [False, True, False, True])
        self.assertEqual(batch["bins"].shape, (4, 50))
        data.units.id = np.array(["missing"])
        with self.assertRaisesRegex(ValueError, "missing neuron"):
            tokenizer(data)

    def test_ccf_config_changes_only_anatomy_and_run_label(self):
        with initialize_config_dir(version_base="1.2", config_dir=str(Path(__file__).resolve().parents[1] / "configs")):
            base = compose(config_name="train_zen_ibl", overrides=["task=reward"])
            ccf = compose(config_name="train_zen_ibl_ccf", overrides=["ccf.artifact_id=" + "a" * 64])
            for key in ("task", "dataset", "unit_encoder", "batch_size", "num_epochs", "seed", "lr",
                        "train_transform", "eval_transform", "early_stopping", "model_ema"):
                self.assertEqual(base[key], ccf[key], key)
            for key in base.decoder:
                if key != "_target_":
                    self.assertEqual(base.decoder[key], ccf.decoder[key], key)


if __name__ == "__main__":
    unittest.main()
