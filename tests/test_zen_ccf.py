"""Bounded numerical CCF/decoder checks; run in an authorized compute step."""

from pathlib import Path
import json
import pickle
import tempfile
from types import SimpleNamespace
import unittest

from hydra import compose, initialize_config_dir
import h5py
import numpy as np
from omegaconf import OmegaConf
import torch
from torch_brain.batching import collate

from src.artifacts.ccf_coordinates import build_coordinates
from src.datasets.ccf_coordinates import ALLEN_FIELDS
from src.decoding.ccf import CCFDecoderTokenizer, connect_ccf, verify_ccf_baseline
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
            for dataset in ("ibl", "vb"):
                overrides = ["task=reward"]
                if dataset == "vb":
                    overrides.append("unit_encoder.collection_id=" + "b" * 64)
                base = compose(config_name=f"train_zen_{dataset}", overrides=overrides)
                ccf = compose(config_name=f"train_zen_{dataset}_ccf",
                              overrides=[*overrides, "ccf.artifact_id=" + "a" * 64])
                base, ccf = [OmegaConf.to_container(cfg, resolve=True) for cfg in (base, ccf)]
                verify_ccf_baseline(base, ccf)
                for key, value in (("seed", 43), ("batch_size", 64), ("zen_reference_behavior", False)):
                    if ccf.get(key) != value:
                        with self.assertRaisesRegex(ValueError, key):
                            verify_ccf_baseline(base, dict(ccf, **{key: value}))
                changed = dict(ccf, decoder=dict(ccf["decoder"], bin_size=.01))
                with self.assertRaisesRegex(ValueError, "reference decoder"):
                    verify_ccf_baseline(base, changed)

    def test_allen_coordinate_join_retains_missing_neurons_and_rejects_stale_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "vb").mkdir()
            with h5py.File(root / "vb/123.h5", "w") as handle:
                handle["units/id"] = [11, 22]
                for key, values in zip(ALLEN_FIELDS, [[6000, 0], [2000, 0], [8000, 0]]):
                    handle[f"units/{key}"] = values
            registry = root / "registry.json"
            registry.write_text(json.dumps({"schema_version": 1, "root": str(root),
                "datasets": {"allen_visual_behavior": {"directory": "vb"}}}))
            path = build_coordinates(registry, None, artifact_root=root / "artifacts")
            # The decoder's source row order deliberately differs from the artifact.
            units = SimpleNamespace(id=np.array(["123/22", "123/11"]), **{
                key: np.array(values) for key, values in
                zip(ALLEN_FIELDS, [[0, 6000], [0, 2000], [0, 8000]])})
            dataset = SimpleNamespace(recording_ids=["123"], split="train",
                                      get_recording=lambda rid: SimpleNamespace(units=units))
            cfg = SimpleNamespace(dataset_id="allen_visual_behavior", artifact_id=path.name,
                                  include_warnings=True)
            result = connect_ccf(self.decoder(True), [dataset], cfg, root / "artifacts")
            self.assertEqual(result["coverage"]["train"]["neurons"], 2)
            self.assertEqual(result["coverage"]["train"]["usable"], 1)
            np.testing.assert_array_equal(dataset.decoder_tokenizer.coordinates, [[0, 0, 0], [6000, 2000, 8000]])
            np.testing.assert_array_equal(dataset.decoder_tokenizer.valid, [False, True])
            units.anterior_posterior_ccf_coordinate[1] += 1
            with self.assertRaisesRegex(ValueError, "differs from current"):
                connect_ccf(self.decoder(True), [dataset], cfg, root / "artifacts")
            units.id[0] = "123/99"
            with self.assertRaisesRegex(KeyError, "Coordinate unit not found"):
                connect_ccf(self.decoder(True), [dataset], cfg, root / "artifacts")


if __name__ == "__main__":
    unittest.main()
