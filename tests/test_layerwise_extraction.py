import unittest

import torch

from scripts.extract_layerwise_embeddings import forward_layers
from src.models.unit_encoders.nuclr import NuCLR


class LayerwiseTests(unittest.TestCase):
    def test_forward_parity_and_independent_populations(self):
        torch.set_num_threads(1)
        for separated in (False, True):
            torch.manual_seed(17)
            model = NuCLR(ctx_duration=4., latent_step=1., bin_size=.25, dim=16,
                          self_heads=2, dim_head=8, lin_dropout=.3, t_layers=2,
                          st_layers=2, rate_separation=separated).eval()
            bins = torch.randint(0, 5, (10, 16), dtype=torch.int16)
            segments = torch.tensor([3, 2, 3, 2])
            with torch.inference_mode():
                layers = forward_layers(model, bins, segments)
                reference = model(bins, segments)
                if separated:
                    reference = reference[:, 1:]
                torch.testing.assert_close(layers['output'], reference, atol=0, rtol=0)
                self.assertEqual(list(layers), ['input_projection', 'temporal_1', 'temporal_2',
                    'spatiotemporal_1_spatial', 'spatiotemporal_1_temporal',
                    'spatiotemporal_2_spatial', 'spatiotemporal_2_temporal', 'output'])
                self.assertEqual(layers['output'].shape, (10, 15 if separated else 16))
                for start in (0, 5):
                    separate = forward_layers(model, bins[start:start+5], torch.tensor([3, 2]))
                    for name in layers:
                        torch.testing.assert_close(layers[name][start:start+5], separate[name], atol=2e-6, rtol=2e-6)
                if not separated:
                    torch.testing.assert_close(layers['output'], layers['spatiotemporal_2_temporal'], atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
