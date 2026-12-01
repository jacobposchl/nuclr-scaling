"""Kernel-fusion checks. Execute only in an authorized compute allocation."""
import copy
import os
import unittest
from unittest.mock import patch

import torch

from src.models.unit_encoders.nuclr import NuCLR


def model():
    return NuCLR(ctx_duration=2., latent_step=1., bin_size=.25, dim=32,
                 self_heads=2, dim_head=32, lin_dropout=0., t_layers=1, st_layers=1)


class CompilationStructureTests(unittest.TestCase):
    def test_checkpoint_compatibility_and_idempotence(self):
        encoder = model()
        original = copy.deepcopy(encoder.state_dict())
        with patch('torch.compile', side_effect=lambda function, **kwargs: function) as compile:
            encoder.enable_compiled_kernels()
            calls = compile.call_count
            self.assertGreater(calls, 1)
            encoder.enable_compiled_kernels()
            self.assertEqual(compile.call_count, calls)
        self.assertEqual(set(encoder.state_dict()), set(original))
        for key, value in original.items():
            torch.testing.assert_close(value, encoder.state_dict()[key], rtol=0, atol=0)
        model().load_state_dict(encoder.state_dict(), strict=True)


@unittest.skipUnless(os.environ.get('NUCLR_TEST_COMPILE') == '1',
                     'Set NUCLR_TEST_COMPILE=1 in an existing GPU allocation')
class CompiledEncoderTests(unittest.TestCase):
    def test_dynamic_shapes_forward_and_gradients(self):
        self.assertTrue(torch.cuda.is_available())
        torch.manual_seed(42)
        eager = model().cuda().eval()
        fused = copy.deepcopy(eager)
        fused.enable_compiled_kernels()
        for lengths in ([3, 2], [4, 7, 2]):
            with self.subTest(lengths=lengths):
                eager.zero_grad(set_to_none=True)
                fused.zero_grad(set_to_none=True)
                bins = torch.randn(sum(lengths), 8, device='cuda', requires_grad=True)
                bins_fused = bins.detach().clone().requires_grad_()
                seqlen = torch.tensor(lengths, device='cuda')
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    a, b = eager(bins, seqlen), fused(bins_fused, seqlen)
                torch.testing.assert_close(a, b, rtol=.02, atol=.015)
                grad = torch.randn_like(a)
                a.backward(grad)
                b.backward(grad)
                pairs = [(bins.grad, bins_fused.grad)]
                pairs += [(p.grad, q.grad) for p, q in zip(eager.parameters(), fused.parameters())]
                for first, second in pairs:
                    self.assertTrue(torch.isfinite(second).all())
                    relative = (first-second).float().norm() / first.float().norm().clamp_min(1e-5)
                    self.assertLess(float(relative), .03)


if __name__ == '__main__':
    unittest.main()
