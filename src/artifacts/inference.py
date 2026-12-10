"""Shared extraction inference: fused CUDA kernels and bounded window batches."""

import numpy as np
import torch
from torch_brain.nn.position_embeddings import RotaryTimeEmbedding

from src.models.unit_encoders.nuclr import FFN
from src.nn.rotary_attention import RotarySelfAttention


# These are the installed Inductor option names (including 'divison').
COMPILE_OPTIONS = dict(emulate_precision_casts=True, emulate_divison_rounding=True)


def inference_policy(device, cpu_dtype='float32'):
    if cpu_dtype not in ('float32', 'bfloat16'):
        raise ValueError('CPU inference dtype must be float32 or bfloat16')
    return ({'name': 'full_fusion_preserved_v1', 'dynamic_population': True,
             'static_rotation_features': True, 'compile_options': dict(COMPILE_OPTIONS)}
            if device == 'cuda' else {'name': f'cpu_{cpu_dtype}_reference_v1'})


def fixed_feature_rotation(x, rotary_emb, unsqueeze_dim=2):
    # Heads, context length and feature width are fixed; population size varies.
    for dimension in range(1, x.ndim):
        torch._dynamo.mark_static(x, dimension)
    for dimension in range(1, rotary_emb.ndim):
        torch._dynamo.mark_static(rotary_emb, dimension)
    return RotaryTimeEmbedding.rotate(x, rotary_emb, unsqueeze_dim)


def prepare_inference(model, device, cpu_dtype='float32'):
    """Install the validated inference kernels without altering training defaults."""
    if model.training:
        raise ValueError('Extraction requires an eval-mode model')
    inference_policy(device, cpu_dtype)
    if device == 'cpu':
        model._extraction_cpu_dtype = cpu_dtype
    if device != 'cuda' or getattr(model, '_extraction_fused', False):
        return model
    if next(model.parameters()).device.type != 'cuda':
        raise ValueError('Move the extraction model to CUDA before compiling')
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
    torch._dynamo.config.suppress_errors = False
    rotation = torch.compile(fixed_feature_rotation, dynamic=True, options=COMPILE_OPTIONS)
    for module in model.modules():
        if isinstance(module, FFN):
            module.forward = torch.compile(module.forward, dynamic=True, options=COMPILE_OPTIONS)
        elif isinstance(module, RotarySelfAttention):
            module.rotate = rotation
    model._extraction_fused = True
    return model


def forward_windows(model, tokens, count, units, device):
    """Split only at window boundaries if a large population exceeds GPU memory."""
    try:
        with torch.inference_mode(), torch.autocast(
                device_type=device, dtype=torch.bfloat16, enabled=(device == 'cuda' or
                    getattr(model, '_extraction_cpu_dtype', 'float32') == 'bfloat16')):
            result = model(**tokens).float().cpu().numpy().reshape(count, units, model.emb_dim)
    except torch.cuda.OutOfMemoryError:
        if count == 1:
            raise
        torch.cuda.empty_cache()
        midpoint = count // 2
        segments = tokens['spax_seqlen'].numel() // count
        left = {'bins': tokens['bins'][:midpoint * units],
                'spax_seqlen': tokens['spax_seqlen'][:midpoint * segments]}
        right = {'bins': tokens['bins'][midpoint * units:],
                 'spax_seqlen': tokens['spax_seqlen'][midpoint * segments:]}
        result = np.concatenate((forward_windows(model, left, midpoint, units, device),
                                 forward_windows(model, right, count-midpoint, units, device)))
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite embeddings')
    return result
