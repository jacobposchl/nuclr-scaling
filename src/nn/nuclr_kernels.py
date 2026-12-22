"""Opt-in training kernels for the standard 10.5M NuCLR model."""

from types import MethodType


def install_kernels(model, mode, precision):
    """Preserve parameters, checkpoint keys, spatial attention and the original loss."""
    if mode not in ("temporal", "temporal_ffn"):
        raise ValueError(f"Unknown NuCLR Triton kernel mode: {mode}")
    temporal = [b[0] for b in model.t_blocks] + [b[2] for b in model.st_blocks]
    ffn = [b[1] for b in model.t_blocks] + [layer for b in model.st_blocks for layer in (b[1], b[3])]
    if (precision != "bf16" or model.ctx_duration != 20 or model.num_latents != 20
            or model.dim != 256 or model.rate_separation
            or (len(model.t_blocks), len(model.st_blocks)) != (2, 4)
            or any((layer.heads, layer.dim_head, layer.rotate_value) != (4, 64, True)
                   for layer in temporal)):
        raise ValueError("Expected the standard BF16 20-step NuCLR encoder")
    if not next(model.parameters()).is_cuda:
        raise ValueError("Triton training requires a CUDA model")
    from .nuclr_temporal import temporal_forward
    if mode == "temporal_ffn":
        from .nuclr_geglu import projected_forward
        for layer in ffn:
            layer.forward = MethodType(projected_forward, layer)
    for layer in temporal:
        layer.forward = MethodType(temporal_forward, layer)
