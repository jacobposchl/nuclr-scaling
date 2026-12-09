"""ZEN with additive anatomical features; the reference decoder stays intact."""

import math

import torch
from torch import nn

from .patched_transformer_v2a import PatchedTransformerV2a


class CCFSinusoidalEmbedding(nn.Module):
    """Fixed wavelengths in um, evaluated independently on AP, DV and ML.

    Feature order is axis, wavelength, then [sin, cos]. Missing coordinates are
    sanitized before sin/cos and masked afterwards, so NaNs never reach layers.
    """

    def __init__(self, wavelengths_um):
        super().__init__()
        wavelengths = torch.as_tensor(list(wavelengths_um), dtype=torch.float32)
        if (wavelengths.ndim != 1 or not len(wavelengths)
                or not torch.isfinite(wavelengths).all() or (wavelengths <= 0).any()
                or len(wavelengths.unique()) != len(wavelengths)):
            raise ValueError("CCF wavelengths must be distinct, finite, positive micrometers")
        self.register_buffer("wavelengths_um", wavelengths)
        self.dim = 6 * len(wavelengths)

    def forward(self, coordinates, valid):
        if coordinates.ndim != 2 or coordinates.shape[1] != 3 or valid.shape != coordinates.shape[:1]:
            raise ValueError("Expected CCF coordinates (neurons, 3) and validity (neurons,)")
        if valid.dtype != torch.bool:
            raise ValueError("CCF validity must be boolean")
        safe = torch.where(valid[:, None], coordinates.float(), 0.)
        if not torch.isfinite(safe).all():
            raise ValueError("A coordinate marked usable is nonfinite")
        phase = 2 * math.pi * safe[:, :, None] / self.wavelengths_um
        features = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)
        return torch.where(valid[:, None], features, 0.)


class AnatomicalReadin(nn.Module):
    def __init__(self, embedding_readin, embedding_dim, feature_dim, dim):
        super().__init__()
        self.embedding_readin = embedding_readin
        self.embedding_dim = embedding_dim
        self.ccf_projection = nn.Linear(feature_dim, dim, bias=False)
        self.unknown_location = nn.Parameter(torch.zeros(dim))

    def forward(self, inputs):
        embeddings = inputs[:, :self.embedding_dim]
        features = inputs[:, self.embedding_dim:-1]
        valid = inputs[:, -1:].bool()
        anatomy = self.ccf_projection(features)
        anatomy = torch.where(valid, anatomy, self.unknown_location.to(anatomy.dtype))
        return self.embedding_readin(embeddings) + anatomy


class PatchedTransformerCCF(PatchedTransformerV2a):
    """Add projected CCF sinusoids to each neuron's spike/NuCLR patch tokens.

    All temporal attention, binning and readout operations use the unchanged
    reference implementation. Initialize the reference model first so its
    parameters match the baseline for the same seed.
    """

    requires_ccf = True

    def __init__(self, ccf_wavelengths_um, **kwargs):
        super().__init__(**kwargs)
        self.ccf_embedding = CCFSinusoidalEmbedding(ccf_wavelengths_um)
        self.uemb_readin = AnatomicalReadin(
            self.uemb_readin, kwargs["encoder"].emb_dim, self.ccf_embedding.dim, self.dim)

    def forward(self, uembs, bins, unit_seqlen, query_ts, query_seqlen,
                ccf_apdvml_um, ccf_valid):
        if len(ccf_valid) != len(uembs):
            raise ValueError("CCF and NuCLR neuron counts differ")
        features = self.ccf_embedding(ccf_apdvml_um, ccf_valid)
        augmented = torch.cat((uembs, features, ccf_valid[:, None].to(features.dtype)), dim=1)
        return super().forward(augmented, bins, unit_seqlen, query_ts, query_seqlen)
