# Ported from the lab ZEN implementation; see docs/ZEN_DECODING.md.
# no layernorm on embs + normal MLP on embs

from torch_brain.batching import chain
from torch_brain.datasets import Dataset
from typing import Iterable

from einops import repeat, rearrange
from torch_brain.data import Data
import torch
from torch import nn, Tensor
import torch.nn.functional as F

from src.utils import is_divisible

from torch_brain.nn import RotaryTimeEmbedding
from src.nn.rotary_attention import RotaryCrossAttention, RotarySelfAttention


class PatchedTransformerV2a(nn.Module):
    def __init__(
        self,
        ctx_duration: float,
        bin_size: float,
        patch_size: float,
        encoder: nn.Module,
        dim_out: int,
        dim: int,
        num_heads: int,
        enc_layers: int,
        dec_layers: int,
        lin_dropout: float,
        rot_tmin: float,
        rot_ratio: float = 0.5,
        rotate_value: bool = True,
        attn_biases: bool = True,
    ):
        super().__init__()

        assert is_divisible(ctx_duration, patch_size)
        assert is_divisible(patch_size, bin_size)

        encoder_dim: int = encoder.emb_dim  # ty: ignore[invalid-assignment]

        self.dim = dim
        self.dim_out = dim_out
        self.dim_head = dim // num_heads
        self.ctx_duration = ctx_duration
        self.bin_size = bin_size
        self.patch_size = patch_size

        self.bins_per_patch = int(patch_size / bin_size)
        self.num_patches = int(ctx_duration / patch_size)

        self.uemb_readin = nn.Sequential(
            nn.Linear(encoder_dim, 4 * dim),
            nn.Dropout(lin_dropout),
            nn.GELU(),
            nn.Linear(4 * dim, dim),
            # nn.Dropout(lin_dropout),
            # nn.GELU(),
            # nn.Linear(dim, dim),
        )
        self.patch_readin = nn.Linear(self.bins_per_patch, dim)

        self.rotary_emb = RotaryTimeEmbedding(
            head_dim=self.dim_head,
            rotate_dim=int(self.dim_head * rot_ratio),
            t_min=rot_tmin,
            t_max=2 * ctx_duration,
        )

        self.self_attns: list[list[nn.Module]] = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        RotarySelfAttention(
                            dim=dim,
                            heads=num_heads,
                            dim_head=self.dim_head,
                            rotate_value=rotate_value,
                            to_qkv_bias=attn_biases,
                        ),
                        FFN(dim=dim, mult=4, dropout=lin_dropout, pre_norm=True),
                    ]
                )
                for _ in range(enc_layers)
            ]
        )  # ty:ignore[invalid-assignment]

        self.query_cattns: list[list[nn.Module]] = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        RotaryCrossAttention(
                            dim=dim,
                            heads=num_heads,
                            dim_head=self.dim_head,
                            rotate_value=rotate_value,
                            to_q_bias=attn_biases,
                            to_kv_bias=attn_biases,
                        ),
                        RotarySelfAttention(
                            dim=dim,
                            heads=num_heads,
                            dim_head=self.dim_head,
                            rotate_value=rotate_value,
                            to_qkv_bias=attn_biases,
                        ),
                        FFN(dim=dim, mult=4, dropout=lin_dropout, pre_norm=True),
                    ]
                )
                for _ in range(dec_layers)
            ]
        )  # ty:ignore[invalid-assignment]

        self.query = nn.Parameter(torch.randn(dim) * 0.02)

        self.dp = nn.Dropout(lin_dropout)
        self.readout = nn.Linear(dim, dim_out)

    def freeze_backbone(self, enable: bool):
        for n, p in self.named_parameters():
            if n.startswith("uemb_readin.") or n.startswith("readout."):
                continue

            p.requires_grad_(not enable)

    def forward(
        self,
        uembs,
        bins,
        unit_seqlen,
        query_ts,
        query_seqlen,
    ):
        dev = uembs.device
        n_total = bins.size(0)
        assert n_total == uembs.size(0)

        # patches: N*, P, B
        x_patches = bins.reshape(n_total, -1, self.bins_per_patch)
        x_patches = self.patch_readin(x_patches.float())
        x_uemb = self.uemb_readin(uembs)
        # x: N*, P, D
        x = x_uemb.unsqueeze(1) + x_patches
        x = x.view(n_total * self.num_patches, self.dim)

        t = torch.arange(self.num_patches, device=dev) * self.patch_size
        x_rot = self.rotary_emb(t)
        x_rot = repeat(x_rot, "T D -> (N T) D", N=n_total)

        x_seqlen = unit_seqlen * self.num_patches
        assert len(x_seqlen) == len(query_seqlen)

        for attn, ffn in self.self_attns:
            x = x + self.dp(attn(x, rotary=x_rot, seqlen=x_seqlen))
            x = x + self.dp(ffn(x))

        q = self.query.repeat(len(query_ts), 1)
        q_rot = self.rotary_emb(query_ts)
        q_seqlen = query_seqlen
        for cattn, sattn, ffn in self.query_cattns:
            q = q + self.dp(
                cattn(
                    x_q=q,
                    x_ctx=x,
                    rotary_q=q_rot,
                    rotary_ctx=x_rot,
                    seqlen_q=q_seqlen,
                    seqlen_ctx=x_seqlen,
                )
            )
            q = q + self.dp(sattn(q, q_rot, q_seqlen))
            q = q + self.dp(ffn(q))

        y = self.readout(q)
        return y

    def tokenize(self, data: Data):
        spike_times = torch.tensor(data.spikes.timestamps, dtype=torch.float32)
        spike_units = torch.tensor(data.spikes.unit_index, dtype=torch.long)
        num_units = len(data.units.id)

        # bin spikes
        num_bins = int(self.ctx_duration / self.bin_size)
        rate = 1 / self.bin_size
        bins = torch.zeros((num_units, num_bins + 1), dtype=torch.int16)
        bins.index_put_(
            indices=(spike_units, torch.floor(spike_times * rate).long()),
            values=torch.ones(len(spike_times), dtype=torch.int16),
            accumulate=True,
        )
        bins = bins[:, : self.num_patches * self.bins_per_patch]

        ans = {
            "bins": chain(bins),
            "unit_seqlen": num_units,
        }

        return ans


class FFN(nn.Module):
    def __init__(self, dim: int, mult: int, dropout: float, pre_norm: bool):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim) if pre_norm else nn.Identity(),
            nn.Linear(dim, dim * mult),
            nn.Dropout(dropout),
            nn.GELU(),
            nn.Linear(dim * mult, dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)
