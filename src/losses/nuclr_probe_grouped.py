"""Batched single-GPU NuCLR objective for pairs drawn from one probe each."""

import numpy as np
import torch
import torch.nn.functional as F

from src.losses.nuclr_loss import N_VIEWS, NuCLRLoss
from src.utils.distributed import get_world_size


def _layout(seqlen, unit_ids, probe_ids, n, device):
    """Pack adjacent views together. Never merge pairs sharing a probe or unit ID."""
    lengths = seqlen.detach().cpu().numpy().reshape(-1, N_VIEWS).sum(1)
    if lengths.sum() != n or len(unit_ids) != n or len(probe_ids) != n:
        raise ValueError("View lengths, embeddings and IDs disagree")
    starts = lengths.cumsum() - lengths
    probes = np.asarray(probe_ids)
    changes = probes[1:] != probes[:-1]
    if np.any(lengths <= 0):
        raise ValueError("equal_probe requires exactly one probe insertion per view pair")
    changes[starts[1:] - 1] = False
    if changes.any():
        raise ValueError("equal_probe requires exactly one probe insertion per view pair")

    # Bound quadratic padding costs when a large insertion occurs in a batch
    # of small ones. The indices and labels for all buckets travel together.
    uid = np.unique(unit_ids, return_inverse=True)[1]
    groups, packed = [], []
    buckets = (lengths - 1) // 128
    order = np.argsort(buckets, kind="stable")
    for rows in np.split(order, np.flatnonzero(np.diff(buckets[order])) + 1):
        width = int((lengths[rows].max() + 7) // 8 * 8)
        col = np.arange(width)
        valid = col < lengths[rows, None]
        gather = np.where(valid, starts[rows, None] + col, 0)
        labels = np.where(valid, uid[gather], -1)
        packed.append(np.stack((gather.ravel(), labels.ravel())))
        groups.append((len(rows), width))
    layout = torch.from_numpy(np.concatenate(packed, axis=1)).to(device, non_blocking=True)
    restore = torch.from_numpy(np.argsort(order)).to(device, non_blocking=True)
    return groups, layout, restore


def _masked_mean(values, mask, dims):
    # Match mean's accumulation precision and its output dtype under autocast.
    dtype = torch.float32 if values.dtype in (torch.float16, torch.bfloat16) else values.dtype
    count = mask.sum(dims)
    total = values.masked_fill(~mask, 0).sum(dims, dtype=dtype)
    return (total / count.clamp_min(1)).to(values.dtype), count


class GroupedProbeLoss(NuCLRLoss):
    """Keep the stock projector and state dict. Only the pair reduction changes."""

    def _group(self, features, ids):
        sim = torch.bmm(features, features.transpose(1, 2)) * self.tau_inv
        present = ids >= 0
        eligible = present[:, :, None] & present[:, None, :]
        eligible.diagonal(dim1=1, dim2=2).fill_(False)
        positives = eligible & (ids[:, :, None] == ids[:, None, :])
        mean_pos, matches = _masked_mean(sim, positives, (1, 2))

        # Unmatched neurons also contribute denominator rows. Replace empty
        # rows before logsumexp to avoid undefined gradients for all -inf.
        if self.dcl:
            eligible = eligible & ~positives
        logits = sim.masked_fill(~eligible, -torch.inf)
        rows = torch.isfinite(logits).any(-1)
        lse = logits.masked_fill(~rows[:, :, None], 0).logsumexp(-1)
        denom, row_count = _masked_mean(lse, rows & torch.isfinite(lse), 1)
        valid = (matches > 0) & (row_count > 0) & torch.isfinite(mean_pos) & torch.isfinite(denom)
        return -mean_pos, denom, valid

    def forward(self, x, seqlen, unit_ids, probe_ids, prefix=""):
        if self.weighting != "equal_probe" or get_world_size() != 1:
            raise ValueError("GroupedProbeLoss requires equal_probe and one rank")
        if seqlen.numel() == 0:
            return super().forward(x, seqlen, unit_ids, probe_ids, prefix)

        z = F.normalize(self.projector(x), dim=-1)
        groups, (gather, labels), restore = _layout(seqlen, unit_ids, probe_ids, len(z), z.device)
        features = z.index_select(0, gather)
        parts = []
        start = 0
        for pairs, width in groups:
            end = start + pairs * width
            parts.append(self._group(features[start:end].view(pairs, width, -1),
                                     labels[start:end].view(pairs, width)))
            start = end

        # Match the reference's per-pair casts before applying normalized
        # equal weights, including its zero-gradient path for empty batches.
        numer, denom, valid = (torch.cat(cols).index_select(0, restore) for cols in zip(*parts))
        total = valid.sum()
        weights = valid.long() / total.clamp_min(1)
        a = (numer.to(z.dtype).masked_fill(~valid, 0) * weights).sum()
        b = (denom.to(z.dtype).masked_fill(~valid, 0) * weights).sum()
        loss = a + b + z.sum() * 0.0
        count, pos, neg, value = torch.stack((total, a.detach(), b.detach(), loss.detach())).tolist()
        return loss, {prefix + "loss_weight": int(count), prefix + "loss_numer": pos,
                      prefix + "loss_denom": neg, prefix + "loss": value}
