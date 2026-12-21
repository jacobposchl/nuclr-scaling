"""Specialized VB 10M benchmark variants. Parameters and state keys are unchanged."""

from contextlib import contextmanager, ExitStack
from functools import partial
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from scripts.benchmark_vb_temporal import variant
from src.nn import rotary_attention


def group_indices(lengths, units, probes):
    """Group both views by (window pair, insertion), keeping pair reductions separate."""
    lengths = np.asarray(lengths).reshape(-1, 2).sum(1)
    if lengths.sum() != len(units) or len(units) != len(probes):
        raise ValueError("Invalid view lengths")
    pairs = np.repeat(np.arange(len(lengths)), lengths)
    _, uid = np.unique(units, return_inverse=True)
    _, pid = np.unique(probes, return_inverse=True)
    stride = int(pid.max()) + 1
    tags, group, counts = np.unique(pairs * stride + pid, return_inverse=True, return_counts=True)
    # A matched neuron must stay on the same insertion in both views.
    order = np.lexsort((uid, pairs))
    same = (np.diff(uid[order]) == 0) & (np.diff(pairs[order]) == 0)
    if np.any(same & (np.diff(pid[order]) != 0)):
        raise ValueError("Neuron appears on multiple probes in the same pair")
    indexes = np.argsort(group, kind="stable")
    columns = np.arange(len(uid)) - np.repeat(counts.cumsum() - counts, counts)
    shape = (len(counts), int((counts.max() + 15) // 16 * 16))
    gather = np.zeros(shape, dtype=np.int64)
    neuron = np.full(shape, -1, dtype=np.int32)
    gather[group[indexes], columns] = indexes
    neuron[group[indexes], columns] = uid[indexes]
    return (torch.from_numpy(gather), torch.from_numpy(neuron),
            torch.from_numpy(tags // stride), len(lengths))


def prepare(batch):
    if batch is None or isinstance(batch["probe_ids"], dict):
        return batch
    layout = group_indices(batch["unit_seqlen"].tolist(), batch["unit_ids"], batch["probe_ids"])
    return {**batch, "probe_ids": {"layout": layout}}


def prepare_update(pairs, *, original):
    return [prepare(b) for b in original(pairs)]


def grouped_loss(module, x, seqlen, unit_ids, probe_ids, prefix=""):
    """Batched within-probe DCL. All valid rows, including unmatched neurons, enter the mean."""
    if isinstance(probe_ids, dict):
        gather, uid, pair, n = probe_ids["layout"]
    else:
        # Also supports the repository's standalone full-retention stress test.
        indices = group_indices(seqlen.tolist(), unit_ids, probe_ids)
        gather, uid, pair = (v.to(x.device) for v in indices[:3])
        n = indices[3]
    z = F.normalize(module.projector(x), dim=-1)
    features = z.index_select(0, gather.flatten()).view(*gather.shape, z.size(-1))
    sim = torch.bmm(features, features.transpose(1, 2)) * module.tau_inv
    valid = uid >= 0
    equal = uid.unsqueeze(-1) == uid.unsqueeze(1)
    pos = equal & valid.unsqueeze(-1)
    pos.diagonal(dim1=-2, dim2=-1).fill_(False)
    neg = (~equal) & valid.unsqueeze(1) & valid.unsqueeze(-1)
    rows = neg.any(-1)

    def reduce(sums):
        return sums.new_zeros(n).index_add_(0, pair, sums)

    npos = reduce(pos.sum((1, 2)))
    nrows = reduce(rows.sum(1))
    numer = -reduce(sim.masked_fill(~pos, 0).sum((1, 2), dtype=torch.float32)) / npos.clamp_min(1)
    # Replace empty rows before evaluating logsumexp for finite gradients.
    logits = sim.masked_fill(~neg, -torch.inf).masked_fill(~rows.unsqueeze(-1), 0)
    lse = logits.logsumexp(-1).masked_fill(~rows, 0)
    denom = reduce(lse.sum(1, dtype=torch.float32)) / nrows.clamp_min(1)
    weights = npos * (nrows > 0)
    total = weights.sum()
    norm = weights / total.clamp_min(1)
    a = (numer.to(sim.dtype).to(z.dtype) * norm).sum()
    b = (denom.to(sim.dtype).to(z.dtype) * norm).sum()
    loss = a + b
    logs = torch.stack((total, a.detach(), b.detach(), loss.detach())).tolist()
    return loss, {prefix + key: val for key, val in zip(
        ("loss_weight", "loss_numer", "loss_denom", "loss"), logs)}


def native_norm(layer, x):
    # The CUDA native path requires affine tensors matching the activation.
    with torch.autocast(device_type="cuda", enabled=False):
        return F.layer_norm(x, layer.normalized_shape, layer.weight.to(x.dtype),
                            layer.bias.to(x.dtype), layer.eps)


def cached_segments():
    """All four spatial blocks see the same tensor within this forward pass."""
    previous = result = None
    original = rotary_attention._seqlen_to_cuseq

    def lengths(current):
        nonlocal previous, result
        if current is not previous:
            previous = current
            result = original(current)
        return result
    return lengths

@contextmanager
def optimized(t, name):
    """Install one measured path for a single-device training benchmark only."""
    gates = {"lean", "fast", "compiled_lean", "compiled_fast", "fused_bias", "fused_proj"}
    if name not in {"norm", "grouped", "both", "both_saved"} | gates:
        raise ValueError(name)
    loss = t.ssl_loss
    if t.world_size != 1 or not loss.dcl or loss.weighting != "positive_matches":
        raise ValueError("Only single-GPU positive-match VB DCL is supported")
    with ExitStack() as stack:
        stack.enter_context(variant(t.model, "save_p" if name == "both_saved" else "recompute"))
        if name != "grouped":
            for layer in t.model.modules():
                if isinstance(layer, rotary_attention.RotarySelfAttention):
                    stack.enter_context(patch.object(layer.norm, "forward", partial(native_norm, layer.norm)))
            stack.enter_context(patch.object(rotary_attention, "_seqlen_to_cuseq", cached_segments()))
        if name != "norm":
            stack.enter_context(patch.object(loss, "forward", partial(grouped_loss, loss)))
        if name in gates:
            from scripts.vb_geglu import feed_forward
            from src.models.unit_encoders.nuclr import FFN
            for layer in t.model.modules():
                if isinstance(layer, FFN):
                    if name == "fused_proj":
                        from scripts.vb_geglu_project import projected_forward
                        call = partial(projected_forward, layer)
                    elif name == "fused_bias":
                        from scripts.vb_geglu_reduce import reduced_forward
                        call = partial(reduced_forward, layer, "64_32_4")
                    else:
                        call = partial(feed_forward, layer, name.endswith("fast"), name.startswith("compiled"))
                    stack.enter_context(patch.object(layer, "forward", call))
        yield
