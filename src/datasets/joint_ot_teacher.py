"""Training-only Allen teacher tables and unbalanced cross-dataset coupling.

The frozen encoder is used only for generating pair weights. Pair sampling first
draws a probe pair from pair_mass, then conditions on those two probes using
the block cosines and log_scale. No class labels enter the matching.
"""
from collections import Counter
import math

import numpy as np
import torch

from src.datasets.stimulus_pairs import POST, VB, VC, timeline


BLOCKS = ("gabors", "matched_spontaneous", "flashes")
EPSILON, RHO = 0.02, 0.3
CHECKPOINT = "88e7a9c82a48fdb929016689fae233722e454a43c964e7d0ae683b017ee73625"
WEIGHTS_SHA = "e4c528a88a178d4bcc361c6e47e053d773cd0888cf888eca119d62207a36d9b7"


def training_sessions(manifest):
    """Do not open any recordings outside the fixed pretrain partition."""
    parts = manifest["partitions"]
    records = {}
    for role in ("pretrain", "eval"):
        keys = [(d["dataset_id"], str(s)) for d in parts[role] for s in d["sessions"]]
        if len(keys) != len(set(keys)):
            raise ValueError(f"Duplicate session in {role}")
        records[role] = set(keys)
    if records["pretrain"] & records["eval"]:
        raise ValueError("Overlapping training and evaluation sessions")
    training = records["pretrain"]
    selected = {d: sorted(s for dataset, s in training if dataset == d) for d in (VB, VC)}
    if [len(s) for s in selected.values()] != [88, 42] or "816200189" not in selected[VC]:
        raise ValueError("Expected the original 88 VB and 42 VC pretraining sessions")
    return selected


def shared_grid(valid, annotations, grid):
    """Subset the diagnostic's chronological 20 s grid (10 s stride).

    Label post-Gabor gray only, even though VB's spontaneous annotation may
    also span the entire Gabor presentation. Drop all boundary straddlers.
    """
    epoch_names = ("gabors", POST, "flashes")
    spans = [(a, b, epoch_names.index(k)) for a, b, k in timeline(valid, annotations)
             if k in epoch_names]
    bounds, labels = [], []
    for x, y in grid:
        matches = [i for a, b, i in spans if a <= x and y <= b]
        if not matches:
            continue
        if len(matches) != 1 or not math.isclose(y - x, 20., abs_tol=1e-9):
            raise ValueError("Expected one complete, unambiguous 20-second window")
        bounds.append((x, y))
        labels.append(matches[0])
    if set(labels) != {0, 1, 2}:
        raise ValueError("Session missing a complete window in one of the shared blocks")
    return bounds, np.asarray(labels, dtype=np.int64)


def session_rows(rows, bounds, labels, means):
    """Preserve order within probes, applying ProbeBalancedDataset eligibility."""
    if means.shape[:2] != (3, len(rows)) or not np.isfinite(means).all():
        raise ValueError("Invalid teacher means")
    counts = Counter(r["probe_uid"] for r in rows)
    ix = np.asarray([i for i, r in enumerate(rows) if counts[r["probe_uid"]] >= 2])
    if not len(ix):
        raise ValueError("No eligible probes")
    starts = np.asarray(bounds, dtype=np.float64)[:, 0]
    return dict(unit=np.asarray([rows[i]["unit_uid"] for i in ix]),
                probe=np.asarray([rows[i]["probe_uid"] for i in ix]),
                means=means[:, ix], starts=starts, labels=labels)


def assemble(sessions):
    """Build one side of the teacher bundle, with all eligible probes sorted."""
    names = np.concatenate([s["probe"] for s in sessions])
    order = np.argsort(names, kind="stable")
    units = np.concatenate([s["unit"] for s in sessions])[order]
    probes, counts = np.unique(names, return_counts=True)
    offsets = np.r_[0, counts.cumsum()].astype(np.int64)
    if len(set(units)) != len(units) or np.any(counts < 2):
        raise ValueError("Duplicate unit or ineligible probe")
    per_probe = {}
    for s in sessions:
        starts = [s["starts"][s["labels"] == block] for block in range(3)]
        if any(not len(v) or not np.isfinite(v).all() or np.any(np.diff(v) <= 0) for v in starts):
            raise ValueError("Invalid shared windows")
        for probe in np.unique(s["probe"]):
            if probe in per_probe:
                raise ValueError("Probe occurs in two sessions")
            per_probe[probe] = starts
    width = max(len(w) for group in per_probe.values() for w in group)
    windows = np.full((3, len(probes), width), np.nan, dtype=np.float64)
    for j, name in enumerate(probes):
        for block, w in enumerate(per_probe[name]):
            windows[block, j, :len(w)] = w
    means = np.concatenate([s["means"] for s in sessions], axis=1)[:, order].astype(np.float32)
    keep = np.any(means[0] != means[1], axis=-1) | np.any(means[0] != means[2], axis=-1)
    length = np.linalg.norm(means, axis=-1, keepdims=True)
    if not keep.any() or not (np.isfinite(length).all() and (length > 0).all()):
        raise ValueError("Empty cohort or invalid teacher vector")
    side = dict(units=units, probes=probes, offsets=offsets, windows=windows,
                z=np.ascontiguousarray(means / length))
    return side, keep


def _coupling(left, right, tile):
    """One dense float32 kernel, following 0af9512's stabilized solver.

    Left and right concatenate two independently unit-normalized block
    embeddings. The kernel uses a +0.5/epsilon offset, removed in both dual
    updates and plan evaluation. Tiling keeps CUDA BLAS indices below 2**31.
    """
    n, m = len(left), len(right)
    kernel = left.new_empty(n, m)
    for i in range(0, n, tile):
        part = kernel[i:i+tile]
        torch.mm(left[i:i+tile], right.T, out=part)
        part.mul_(.5).sub_(.5).div_(EPSILON).exp_()

    tau = RHO / (RHO + EPSILON)
    lu = left.new_zeros(n, dtype=torch.float64)
    lv = right.new_zeros(m, dtype=torch.float64)
    kv, ktu = left.new_empty(n), right.new_empty(m)
    for step in range(1, 501):
        v = (lv - lv.max()).exp().float()
        for i in range(0, n, tile):
            torch.mv(kernel[i:i+tile], v, out=kv[i:i+tile])
        next_u = tau * (math.log(m) + .5 / EPSILON - lv.max() - kv.double().log())
        u = (next_u - next_u.max()).exp().float()
        ktu.zero_()
        for i in range(0, n, tile):
            ktu.addmv_(kernel[i:i+tile].T, u[i:i+tile])
        next_v = tau * (math.log(n) + .5 / EPSILON - next_u.max() - ktu.double().log())
        change = torch.maximum((next_u - lu).abs().max(), (next_v - lv).abs().max()).item()
        if not math.isfinite(change):
            raise ValueError("Nonfinite Sinkhorn update")
        lu, lv = next_u, next_v
        if change < 2e-6:
            break
    else:
        raise RuntimeError("Unbalanced Sinkhorn did not converge")

    u = (lu - math.log(n) - .25 / EPSILON).exp().float()
    v = (lv - math.log(m) - .25 / EPSILON).exp().float()
    rows, cols = lu.new_empty(n), lv.new_zeros(m)
    for i in range(0, n, tile):
        sl = slice(i, i+tile)
        block = kernel[sl].mul_(u[sl, None]).mul_(v)
        rows[sl] = block.sum(1, dtype=torch.float64)
        cols.add_(block.sum(0, dtype=torch.float64))
    error = torch.maximum(((n * rows).log() + lu * EPSILON / RHO).abs().max(),
                          ((m * cols).log() + lv * EPSILON / RHO).abs().max()).item()
    mass = rows.sum().item()
    if not math.isfinite(mass) or mass <= 0 or not math.isfinite(error) or error > 2e-5:
        raise ValueError(f"Invalid coupling, mass {mass}, log marginal error {error}")
    diag = dict(iterations=step, max_log_change=change, marginal_log_error=error, raw_mass=mass)
    return kernel, lu.cpu().numpy(), lv.cpu().numpy(), diag


@torch.no_grad()
def plans(vb, vc, vb_keep, vc_keep, device, tile=4096):
    """Marginalize the exact neuron plans into joint probe distributions."""
    def prepare(side, keep):
        if keep.shape != (len(side["units"]),) or keep.dtype != bool or not keep.any():
            raise ValueError("Invalid retained-unit mask")
        y = torch.as_tensor(side["z"][:, keep], device=device, dtype=torch.float32)
        if not torch.allclose(torch.linalg.vector_norm(y, dim=-1), y.new_ones(y.shape[:2]),
                              rtol=0, atol=2e-6):
            raise ValueError("Expected normalized block means")
        cuts = np.r_[0, keep.cumsum()][side["offsets"]]
        return y, list(zip(cuts[:-1], cuts[1:])), np.full((3, len(keep)), -np.inf)

    x, rows, log_u = prepare(vb, vb_keep)
    y, cols, log_v = prepare(vc, vc_keep)
    pair_mass = np.zeros((3, len(rows), len(cols)), dtype=np.float64)
    checks = {}
    for held, name in enumerate(BLOCKS):
        train = [i for i in range(3) if i != held]
        kernel, lu, lv, diag = _coupling(torch.cat([x[i] for i in train], 1),
                                         torch.cat([y[i] for i in train], 1), tile)
        log_u[held, vb_keep], log_v[held, vc_keep] = lu, lv
        # Collapse contiguous neuron groups. Duplicated cuts correspond to a
        # probe with no usable triplets and contribute exactly zero mass.
        reduced = torch.stack([kernel[a:b].sum(0, dtype=torch.float64) for a, b in rows])
        del kernel
        joint = torch.stack([reduced[:, a:b].sum(1) for a, b in cols], 1).cpu().numpy()
        del reduced
        if not np.isclose(joint.sum(), diag["raw_mass"], rtol=1e-7, atol=0) or (joint < 0).any():
            raise ValueError("Probe marginalization changed the transport mass")
        pair_mass[held] = joint / joint.sum()
        checks[name] = diag
    return dict(pair_mass=pair_mass, vb_log_scale=log_u, vc_log_scale=log_v), checks

