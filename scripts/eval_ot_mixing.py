"""Paired VB/VC mixing in frozen encoders, following allen_alignment_panels --average-blocks.

Use the same recording grid and units as the full-session encoder evaluation.
All measurements are made in encoder space, before any projection or centering.
"""
import hashlib

import numpy as np

from src.datasets.stimulus_pairs import POST, VB, VC, annotations, timeline


SHARED = ("gabors", "matched_spontaneous", "flashes")
SPECIFIC = {"VB": ("active", "passive"), "BO": ("scenes", "movies"), "FC": ("movies",)}
MOVIES = {"natural_movie_one", "natural_movie_three", "natural_movie_one_more_repeats",
          "natural_movie_one_shuffled"}
CONDITIONS = ("full", "shared", "dataset_specific")
K = 10


def _dataset(name):
    return {"VB": VB, "VC": VC, VB: VB, VC: VC}[name]


def window_groups(registry, dataset, sid, desc, bounds):
    """Boolean masks on the full 20 s grid, stride 10 s, including the last window.

    Preserve movie presentation boundaries. Straddling windows count towards
    the session mean only, even when two adjacent presentations are both movies.
    """
    dataset = _dataset(dataset)
    raw = annotations(registry, dataset, str(sid))
    protocol = "VB" if dataset == VB else "BO" if any(k == "natural_scenes" for _, _, k in raw) else "FC"
    grid = np.asarray(bounds, dtype=np.float64)
    if (grid.ndim != 2 or grid.shape[1] != 2 or not len(grid)
            or not np.allclose(grid[:, 1] - grid[:, 0], 20, rtol=0, atol=1e-9)
            or np.any(np.diff(grid[:, 0]) <= 0)):
        raise ValueError(f"Invalid 20 s window grid for {sid}")
    masks = {key: np.zeros(len(grid), dtype=bool) for key in SHARED + SPECIFIC[protocol]}
    for a, b, k in timeline(desc["intervals"], raw):
        name = "movies" if k in MOVIES else {POST: SHARED[1], "natural_scenes": "scenes"}.get(k, k)
        if name in masks:
            masks[name] |= (grid[:, 0] >= a) & (grid[:, 1] <= b)
    if any(not mask.any() for mask in masks.values()) or (sum(masks.values()) > 1).any():
        raise ValueError(f"Missing or ambiguous stimulus windows in {sid}")
    return {"full": np.ones(len(grid), dtype=bool), **masks}


def _conditions(means, protocol, n):
    """Match the archived FP16 block storage and FP64 averaging before cosine."""
    specific = SPECIFIC[protocol]
    keys = ("full",) + SHARED + specific
    if set(means) != set(keys):
        raise ValueError(f"Expected {protocol} means for {keys}")
    x = np.stack([np.asarray(means[key], dtype=np.float16) for key in keys]).astype(np.float64)
    if x.shape != (len(keys), n, 256) or not np.isfinite(x).all():
        raise ValueError("Invalid mixing means")
    varying = (x[1] != x[2]).any(1) | (x[1] != x[3]).any(1)
    # Average categories equally regardless of their durations. FC has no scenes.
    pooled = np.stack([x[0], x[1:4].mean(0), x[4:].mean(0)]).astype(np.float32)
    return pooled, varying


def _neighbors(x, mice, device, batch=1024):
    """Exact tiled FP64 cosine search. Exclude every session of the query mouse."""
    import torch

    if len(x) - np.bincount(mice).max() < K:
        raise ValueError("Not enough other-mouse candidates")
    z = torch.as_tensor(x, device=device, dtype=torch.float64)
    lengths = z.norm(dim=1, keepdim=True)
    if not (torch.isfinite(lengths) & (lengths > 0)).all().item():
        raise ValueError("Invalid embedding for cosine search")
    z = z / lengths
    animal = torch.as_tensor(mice, device=device)
    result = torch.empty((len(z), K), device=device, dtype=torch.long)
    for start in range(0, len(z), batch):
        part = slice(start, start + batch)
        sim = z[part] @ z.T
        sim.masked_fill_(animal[part, None] == animal, -torch.inf)
        scores, ids = torch.topk(sim, K + 1, dim=1)
        # torch.topk does not guarantee which index wins an exact tie.
        tied = scores[:, K] == scores[:, K - 1]
        if tied.any().item():
            ids[tied, :K] = torch.argsort(sim[tied], descending=True, stable=True)[:, :K]
        result[part] = ids[:, :K]
        del sim
    result = result.cpu().numpy()
    if ((mice[result] == mice[:, None]).any() or (np.diff(np.sort(result), axis=1) == 0).any()):
        raise ValueError("Invalid other-mouse neighbor list")
    return result


def _mixing(x, mice, vc, device):
    """Weight query neurons equally within dataset, then the two datasets equally."""
    if not vc.any() or vc.all():
        raise ValueError("Mixing requires both VB and VC")
    neighbors = _neighbors(x, mice, device)
    # Independent CPU check against the full candidate set for queries in both directions.
    by_side = (np.flatnonzero(~vc), np.flatnonzero(vc))
    queries = np.concatenate([ids[np.linspace(0, len(ids) - 1, 6, dtype=int)] for ids in by_side])
    normalized = x.astype(np.float64)
    normalized /= np.linalg.norm(normalized, axis=1, keepdims=True)
    d = 1.0 - normalized[queries] @ normalized.T
    d[mice[queries, None] == mice] = np.inf
    expected = np.sort(np.partition(d, K - 1, axis=1)[:, :K])
    observed = np.sort(np.take_along_axis(d, neighbors[queries], axis=1))
    np.testing.assert_allclose(observed, expected, atol=1e-10, rtol=1e-10)
    cross = vc[neighbors] != vc[:, None]
    a, b = float(cross[~vc].mean() * 100), float(cross[vc].mean() * 100)
    return dict(vb_to_vc_pct=a, vc_to_vb_pct=b, balanced_cross_pct=(a + b) / 2)


def evaluate_mixing(sessions, reference="joint", device="cuda"):
    """Score both encoders on identical neurons for all and held-out-only searches.

    Each session has dataset, sid, held_out, rows and means[encoder][group].
    Estimate eligibility once from the original E41, including repaired VC.
    Report model-specific counts of constant triplets to audit the common mask.
    """
    sessions = list(sessions)
    if not sessions or reference not in sessions[0]["means"]:
        raise ValueError("Missing reference encoder")
    models = tuple(sessions[0]["means"])
    if len(models) != 2:
        raise ValueError("Expected original and OT encoders")
    candidate, = [name for name in models if name != reference]

    def protocol(s):
        if _dataset(s["dataset"]) == VB:
            return "VB"
        return "BO" if "scenes" in s["means"][reference] else "FC"

    parts = {name: [] for name in models}
    eligible = {name: [] for name in models}
    units, subjects, protocols, held, recordings = [], [], [], [], []
    seen = set()
    for s in sorted(sessions, key=lambda v: (tuple(SPECIFIC).index(protocol(v)), str(v["sid"]))):
        dataset, sid, rows = _dataset(s["dataset"]), str(s["sid"]), s["rows"]
        p, n = protocol(s), len(rows)
        if ((dataset, sid) in seen or not n or set(s["means"]) != set(models)
                or not isinstance(s["held_out"], (bool, np.bool_))):
            raise ValueError(f"Invalid or duplicate mixing session {sid}")
        seen.add((dataset, sid))
        if (len({row["subject_uid"] for row in rows}) != 1
                or any(str(row["session_id"]) != sid or _dataset(row["dataset_id"]) != dataset
                       for row in rows)):
            raise ValueError(f"Session metadata mismatch for {sid}")
        for model in models:
            pooled, varying = _conditions(s["means"][model], p, n)
            parts[model].append(pooled)
            eligible[model].append(varying)
        units.extend(row["unit_uid"] for row in rows)
        subjects.extend(row["subject_uid"] for row in rows)
        protocols.extend([p] * n)
        held.extend([s["held_out"]] * n)
        recordings.extend([len(seen)] * n)
    if len(set(units)) != len(units):
        raise ValueError("Duplicate neuron IDs")
    mice = np.unique(subjects, return_inverse=True)[1]
    protocols, held, recordings = map(np.asarray, (protocols, held, recordings))
    varying = {name: np.concatenate(eligible[name]) for name in models}
    data = {name: np.concatenate(parts.pop(name), axis=1) for name in models}
    report = dict(k=K, metric="raw 256-D cosine, other mice only, equal VB and VC query weight",
                  cohort_reference=reference, shared=list(SHARED), dataset_specific=SPECIFIC,
                  held_out_rule="restrict both queries and candidates to evaluation sessions",
                  mice_in_both_splits=int(len(np.intersect1d(mice[held], mice[~held]))))
    if report["mice_in_both_splits"]:
        raise ValueError("Mixing splits share mice")
    for cohort, pool in (("full", np.ones_like(held)), ("held_out", held)):
        keep = pool & varying[reference]
        counts = {}
        for p in SPECIFIC:
            mask = pool & (protocols == p)
            included = mask & keep
            counts[p] = dict(sessions=int(np.unique(recordings[mask]).size),
                             sessions_retained=int(np.unique(recordings[included]).size),
                             mice=int(np.unique(mice[included]).size),
                             units_total=int(mask.sum()), units_retained=int(included.sum()),
                             constant_triplets={m: int((mask & ~varying[m]).sum()) for m in models},
                             eligibility_disagreements=int((mask & (varying[reference] != varying[candidate])).sum()))
        ids = hashlib.sha256("\n".join(u for u, ok in zip(units, keep) if ok).encode()).hexdigest()
        stats = {}
        for name in models:
            stats[name] = {
                key: _mixing(data[name][j, keep], mice[keep], protocols[keep] != "VB", device)
                for j, key in enumerate(CONDITIONS)
            }
        delta = {key: stats[candidate][key]["balanced_cross_pct"] - stats[reference][key]["balanced_cross_pct"]
                 for key in CONDITIONS}
        report[cohort] = dict(counts=counts, unit_uid_sha256=ids, metrics=stats, delta_pp=delta)
    return report
