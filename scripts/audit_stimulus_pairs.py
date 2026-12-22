"""Positive-pair timing audit for the inductive probe-window NuCLR sampler."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import json
from math import comb
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np


REG = "configs/registries/allen_full_non_opto_ibl.json"
SPLIT = "configs/splits/allen_ibl_inductive_pretrain_probe_qc.json"
JOINT = "configs/train_nuclr_joint_inductive_probe_window_150k.yaml"
BASE = "configs/train_nuclr_allen_ibl_full.yaml"
ALLEN = {"allen_visual_behavior": "VB", "allen_visual_coding": "VC"}
GAP = "unlabeled"
POST = "post_gabor_spontaneous"
DUR, LIMIT = 20., 120.
QUAD = {n: np.polynomial.legendre.leggauss(n) for n in (12, 24)}


def annotations(f, dataset):
    """Return stimulus epochs, preserving repeats and protocol-specific labels."""
    if dataset == "VB":
        return [(float(a), float(b), name)
                for name, group in f["intervals/blocks"].items()
                if name not in ("domain", "optotagging") and "start" in group and "end" in group
                for a, b in zip(group["start"][:], group["end"][:], strict=True)]
    from src.datasets.allen_sessions import text
    g = f["stimulus_epochs"]
    return [(float(a), float(b), text(k)) for a, b, k in
            zip(g["start"][:], g["end"][:], g["type"][:], strict=True)
            if text(k) not in ("optotagging", "domain")]


def timeline(valid, raw):
    """Use actual valid time. Stimulus overrides the overlapping VB gray-screen label."""
    labels = {"gabor": "gabors", "flash": "flashes"}
    raw = [(a, b, labels.get(k, k)) for a, b, k in raw]
    gabor_end, = [b for a, b, k in raw if k == "gabors"]
    flash_start, = [a for a, b, k in raw if k == "flashes"]
    assert 280 < flash_start - gabor_end < 300
    result = []
    for lo, hi in valid:
        cuts = sorted({lo, hi} | {t for a, b, _ in raw for t in (a, b) if lo < t < hi})
        for a, b in zip(cuts, cuts[1:]):
            active = [(k, j) for j, (l, h, k) in enumerate(raw) if l < b and h > a]
            named = [(k, j) for k, j in active if k != "spontaneous"]
            if len(named) > 1:
                raise ValueError(f"Overlapping named stimuli: {named}")
            k, j = (named or active or [(GAP, -1)])[0]
            if k == "spontaneous" and a >= gabor_end and b <= flash_start:
                k = POST
            if result and result[-1][1:] == (a, k, j):
                result[-1] = (result[-1][0], b, k, j)
            else:
                result.append((a, b, k, j))
    return [(a, b, k) for a, b, k, _ in result]


def cells(valid, epochs):
    """Legal start ranges of constant block at start, midpoint and end of a view."""
    left = [a for a, _, _ in epochs]
    edges = {t - d for a, b, _ in epochs for t in (a, b) for d in (0, DUR/2, DUR)}
    out = []
    for lo, hi in valid:
        if hi - lo <= DUR:
            continue
        cuts = sorted({lo, hi-DUR} | {t for t in edges if lo < t < hi-DUR})
        for a, b in zip(cuts, cuts[1:]):
            u = (a+b)/2
            ids = [bisect_right(left, u+d)-1 for d in (0, DUR/2, DUR)]
            out.append((a, b, *ids))
    return out


def integrate(spans, n):
    """Integrate P(y in cell j | x) over x, uniform on all valid starts.

    For each legal x, y is uniform on the union of valid starts within 120 s.
    Cut where either moving limit changes cells, then integrate the resulting
    linear-over-linear conditional probability with Gauss-Legendre quadrature.
    """
    lo, hi = np.array([s[:2] for s in spans]).T
    points = np.r_[lo, hi]
    knots = np.unique(np.r_[points, points-LIMIT, points+LIMIT])
    a, b = knots[:-1], knots[1:]
    ix = np.searchsorted(lo, a, side="right")-1
    use = (ix >= 0) & (b <= hi[ix])
    a, b, ix = a[use], b[use], ix[use]
    nodes, weights = QUAD[n]
    x = ((b+a)[:, None] + (b-a)[:, None]*nodes)/2
    width = np.maximum(0., np.minimum(x[..., None]+LIMIT, hi)
                       - np.maximum(x[..., None]-LIMIT, lo))
    width /= width.sum(axis=2, keepdims=True)
    mass = (b-a)[:, None]/(2*(hi-lo).sum()) * np.einsum("ijk,j->ik", width, weights)
    out = np.zeros((len(lo), len(lo)))
    np.add.at(out, ix, mass)
    np.testing.assert_allclose(out.sum(axis=1), (hi-lo)/(hi-lo).sum(), atol=1e-12)
    return out


def classify(first, second, epochs):
    a, m, b = first
    c, n, d = second
    s, t = epochs[m][2], epochs[n][2]
    known = GAP not in (s, t)
    if a != b or c != d:
        status = "straddle"
    elif not known:
        status = "unlabeled"
    elif m == n:
        status = "same_block"
    elif s == t:
        status = "repeat"
    else:
        status = "different"
    return s, t, status, (m != n), (a != c)


def expected(epochs, valid):
    intervals = cells(valid, epochs)
    p = integrate(intervals, 24)
    np.testing.assert_allclose(p, integrate(intervals, 12), atol=2e-12, rtol=1e-11)
    counts = Counter()
    for i, j in zip(*np.where(p > 0)):
        key = classify(intervals[i][2:], intervals[j][2:], epochs)
        counts[key] += float(p[i, j])
    assert abs(sum(counts.values())-1) < 1e-10
    return counts


def unit_matches(n):
    """Mean shared IDs per pair after independent dropout and retries on zero overlap."""
    lo = max(2, n//2)
    empty = sum(comb(n-i, j) / comb(n, j) for i in range(lo, n-lo+1)
                for j in range(lo, n-i+1)) / (n-lo+1)**2
    return ((lo+n)/2)**2 / n / (1-empty)


def measures(c):
    total = sum(c.values())
    def fraction(fn):
        return sum(v for k, v in c.items() if fn(*k)) * 100 / total
    def status(key):
        return fraction(lambda s, t, group, *_: group == key)
    same, different, repeat, straddle, unknown = map(
        status, ("same_block", "different", "repeat", "straddle", "unlabeled"))
    assert abs(same+different+repeat+straddle+unknown-100) < 1e-7
    no_mid = fraction(lambda s, t, *_: GAP in (s, t))
    change = fraction(lambda s, t, *_: GAP not in (s, t) and s != t)
    return dict(pairs=total, same_block_pct=same, different_pct=different, repeat_pct=repeat,
                straddle_pct=straddle, unlabeled_pct=unknown, midpoint_change_pct=change,
                midpoint_unknown_pct=no_mid, midpoint_known_change_pct=(
                    change*100/(100-no_mid) if no_mid < 100-1e-8 else None),
                midpoint_block_change_pct=fraction(lambda s,t,g,m,a: m and GAP not in (s,t)),
                start_block_change_pct=fraction(lambda s,t,g,m,a: a),
                any_boundary_pct=fraction(lambda s,t,g,m,a: m or g == "straddle"),
                fully_labeled_change_pct=(different*100/(same+different+repeat)
                                           if same+different+repeat > 1e-9 else None))


def draw_check(ds, sampler, catalog):
    """Fresh draw with production time samplers. Distinct RNG for second views."""
    seen = Counter()
    counts = defaultdict(Counter)
    def lookup(x, starts, epochs):
        ids = [bisect_right(starts, t)-1 for t in (x.start, (x.start+x.end)/2, x.end-1e-9)]
        assert ids[0] >= 0 and x.end <= epochs[ids[2]][1]+1e-8
        return ids
    for x in sampler:
        rid = ds.dataset.probe_sources[x.recording_id]
        if rid not in catalog:
            continue
        y = ds._get_second_view(x)
        assert y.recording_id == x.recording_id and abs(x.start-y.start) <= LIMIT+1e-9
        starts, epochs = catalog[rid]
        k = classify(lookup(x, starts, epochs), lookup(y, starts, epochs), epochs)
        counts[rid][k] += 1
        seen[x.recording_id] += 1
    assert dict(seen) == {p: n for p,n in sampler.probe_capacities.items()
                          if ds.dataset.probe_sources[p] in catalog}
    return counts


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def run(out, data, sampler, ds):
    import h5py
    from src.artifacts.store import write_json

    per_session, timeline_rows, meta = [], [], {}
    all_probs, catalog = {}, {}
    budgets, neurons = Counter(), Counter()
    for p, count in sampler.probe_capacities.items():
        rid = data.probe_sources[p]
        if data._recordings[rid][0] not in ALLEN:
            continue
        budgets[rid] += count
        size = sum(r["probe_uid"] == p for r in data._recordings[rid][2]["rows"])
        neurons[rid] += count * unit_matches(size)
    for rid in sorted(budgets):
        dataset, sid, desc = data._recordings[rid]
        name = ALLEN[dataset]
        valid = desc["intervals"]
        with h5py.File(data.registry.path(dataset, sid), "r") as f:
            raw = annotations(f, name)
        protocol = name if name == "VB" else ("BO" if any(k=="natural_scenes" for _,_,k in raw) else "FC")
        epochs = timeline(valid, raw)
        catalog[rid] = ([a for a,_,_ in epochs], epochs)
        meta[rid] = (name, protocol, sid)
        timeline_rows.extend(dict(dataset=name, protocol=protocol, session=sid, start=a, end=b,
                                  label=k) for a,b,k in epochs)
        result = expected(epochs, valid)
        all_probs[rid] = result
        per_session.append(dict(dataset=name, protocol=protocol, session=sid, units=len(desc["rows"]),
                                **measures({k: v*budgets[rid] for k,v in result.items()})))
    protocols = Counter(p for d,p,s in meta.values())
    if protocols != {"VB":88, "BO":16, "FC":26}:
        raise ValueError(f"Unexpected protocol counts {protocols}")
    write(out/"intervals.csv", timeline_rows)
    write(out/"sessions.csv", per_session)
    print("Integrated", protocols, flush=True)
    drawn = draw_check(ds, sampler, catalog)
    rows, stim, pairs = [], [], []
    for group in ("VB","VC","BO","FC","VB+VC"):
        group_ids = [rid for rid,(d,p,s) in meta.items() if group in (d,p,"VB+VC")]
        for stat, weights in (("expected", budgets), ("unit_matches", neurons), ("sample", None)):
            counts = Counter()
            for rid in group_ids:
                if weights is None:
                    counts.update(drawn[rid])
                else:
                    counts.update({k:v*weights[rid] for k,v in all_probs[rid].items()})
            overall = measures(counts)
            rows.append(dict(group=group, method=stat, sessions=len(group_ids), **overall))
            if stat == "expected":
                target = overall
            if stat == "sample":
                for key in ("different_pct","straddle_pct","midpoint_change_pct","same_block_pct"):
                    if abs(target[key] - overall[key]) > 600*np.sqrt(.25 / overall["pairs"]):
                        raise ValueError(f"Sampler check failed for {group} {key}")
            print(group, stat, round(overall["pairs"],3),
                  {k:round(overall[k],4) for k in ("midpoint_change_pct","different_pct","straddle_pct",
                                                    "same_block_pct","unlabeled_pct")}, flush=True)
            for label in sorted({k[0] for k in counts}):
                by_stim = {k:v for k,v in counts.items() if k[0]==label}
                stim.append(dict(group=group, method=stat, anchor=label, **measures(by_stim)))
                for other in sorted({k[1] for k in by_stim}):
                    n = sum(v for k,v in by_stim.items() if k[1]==other)
                    pairs.append(dict(group=group, method=stat, anchor=label, partner=other,
                                      pairs=n, conditional_pct=n*100/sum(by_stim.values())))
    write(out/"totals.csv", rows)
    write(out/"by_stimulus.csv", stim)
    write(out/"transitions.csv", pairs)
    write_json(out/"summary.json", rows)


def main():
    import yaml
    from src.datasets.probe_balanced import ProbeBalancedDataset, ProbeContrastiveDatasetWrapper
    from src.samplers.probe_window import ProbeWindowSampler
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    j = yaml.safe_load(Path(JOINT).read_text())
    b = yaml.safe_load(Path(BASE).read_text())
    assert (b["views"]["duration"], b["views"]["max_distance"]) == (DUR, LIMIT)
    assert j["dataset"]["split_manifest"] == SPLIT and j["loss"]["weighting"] == "equal_probe"
    assert j["train_transform"]["transforms"][0]["min_units"] == .5
    data = ProbeBalancedDataset(root=None, regime="pretrain", split="train+val", registry=REG,
                                split_manifest=SPLIT, probe_qc=j["dataset"]["probe_qc"], window_length=DUR)
    ds = ProbeContrastiveDatasetWrapper(data, None)
    ds.enable_two_views(max_distance=LIMIT, seed=b["seed"]+1)
    sampler = ProbeWindowSampler(sampling_intervals=ds.get_sampling_intervals(), window_length=DUR,
                                 batch_size=j["batch_size"], seed=b["seed"])
    print("Capacities", sampler.dataset_capacities, "probes", len(data.probe_sources), flush=True)
    if sampler.dataset_capacities != j["expected_probe_window_capacity"]:
        raise ValueError("Workstation and joint training capacities differ")
    recipe = dict(operation="audit_stimulus_pairs", files={p:file_digest(p) for p in (JOINT,BASE,REG,SPLIT)},
                  script=file_digest(__file__), implementation=implementation_stamp(),
                  duration_s=DUR, max_distance_s=LIMIT, probe_count=len(data.probe_sources),
                  capacities=sampler.dataset_capacities, sources=data.provenance["sources"],
                  seed=b["seed"], partner_seed=b["seed"]+1, batch=j["batch_size"],
                  expectation="Continuous starts and conditional partner ranges. Equal weight per probe pair.",
                  sample="Fresh epoch using production ProbeWindowSampler and _get_second_view. No GPU.",
                  anchor="First view midpoint. Post-Gabor spontaneous separated from other spontaneous.",
                  labels="Same block, different labels, repeat of same label, either window straddles a "
                         "boundary, or at least one fully in unlabeled time and no straddle.")
    write_json(args.output/"resolved.json", recipe)
    store = ArtifactStore(args.store)
    with store.build("analyses", recipe, "NuCLR positive pairs crossing stimulus boundaries") as (stage, aid):
        if stage is not None:
            run(stage, data, sampler, ds)
    store.read("analyses", aid, verify=True)
    root = store.path("analyses", aid)
    with ZipFile(args.output/"pairs.zip", "w", compression=ZIP_DEFLATED) as z:
        for path in sorted(root.iterdir()):
            if path.suffix in (".csv", ".json"):
                z.write(path, path.name)
    outputs = [dict(versionId=aid, path="pairs.zip", kind="analysis")]
    try:
        from eden_compute.manifest import write_manifest
    except ImportError:
        write_json(args.output/"eden-artifacts.json", dict(inputs=[], outputs=outputs))
    else:
        write_manifest(inputs=[], outputs=outputs, output_dir=args.output)
    write_json(args.output/"eden-result.json", dict(artifactId=aid, resolvedConfig="output/resolved.json"))
    print("Verified", aid, flush=True)


if __name__ == "__main__":
    main()
