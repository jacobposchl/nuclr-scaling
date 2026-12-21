"""Within-neuron stimulus variation in the joint E41 VB and VC-BO means."""
import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
import zipfile

import numpy as np

from scripts import allen_stimulus_cosine as base


def mean_ss(x, mu):
    """Sum of feature variances, averaging the leading dimension in chunks."""
    total = 0.0
    for start in range(0, len(x), 2048):
        part = slice(start, start+2048)
        diff = x[part] - (mu[part] if mu.ndim == x.ndim else mu)
        total += float(np.sum(diff*diff))
    return total / np.prod(x.shape[:-1]).item()


def decompose(x, sizes):
    """Orthogonal split of total sum of squares for a balanced neuron x block panel."""
    grand = x.mean(axis=(0, 1))
    centers = x.mean(axis=1)
    total = mean_ss(x, grand)
    within = mean_ss(x, centers[:, None, :])
    between = mean_ss(centers, grand)
    session_centers = np.stack([v.mean(0) for v in np.split(centers, np.cumsum(sizes)[:-1])])
    recording = np.repeat(session_centers, sizes, axis=0)
    by_session = mean_ss(recording, grand)
    by_unit = mean_ss(centers, recording)
    np.testing.assert_allclose([within+between, by_session+by_unit], [total, between],
                               atol=1e-11, rtol=1e-11)
    return dict(total=total, within=within, between=between, session=by_session,
                neuron_within_session=by_unit, within_pct=100*within/total,
                between_pct=100*between/total, session_pct=100*by_session/total,
                neuron_within_session_pct=100*by_unit/total,
                within_pct_after_session_centering=100*within/(by_unit+within))


def compare(x):
    """Mean cosine distances and cross-block identification rates in one session."""
    n, k, _ = x.shape
    if n < 2:
        raise ValueError("Need at least two neurons in each recording")
    blocks = np.ascontiguousarray(x.transpose(1, 0, 2))
    for i, j in combinations(range(k), 2):
        a, b = blocks[i], blocks[j]
        sim = a @ b.T
        diag = sim.diagonal().copy()
        same = 1 - diag.mean()
        other = 1 - (sim.sum()-diag.sum())/(n*(n-1))
        # Independent identities for both means.
        direct = np.einsum("ij,ij->i", a-b, a-b).mean()/2
        all_pairs = 1 - a.mean(0) @ b.mean(0)
        np.testing.assert_allclose([same, (same+(n-1)*other)/n], [direct, all_pairs],
                                   atol=1e-12, rtol=1e-12)
        np.fill_diagonal(sim, -np.inf)
        # Ties with another unit are not unique matches.
        fwd = (diag > sim.max(axis=1)).mean()
        rev = (diag > sim.max(axis=0)).mean()
        yield (i, j), [same, other, 100*fwd, 100*rev, 100/n]


def write_table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(folder, stage):
    sessions = json.loads((folder / "index.json").read_text())["sessions"]
    variance, comparisons, by_session = [], [], []
    for p, keys, cohort in [("VB", base.ROWS, (103, 54, 72370)),
                             ("BO", base.COLS, (32, 32, 21842))]:
        name = "VB" if p == "VB" else "VC-BO"
        recs = [s for s in sessions if s["protocol"] == p]
        sizes = [s["units"] for s in recs]
        if {s["split"] for s in recs} != {"pretrain", "eval"}:
            raise ValueError("Unexpected splits")
        x, mice, _ = base.load_means(folder, sessions, p, keys, cohort)
        for mode in ["raw", "unit_length"]:
            if mode == "unit_length":
                lengths = np.linalg.norm(x, axis=2)
                if not np.all(lengths > 0):
                    raise ValueError("Undefined cosine")
                x /= lengths[:, :, None]
            for k in (5, 3):
                v = decompose(x[:, :k], sizes)
                variance.append(dict(dataset=name, vectors=mode, blocks=k, neurons=len(x),
                                     sessions=len(recs), mice=len(np.unique(mice)), **v))
                print(name, mode, k, v, flush=True)
        totals = {ij: np.zeros(5) for ij in combinations(range(len(keys)), 2)}
        for s, subset in zip(recs, np.split(x, np.cumsum(sizes)[:-1]), strict=True):
            for (i, j), values in compare(subset):
                totals[i, j] += len(subset) * np.array(values)
                by_session.append(dict(dataset=name, session=s["session"], mouse=s["animal"],
                                       split=s["split"], neurons=len(subset), first=keys[i],
                                       second=keys[j], same_cosine=values[0], other_cosine=values[1],
                                       first_to_second_pct=values[2], second_to_first_pct=values[3],
                                       chance_pct=values[4]))
        for (i, j), val in totals.items():
            same, other, fwd, rev, chance = val / len(x)
            comparisons.append(dict(dataset=name, first=keys[i], second=keys[j], same_cosine=same,
                                    other_cosine=other, first_to_second_pct=fwd, second_to_first_pct=rev,
                                    self_nearest_pct=(fwd+rev)/2, chance_pct=chance))
        for k in (5, 3):
            mean = np.mean([v for (i, j), v in totals.items() if j < k], axis=0) / len(x)
            within = next(r["within"] for r in variance if r["dataset"] == name
                          and r["vectors"] == "unit_length" and r["blocks"] == k)
            np.testing.assert_allclose(within, (k-1)*mean[0]/k, atol=1e-12, rtol=1e-12)
            print(name, k, "paired distances, self retrieval by direction and chance", mean, flush=True)
        del x, subset
    write_table(stage / "variance.csv", variance)
    write_table(stage / "pairs.csv", comparisons)
    write_table(stage / "sessions.csv", by_session)


def main():
    from threadpoolctl import threadpool_limits
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    store = ArtifactStore(args.store)
    source = store.read("analyses", base.PARENT, verify=True)["recipe"]
    joint = source["entries"]["joint10"]
    if (joint["epoch"], joint["steps"]) != (41, 149978):
        raise ValueError("Unexpected checkpoint")
    recipe = dict(operation="allen_neuron_variation", parent=base.PARENT, joint=joint,
                  vb=base.ROWS, vc_bo=base.COLS, shared=base.SHARED, windows=source["windows"],
                  cohort="Same E41 pretraining and evaluation units as the global map",
                  variance="Raw and unit-length. Equal weight for each neuron and block. Within unit, "
                  "between unit centers in recordings and between recording centers. Per dataset.",
                  comparison="Cosine, different blocks within recording. Same unit vs all other units "
                  "in target block. Strict top-1 self matches in both directions. Equal anchor weights.",
                  script=file_digest(__file__), loader=file_digest(base.__file__),
                  implementation=implementation_stamp())
    write_json(args.output / "resolved.json", recipe)
    with store.build("analyses", recipe, "Joint E41 stimulus and neuron variation",
                     [dict(kind="analyses", id=base.PARENT)]) as (stage, aid):
        if stage is not None:
            with threadpool_limits(limits=2, user_api="blas"):
                analyze(store.path("analyses", base.PARENT), stage)
    store.read("analyses", aid, verify=True)
    root = store.path("analyses", aid)
    with zipfile.ZipFile(args.output / "variation.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("manifest.json", "variance.csv", "pairs.csv", "sessions.csv"):
            z.write(root / name, name)
    inputs = [dict(collectionId=base.PARENT, versionId=base.PARENT)]
    outputs = [dict(versionId=aid, path="variation.zip", kind="analysis")]
    try:
        from eden_compute.manifest import write_manifest
    except ImportError:
        write_json(args.output / "eden-artifacts.json", dict(inputs=inputs, outputs=outputs))
    else:
        write_manifest(inputs=inputs, outputs=outputs, output_dir=args.output)
    write_json(args.output / "eden-result.json", dict(artifactId=aid, resolvedConfig="output/resolved.json"))
    print("Verified", aid, flush=True)


if __name__ == "__main__":
    main()
