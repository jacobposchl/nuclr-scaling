"""Frozen VB -> VC classification versus binary VC probes at joint E41."""
from pathlib import Path
import argparse

import numpy as np

from scripts.compare_joint_cell_geometry import (
    TUNED, REGIONS, arrays, inputs, joint_head, parameters, read_verified,
)


COLLECTION = "2a32c6ece94853e16639e97e33bc904ba612135265ccae9436dbf905083eaa8e"
COUNTS = [(18, 2), (27, 3), (36, 4), (45, 5), (54, 6), (64, 7)]
DRAWS = 100
SEED = 12615


def draw(y, fold, counts, rng):
    """Uniform class-stratified subsets conditional on two usable animal folds."""
    if set(fold) != {0, 1} or set(y) != {0, 1}:
        raise ValueError("Expected two VC folds and two classes")
    keep = []
    for c, n in enumerate(counts):
        pool = np.flatnonzero(y == c)
        if not 2 <= n <= len(pool) or len(np.unique(fold[pool])) != 2:
            raise ValueError("Need both folds per class")
        for _ in range(10000):
            idx = rng.choice(pool, size=n, replace=False)
            if len(np.unique(fold[idx])) == 2:
                keep.extend(idx)
                break
        else:
            raise RuntimeError("Failed to obtain a valid subset")
    return np.sort(keep)


def measure(y, margin):
    if not np.isfinite(margin).all() or set(y) != {0, 1} or y.shape != margin.shape:
        raise ValueError("Invalid evaluation cohort or score")
    sst, vip = margin[y == 0], margin[y == 1]
    a, b = int((sst <= 0).sum()), int((vip > 0).sum())
    auc = np.mean(vip[:, None] > sst) + .5 * np.mean(vip[:, None] == sst)
    return dict(auc=float(auc), sst_correct=a, vip_correct=b, n_sst=len(sst), n_vip=len(vip),
                balanced_accuracy=.5 * (a/len(sst) + b/len(vip)))


def vc_probes(x, y, fold):
    """Training only. Same C grid, tie rules and offset search as the joint analysis."""
    from scripts.tune_inductive_joint import select, fit_one, GRID
    variants, shifts, objectives, _, _ = select(x, y, fold, True)
    for name in ("default", "tuned"):
        j, adjust = variants[name]
        w, b, _, _ = fit_one(x, y, GRID[j])
        offset = float(shifts[j, 1] - shifts[j, 0]) if adjust else 0.
        yield name, w[0], float(b[0]), offset, GRID[j], float(objectives[int(adjust), j])


def analyze(store, manifests, entry, path):
    from scripts.tune_inductive_joint import read_means, check_folds
    from scripts.decode_scaling_logistic import table
    from src.artifacts.store import ArtifactStore, write_json, digest

    base, single, joint = manifests
    vc = inputs(store, base, single, joint, "VC")
    vb = inputs(store, base, single, joint, "VB")
    y, test = vc["labels"], vc["test"]
    data = read_means(ArtifactStore(store.root / entry["source"]), entry, "VC")
    x = data[vc["indices"]].astype(float)
    if x.shape != (237, 256) or not np.isfinite(x).all():
        raise ValueError("Incorrect VC cohort")
    keep = np.isin(y, ["Sst", "Vip"])
    train, query = ~test & keep, test & keep
    labels = (y == "Vip").astype(int)
    train_y, query_y = labels[train], labels[query]
    np.testing.assert_array_equal(np.bincount(train_y), [64, 7])
    np.testing.assert_array_equal(np.bincount(query_y), [18, 9])
    if set(vb["animals"][~vb["test"]]) & set(vc["animals"][test]):
        raise ValueError("Source animal in VC evaluation")
    np.testing.assert_array_equal(np.unique(vb["labels"][~vb["test"]], return_counts=True)[1], [592, 24])
    cv = arrays(read_verified(store, TUNED, joint, "VC_cell_type_E41/cv.npz"))
    np.testing.assert_array_equal(cv["classes"][cv["labels"]], y[~test])
    fold = cv["folds"][keep[~test]]
    animals = vc["animals"][train]
    check_folds(train_y, animals, fold, vc["animals"][test])
    rng = np.random.default_rng(SEED)
    records, weights, scores, selections = [], [], [], []

    def save(source, method, i, w, intercept, offset, c, cv_ba, idx=None):
        margin = x[query] @ w + intercept + offset
        origin = source == "VB"
        group = vb["animals"][~vb["test"]] if origin else animals[idx]
        kind = vb["labels"][~vb["test"]] if origin else y[train][idx]
        counts = [int(sum(kind == k)) for k in ["Sst", "Vip"]]
        row = dict(source=source, method=method, draw=i, vc_labels=0 if origin else len(idx),
                   fit_sst=counts[0], fit_vip=counts[1], sst_animals=len(set(group[kind == "Sst"])),
                   vip_animals=len(set(group[kind == "Vip"])), C=float(c), intercept=intercept,
                   offset=offset, cv_ba=cv_ba, **measure(query_y, margin))
        records.append(row)
        weights.append(w)
        scores.append(margin)

    for name in ("default", "tuned"):
        head = joint_head(store, joint, "VB", 41, name)
        np.testing.assert_array_equal(head["classes"], ["Sst", "Vip"])
        w, b = parameters(head)
        shift = float(head["offsets"][1] - head["offsets"][0])
        save("VB", name, 0, w[1]-w[0], float(head["intercept"].item()), shift, head["C"].item(), "")
        np.testing.assert_allclose(scores[-1], np.diff(x[query] @ w.T + b, axis=1).ravel())
    np.testing.assert_allclose(records[1]["auc"], 156/162)
    for counts in COUNTS:
        for i in range(1 if sum(counts) == len(train_y) else DRAWS):
            idx = draw(train_y, fold, counts, rng)
            check_folds(train_y[idx], animals[idx], fold[idx], vc["animals"][test])
            selections.append(dict(n=int(len(idx)), draw=i, indices=idx.tolist(),
                                   units_hash=digest(vc["units"][train][idx].tolist())))
            for method, w, bias, offset, c, obj in vc_probes(x[train][idx], train_y[idx], fold[idx]):
                save("VC", method, i, w, bias, offset, c, obj, idx)
        print("Completed", counts, flush=True)
    if len(records) != 2 + 2*((len(COUNTS)-1)*DRAWS+1):
        raise ValueError("Missing fits")
    table(path/"results.csv", records)
    np.savez_compressed(path/"fits.npz", weights=weights, margins=scores, truth=query_y,
                        evaluation_units=vc["units"][query], training_units=vc["units"][train],
                        training_folds=fold, training_labels=train_y, training_animals=animals)
    write_json(path/"draws.json", selections)


def main():
    from threadpoolctl import threadpool_limits
    from src.artifacts.store import ArtifactStore, implementation_stamp, file_digest, write_json
    from scripts.tune_inductive_joint import BASE, ALLEN, GRID
    from scripts.decode_scaling_logistic import LOGISTIC
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    store, output = ArtifactStore(args.store.resolve()), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    parents = [dict(kind="analyses", id=a) for a in (BASE, ALLEN, TUNED)]
    manifests = [store.read("analyses", p["id"], verify=False) for p in parents]
    entry, = [e for e in manifests[2]["recipe"]["entries"] if e["collection_id"] == COLLECTION]
    if (entry["model"], entry["epoch"], entry["steps"], entry["run_id"]) != ("joint10", 41, 149978, "gy8rikh7"):
        raise ValueError("Expected the final joint 10M checkpoint")
    if entry not in manifests[0]["recipe"]["entries"]:
        raise ValueError("Unexpected parent entry")
    parents.append(dict(kind="collections", id=COLLECTION))
    recipe = dict(operation="binary_vb_to_vc_joint_e41_labels_v1", parents=parents, entry=entry,
                  implementation=implementation_stamp(), script=file_digest(Path(__file__)),
                  regions=sorted(REGIONS), grid=GRID, logistic=LOGISTIC, counts=COUNTS,
                  repeats=DRAWS, seed=SEED, sampling="Independent class-stratified draws without replacement, "
                  "conditioned on both classes in both archived VC animal folds. Full cohort once.",
                  transfer="Frozen VB default and tuned incl. source offset. No VC labels for VB probes.",
                  target="VC binary SST/VIP. Tune C and offset using pooled training-only OOF BA. "
                  "Exclude PV. Identical 18 SST and 9 VIP held-out cells throughout.")
    write_json(output/"resolved.json", recipe)
    with store.build("analyses", recipe, "Final joint VB to VC transfer and VC label availability", parents) as (stage, aid):
        if stage is not None:
            with threadpool_limits(limits=1):
                analyze(store, manifests, entry, stage)
    store.read("analyses", aid, verify=True)
    (output/"results.csv").write_bytes((store.path("analyses", aid)/"results.csv").read_bytes())
    write_json(output/"eden-result.json", dict(artifactId=aid, resolvedConfig="output/resolved.json"))
    print("Verified", aid, flush=True)


if __name__ == "__main__":
    main()
