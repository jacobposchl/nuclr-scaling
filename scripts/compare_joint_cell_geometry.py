"""Compare joint and single Allen cell-type clouds with saved probes, without fitting."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np


TUNED = "150da77359921f3e9167ea9467035759517b79ec0af23260bc2bd048733d97dd"
REGIONS = {"VISp", "VISal", "VISam", "VISl", "VISpm", "VISrl"}
COHORTS = {"VB": (616, 119), "VC": (176, 61)}


def parameters(head):
    weights, bias = head["coef"], head["intercept"]
    if len(weights) == 1:
        weights = np.vstack((np.zeros_like(weights), weights))
        bias = np.r_[0., bias]
    return weights, bias + head["offsets"]


def contrast(head, a, b):
    keys = list(head["classes"])
    i, j = keys.index(a), keys.index(b)
    weights, bias = parameters(head)
    delta = weights[j] - weights[i]
    scale = np.linalg.norm(delta)
    if scale < 1e-14:
        raise ValueError("Degenerate contrast")
    return delta / scale, (bias[j] - bias[i]) / scale


def projection(x, y, a, b, axis, shift):
    """Equal-class population variance. Positive margins favor b. No cutoff search."""
    margin = x @ axis + shift
    left, right = margin[y == a], margin[y == b]
    spread = np.sqrt((left.var() + right.var()) / 2)
    if not np.isfinite(spread) or spread <= 0:
        raise ValueError("Invalid projected spread")
    gap = right.mean() - left.mean()
    # Mann-Whitney AUC with half credit for ties. Class order fixes the sign.
    order = np.searchsorted(np.sort(left), right, side="left")
    ties = np.searchsorted(np.sort(left), right, side="right") - order
    return dict(gap=gap, pooled_sd=spread, standardized_gap=gap/spread,
                auc=np.mean(order + .5*ties)/len(left),
                mean_a=left.mean(), mean_b=right.mean(),
                boundary_from_midpoint_sd=-(left.mean() + right.mean())/(2*spread),
                variance_a=left.var(), variance_b=right.var())


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def read_verified(store, artifact, manifest, relative):
    from src.artifacts.store import file_digest
    path = store.path("analyses", artifact) / relative
    if file_digest(path) != manifest["files"][relative]:
        raise ValueError(f"Input changed: {path}")
    return path


def inputs(store, base, single, joint, dataset):
    from scripts.tune_inductive_joint import BASE, ALLEN, read_csv
    from src.artifacts.store import digest
    tag = f"{dataset}_cell_type"
    data = arrays(read_verified(store, BASE, base, tag+".npz"))
    key = digest([data[k].tolist() for k in ("units", "labels", "animals", "test")])
    if key != joint["recipe"]["folds"][tag]["cohort"]:
        raise ValueError("Incorrect joint cohort")
    neurons = read_csv(read_verified(store, ALLEN, single, "cohorts/neurons.csv"))
    rows = [r for r in neurons if r["dataset"] == dataset and r["task"] == "cell_type"]
    if not {r["region"] for r in rows} <= REGIONS:
        raise ValueError("Unexpected visual area")
    test = data["test"]
    if (sum(~test), sum(test)) != COHORTS[dataset]:
        raise ValueError("Cohort size changed")
    if set(data["animals"][test]) & set(data["animals"][~test]):
        raise ValueError("Animal overlap")
    for mask, label in ((~test, "pretrain"), (test, "eval")):
        lookup = {data["units"][i]: i for i in np.flatnonzero(mask)}
        matched = [r for r in rows if r["split"] == label]
        order = np.array([lookup[r["unit_uid"]] for r in matched])
        np.testing.assert_array_equal(np.sort(order), np.flatnonzero(mask))
        for field, source in (("labels", "label"), ("animals", "animal")):
            np.testing.assert_array_equal(data[field][order], [r[source] for r in matched])
        data[label+"_order"] = order
    return data


def joint_head(store, joint, dataset, epoch, method):
    return arrays(read_verified(store, TUNED, joint, f"{dataset}_cell_type_E{epoch:02d}/{method}.npz"))


def observations(store, manifests, data, entry, d, reference):
    from scripts.tune_inductive_joint import ALLEN, read_means, matched_index
    from src.artifacts.store import ArtifactStore
    _, single, joint = manifests
    epoch, test = entry["epoch"], data["test"]
    if entry["model"] == "joint10":
        source = ArtifactStore(store.root / entry["source"])
        index = matched_index(source, entry["collection_id"], d)
        if not index or index != reference:
            raise ValueError("Unit, window or session drift")
        x = read_means(source, entry, d)[data["indices"]].astype(float)
        heads = {name: joint_head(store, joint, d, k, method) for name, k, method in
                 (("early", 1, "tuned"), ("joint_e5", 5, "tuned"),
                  ("refitted", epoch, "tuned"), ("default", epoch, "default"))
                 if k <= epoch}
        other = "VC" if d == "VB" else "VB"
        heads["other_dataset"] = joint_head(store, joint, other, epoch, "tuned")
    else:
        def saved(k, name):
            return arrays(read_verified(store, ALLEN, single, f"epochs/{d}/E{k}/{name}.npz"))
        cache = saved(epoch, "cell_data")
        train, query = data["pretrain_order"], data["eval_order"]
        for key, expected in (("train_y", data["labels"][train]), ("truth", data["labels"][query]),
                              ("unit_uid", data["units"][query]), ("animals", data["animals"][query])):
            np.testing.assert_array_equal(cache[key], expected)
        x = np.empty((len(test), 256))
        x[train], x[query] = cache["training"], cache["query"]
        heads = dict(early=saved(5, "cell_type_tuned"), refitted=saved(epoch, "cell_type_tuned"),
                     default=saved(epoch, "cell_type_default"))
    if x.shape != (len(test), 256) or not np.isfinite(x).all():
        raise ValueError("Invalid features")
    return x, heads


def measure(key, data, x, heads, rows):
    from scripts.decode_scaling_logistic import score
    from src.artifacts.allen_vis_readouts import cloud_geometry
    y, test = data["labels"], data["test"]
    classes = np.unique(y)
    for name, head in heads.items():
        if name == "other_dataset":
            continue
        np.testing.assert_array_equal(classes, head["classes"])
        w, b = parameters(head)
        predicted = classes[(x[test] @ w.T + b).argmax(1)]
        if name in ("refitted", "default"):
            expected = "predictions" if key["model"] == "joint10" else "prediction"
            actual = predicted if expected == "predictions" else predicted[np.searchsorted(
                np.flatnonzero(test), data["eval_order"])]
            np.testing.assert_array_equal(actual, head[expected])
        ba, confusion = score(y[test], predicted, classes)
        for i, c in enumerate(classes):
            rows["scores"].append(dict(**key, axis=name, balanced_accuracy=ba, cell_type=c,
                                       correct=confusion[i, i], n=confusion[i].sum(),
                                       predicted=confusion[:, i].sum()))
    for split, mask in (("pretrain", ~test), ("eval", test)):
        fields = dict(**key, split=split)
        z, labels = x[mask], y[mask]
        within, _, between = cloud_geometry(z, labels, 0)
        rows["within"].extend(dict(**fields, **s) for s in within)
        rows["between"].extend(dict(**fields, **s) for s in between)
        for a, b in combinations(classes, 2):
            pair = f"{a}–{b}"
            early = contrast(heads["early"], a, b)[0]
            current = contrast(heads["refitted"], a, b)[0]
            for name, head in heads.items():
                if not {a, b} <= set(head["classes"]):
                    continue
                direction, bias = contrast(head, a, b)
                result = projection(z, labels, a, b, direction, bias)
                rows["projections"].append(dict(**fields, pair=pair, axis=name,
                                                cosine_early=direction @ early,
                                                cosine_current=direction @ current, **result))


def main():
    from threadpoolctl import threadpool_limits
    from scripts.tune_inductive_joint import BASE, ALLEN, RUNS, matched_index
    from scripts.decode_scaling_logistic import table
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, output = args.store.resolve(), args.output
    output.mkdir(exist_ok=True, parents=True)
    store = ArtifactStore(root)
    parents = [dict(kind="analyses", id=k) for k in (BASE, ALLEN, TUNED)]
    manifests = [store.read("analyses", p["id"], verify=False) for p in parents]
    base, single, joint = manifests
    entries = [e for e in base["recipe"]["entries"] if e["model"] in ("VB", "VC", "joint10")]
    joint_entries = sorted([e for e in entries if e["model"] == "joint10"], key=lambda e: e["epoch"])
    if joint_entries != joint["recipe"]["entries"] or joint["recipe"]["parent"] != BASE:
        raise ValueError("Joint collection inventory differs")
    for model in ("VB", "VC", "joint10"):
        run, steps, epochs, _ = RUNS[model]
        observed = sorted((e["run_id"], e["epoch"], e["steps"]) for e in entries if e["model"] == model)
        if observed != [(run, e, e*steps) for e in epochs]:
            raise ValueError(f"Incomplete {model} trajectory")
    cohorts = {d: inputs(store, base, single, joint, d) for d in COHORTS}
    recipe = dict(operation="joint_single_six_area_geometry_v1", sources=parents, entries=entries,
                  regions=sorted(REGIONS), cohorts=COHORTS, implementation=implementation_stamp(),
                  script=file_digest(Path(__file__)), anchor="Single E5. Joint E1 plus E5 from E5 onward.",
                  features="Raw 256-D unit means. Matched pretrain and eval animals by dataset.",
                  axis="Unit vector of class b minus a weights. Saved tuned heads unless default.",
                  other_dataset="Simultaneous joint opposite dataset tuned SST-VIP contrast only.",
                  measures="Population moments. Equal class RMS. Pairwise AUC gives ties half credit.")
    write_json(output/"resolved.json", recipe)
    parents = parents + [dict(kind="collections", id=e["collection_id"]) for e in joint_entries]
    tables = ("within", "between", "scores", "projections")
    with store.build("analyses", recipe, "Joint and single 10M Allen cell-type geometry", parents) as (stage, aid):
        if stage is not None:
            rows = {t: [] for t in tables}
            count = 0
            with threadpool_limits(limits=1):
                for d, data in cohorts.items():
                    reference = matched_index(ArtifactStore(root / joint_entries[0]["source"]),
                                              joint_entries[0]["collection_id"], d)
                    for entry in entries:
                        if entry["model"] not in (d, "joint10"):
                            continue
                        key = dict(dataset=d, **{k: entry[k] for k in ("model", "epoch", "steps")})
                        x, heads = observations(store, manifests, data, entry, d, reference)
                        measure(key, data, x, heads, rows)
                        count += 1
                        if count % 10 == 0:
                            print(f"Verified {count}/148", flush=True)
            if count != 148:
                raise ValueError("Expected 148 checkpoint-dataset observations")
            for t, records in rows.items():
                table(stage/(t+".csv"), records)
            write_json(stage/"index.json", dict(observations=count, saved_predictions_verified=2*count,
                                                 rows={k: len(v) for k, v in rows.items()}))
    store.read("analyses", aid, verify=True)
    for name in [t+".csv" for t in tables] + ["index.json"]:
        (output/name).write_bytes((store.path("analyses", aid)/name).read_bytes())
    write_json(output/"eden-result.json", dict(artifactId=aid, resolvedConfig="output/resolved.json"))
    print("Verified", aid, flush=True)


if __name__ == "__main__":
    main()
