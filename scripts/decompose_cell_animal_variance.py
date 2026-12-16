"""Decompose the population variance of each six-area cell-type cloud by animal."""
import argparse
from pathlib import Path

import numpy as np

GEOMETRY = "9e4e6bd141c9bea972e19e892b1f514aef13d9bb9ac0509437f370afaab417d7"
EPOCHS = {"VB": [5, 112], "VC": [5, 214], "joint10": [1, 14, 41]}


def components(x, animals):
    """Trace of the law of total covariance, with equal weight per neuron."""
    x = np.asarray(x, dtype=np.float64)
    animals = np.asarray(animals)
    if (x.ndim != 2 or len(x) == 0 or animals.shape != (len(x),)
            or not np.isfinite(x).all()):
        raise ValueError("Invalid cell features or animal membership")
    center = x.mean(axis=0)
    groups, index, sizes = np.unique(animals, return_inverse=True, return_counts=True)
    means = np.stack([x[index == i].mean(axis=0) for i in range(len(groups))])
    total = np.square(x - center).sum() / len(x)
    within = np.square(x - means[index]).sum() / len(x)
    between = np.average(np.square(means - center).sum(axis=1), weights=sizes)
    np.testing.assert_allclose(within + between, total, rtol=1e-11, atol=1e-11)
    return dict(neurons=len(x), animals=len(groups), singletons=int((sizes == 1).sum()),
                total=float(total), within_animal=float(within), between_animals=float(between))


def main():
    from threadpoolctl import threadpool_limits
    from scripts.compare_joint_cell_geometry import (COHORTS, TUNED, inputs, observations,
                                                      read_verified)
    from scripts.tune_inductive_joint import ALLEN, BASE, matched_index, read_csv
    from scripts.decode_scaling_logistic import table
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(exist_ok=True, parents=True)
    store = ArtifactStore(args.store.resolve())
    parents = [dict(kind="analyses", id=k) for k in (BASE, ALLEN, TUNED, GEOMETRY)]
    base, single, joint, previous = [store.read("analyses", p["id"], verify=False) for p in parents]
    entries = [e for e in previous["recipe"]["entries"] if e["epoch"] in EPOCHS[e["model"]]]
    for model, epochs in EPOCHS.items():
        if sorted(e["epoch"] for e in entries if e["model"] == model) != epochs:
            raise ValueError("Missing checkpoint")
    expected = read_csv(read_verified(store, GEOMETRY, previous, "within.csv"))
    lookup = {(r["dataset"], r["model"], int(r["epoch"]), r["split"], r["cell_type"]): r
              for r in expected if int(r["epoch"]) in EPOCHS[r["model"]]}
    if len(lookup) != 50:
        raise ValueError("Unexpected geometry inventory")
    joint_entries = [e for e in entries if e["model"] == "joint10"]
    recipe = dict(operation="six_area_animal_variance_v1", sources=parents, epochs=EPOCHS,
                  entries=entries, implementation=implementation_stamp(),
                  script=file_digest(Path(__file__)), reference=GEOMETRY,
                  weights="Equal per cell within dataset, split and class. Population variances.",
                  features="Raw 256-D optotagged unit means from the matched six-area cohorts.")
    write_json(output / "resolved.json", recipe)
    deps = parents + [dict(kind="collections", id=e["collection_id"]) for e in joint_entries]
    rows = []
    with store.build("analyses", recipe, "Within- and between-animal cell-type variance", deps) as (stage, aid):
        if stage is not None:
            with threadpool_limits(limits=1):
                for d in COHORTS:
                    data = inputs(store, base, single, joint, d)
                    first = next(e for e in joint_entries if e["epoch"] == 1)
                    ref = matched_index(ArtifactStore(store.root / first["source"]), first["collection_id"], d)
                    for e in entries:
                        model, epoch = e["model"], e["epoch"]
                        if model not in (d, "joint10"):
                            continue
                        x, _ = observations(store, (base, single, joint), data, e, d, ref)
                        for split, mask in (("pretrain", ~data["test"]), ("eval", data["test"])):
                            for cell in np.unique(data["labels"][mask]):
                                selected = mask & (data["labels"] == cell)
                                result = components(x[selected], data["animals"][selected])
                                target = lookup.pop((d, model, epoch, split, cell))
                                if result["neurons"] != int(target["neurons"]) or int(target["steps"]) != e["steps"]:
                                    raise ValueError("Cohort count or step mismatch")
                                np.testing.assert_allclose(result["total"], float(target["total_variance"]), rtol=1e-9)
                                rows.append(dict(dataset=d, model=model, epoch=epoch, steps=e["steps"],
                                                 split=split, cell_type=str(cell), **result))
            if lookup or len(rows) != 50:
                raise ValueError("Missing variance rows")
            table(stage / "components.csv", rows)
            write_json(stage / "index.json", dict(rows=len(rows), reference=GEOMETRY))
    store.read("analyses", aid, verify=True)
    for name in ("components.csv", "index.json"):
        (output / name).write_bytes((store.path("analyses", aid) / name).read_bytes())
    write_json(output / "eden-result.json", dict(artifactId=aid, resolvedConfig="output/resolved.json"))
    print("Verified", aid, flush=True)


if __name__ == "__main__":
    main()
