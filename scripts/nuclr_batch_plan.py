"""Dry-run packing within a single optimizer update. Each index is a whole view pair."""

from collections import Counter


def partition(sizes, micro, policy, budget=None):
    """Group indices without crossing update boundaries, including final partial updates."""
    if micro <= 0 or not sizes or min(sizes) < 0:
        raise ValueError("Expected nonnegative neuron counts and positive batch sizes")
    original = [list(range(i, min(i + micro, len(sizes)))) for i in range(0, len(sizes), micro)]
    if policy == "consecutive":
        return original
    order = sorted(range(len(sizes)), key=lambda i: -sizes[i])
    if policy == "balanced":
        # Largest pair first, always use the lightest remaining bin.
        groups = [[] for _ in original]
        loads = [0] * len(groups)
        for i in order:
            j = min((j for j, g in enumerate(groups) if len(g) < len(original[j])),
                    key=loads.__getitem__)
            groups[j].append(i)
            loads[j] += sizes[i]
        if max(loads) > max(sum(sizes[i] for i in g) for g in original):
            return original
    elif policy == "budget":
        # First fit decreasing. A single oversize pair must stay intact.
        if not budget or budget <= 0:
            raise ValueError("Specify positive retained-neuron budget")
        groups, loads = [], []
        for i in order:
            j = next((j for j, size in enumerate(loads) if size + sizes[i] <= budget), len(groups))
            if j == len(groups):
                groups.append([])
                loads.append(0)
            groups[j].append(i)
            loads[j] += sizes[i]
    else:
        raise ValueError(policy)
    assert sorted(i for g in groups for i in g) == list(range(len(sizes)))
    return [sorted(g) for g in groups]


SPLITS = {
    "vb": ("vb_pretrain_only", 88, 21, "train_nuclr_vb_pretrain_parcc_50k"),
    "vc": ("vc_pretrain_only", 42, 21, "train_nuclr_vc_pretrain_parcc_50k"),
    "ibl": ("ibl_pretrain_neural_qc", 391, 14, "train_nuclr_ibl_pretrain_qc_10m_parcc_50epochs"),
}


def load_data(name):
    from src.datasets.allen_multi import AllenMultiDataset
    from src.transforms.unit_dropout import UnitDropout

    split, expected, _, _ = SPLITS[name]
    ds = AllenMultiDataset(root="/home/jposchl/data/processed", regime="pretrain", split="train+val",
                           registry="configs/registries/allen_full_non_opto_ibl.json",
                           split_manifest=f"configs/splits/{split}.json", probe_qc="exclude_fail",
                           transform=UnitDropout(0.5))
    if len(ds.recording_ids) != expected:
        raise ValueError(f"{name} split mismatch")
    return ds


def sample_windows(ds, seed):
    import torch
    from torch_brain.samplers import RandomFixedWindowSampler

    sampler = RandomFixedWindowSampler(sampling_intervals=ds.get_sampling_intervals(),
                                       window_length=20.0, generator=torch.Generator().manual_seed(seed))
    return list(iter(sampler))


def summary(x):
    import numpy as np
    return dict(n=len(x), mean=float(np.mean(x)), sd=float(np.std(x)),
                p95=float(np.percentile(x, 95)), p99=float(np.percentile(x, 99)), peak=int(max(x)))


def simulate(name, output, seeds):
    import numpy as np
    from src.artifacts.lifecycle import atomic_json

    ds = load_data(name)
    micro = SPLITS[name][2]
    units = {rid: len(desc["rows"]) for rid, (_, _, desc) in ds._recordings.items()}
    atomic_json(output / f"{name}-inputs.json", dict(sources=ds.provenance, populations=units))
    report = dict(micro=micro, sessions=len(units), max_population=max(units.values()), seeds=[])
    for seed in seeds:
        windows = sample_windows(ds, seed)
        used = len(windows) // micro * micro
        ns = np.array([units[x.recording_id] for x in windows[:used]])
        # Count-only simulation of the independent integer unit-retention rule.
        a, b = np.random.default_rng(seed).integers(ns // 2, ns + 1, size=(2, used))
        counts = np.where((a >= 2) & (b >= 2), a + b, 0).tolist()
        if "budget" not in report:
            report["budget"] = round(float(np.mean(counts)) * micro)
        row = dict(seed=seed, sampled=len(windows), used=used, usable=sum(n > 0 for n in counts),
                   total=sum(counts), updates=(used+83)//84, policies={})
        for policy in ("consecutive", "balanced", "budget"):
            loads, maxima, group_sizes = [], [], Counter()
            for i in range(0, used, 84):
                sizes = counts[i:i+84]
                plan = partition(sizes, micro, policy, report["budget"])
                cost = [sum(sizes[j] for j in g) for g in plan]
                loads.extend(cost)
                maxima.append(max(cost))
                group_sizes.update(map(len, plan))
            if sum(loads) != sum(counts):
                raise AssertionError("Lost workload")
            row["policies"][policy] = dict(passes=summary(loads), update_max=summary(maxima),
                                            group_sizes=dict(group_sizes))
        report["seeds"].append(row)
        atomic_json(output / f"{name}-simulation.json", report)
        print(name, seed, used, {key: r["passes"]["peak"] for key, r in row["policies"].items()}, flush=True)
    return report


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    import torch
    from src.artifacts.lifecycle import atomic_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--datasets", choices=SPLITS, nargs="+", default=list(SPLITS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(1)
    results = {}
    for dataset in args.datasets:
        results[dataset] = simulate(dataset, args.output, args.seeds)
    atomic_json(args.output / "simulation.json", results)
