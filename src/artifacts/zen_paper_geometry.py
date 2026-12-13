"""Matched-neuron geometry of paper ZEN caches and our VB encoder epochs."""

import csv
import json
from pathlib import Path

import numpy as np

from .encoder_similarity import center_groups
from .store import ArtifactStore


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_matched(config):
    import torch
    from src.decoding.vb_protocol import recording_splits
    from src.models.unit_encoders.emb_table import EmbTable

    splits, _ = recording_splits()
    expected_sessions = {"pretrain": set(splits["train"] + splits["val"]), "eval": set(splits["test"])}
    matrices, identifiers, inputs, coverage, metadata = {}, {}, [], [], {}
    for source in config["paper"]:
        path, name = Path(source["path"]), source["name"]
        data = torch.load(path, map_location="cpu", weights_only=False)
        inputs.append(path)
        metadata[name] = data["meta"]
        if any(data["meta"][key] != value for key, value in
               (("guard", 20.0), ("window_length", 20.0), ("step", 10.0))):
            raise ValueError("Paper extraction metadata differs from the expected protocol")
        matrices[name] = {}
        for split, prefix in (("pretrain", "train"), ("eval", "eval")):
            ids = [str(x) for x in data[f"{prefix}_uids"]]
            if len(set(ids)) != len(ids):
                raise ValueError("Duplicate paper neuron IDs")
            if split not in identifiers:
                identifiers[split] = ids
            if set(ids) != set(identifiers[split]):
                raise ValueError("Paper seeds have different neuron populations")
            if {uid.split("/")[0] for uid in ids} != expected_sessions[split]:
                raise ValueError("Paper recording splits differ from our reference")
            order = {uid: i for i, uid in enumerate(ids)}
            values = data[f"{prefix}_embs"].numpy()[[order[u] for u in identifiers[split]]]
            matrices[name][split] = np.asarray(values, dtype=np.float64)
    if set(identifiers["pretrain"]) & set(identifiers["eval"]):
        raise ValueError("Pretrain and eval neurons overlap")
    store = ArtifactStore(config["store"])
    reference_protocol = None
    for source in config["ours"]:
        name, cid = source["name"], source["collection_id"]
        manifest = store.read("collections", cid, verify=True)
        inputs.append(store.path("collections", cid) / "manifest.json")
        protocol = dict(manifest["recipe"]["sampling"]["protocol"])
        protocol.pop("checkpoint_id")
        protocol.pop("encoder_train_step")
        if reference_protocol is None:
            reference_protocol = protocol
        elif reference_protocol != protocol:
            raise ValueError("Our epoch collections use different sampling domains")
        ids, values, _ = EmbTable._load_collection(config["store"], cid, "allen_visual_behavior")
        if len(ids) != len(set(ids)) or set(ids) != set(identifiers["pretrain"] + identifiers["eval"]):
            raise ValueError("Paper and current collection neuron populations differ")
        positions = {uid: i for i, uid in enumerate(ids)}
        matrices[name] = {split: values[[positions[u] for u in selected]].numpy().astype(np.float64)
                          for split, selected in identifiers.items()}
    names = [s["name"] for s in config["ours"] + config["paper"]]
    for name in names:
        for split, values in matrices[name].items():
            if values.shape != (len(identifiers[split]), 256) or not np.isfinite(values).all():
                raise ValueError(f"Invalid embedding matrix: {name}/{split}")
            if (np.linalg.norm(values, axis=1) == 0).any():
                raise ValueError(f"Zero embedding rows: {name}/{split}")
            coverage.append(dict(model=name, split=split, neurons=len(values), dimension=values.shape[1],
                sessions=len(expected_sessions[split]), missing_neurons=0, nonfinite_values=0))
    return matrices, identifiers, names, coverage, metadata, reference_protocol, inputs


def cutoff_comparison(config, protocol):
    from src.decoding.vb_protocol import reward_metadata

    rows = []
    for record in protocol["sessions"]:
        if record["decoder_split"] != "test":
            continue
        path = Path(config["data_directory"]) / f"{record['session_id']}.h5"
        old = reward_metadata(path, "test", reward_protocol="change_aligned")
        old_cutoff = float(old["starts"][0]) - 20.0
        rows.append(dict(session=record["session_id"], current_zen_source_cutoff=old_cutoff,
            our_filtered_reward_cutoff=record["cutoff"],
            difference_seconds=old_cutoff-record["cutoff"],
            verified_paper_cache_timestamp=False))
    return rows


def geometry(matrices, identifiers, names, repeats):
    pairs, statistics = [], []
    rng = np.random.default_rng(42)
    for split in ("pretrain", "eval"):
        sessions = np.array([uid.split("/")[0] for uid in identifiers[split]])
        groups = [np.flatnonzero(sessions == sid) for sid in np.unique(sessions)]
        shuffled_orders = []
        for _ in range(repeats):
            order = np.arange(len(sessions))
            for indices in groups:
                order[indices] = rng.permutation(indices)
            shuffled_orders.append(order)
        for adjustment in ("global", "within_recording", "unit_normalized"):
            centered, denominators = {}, {}
            for name in names:
                values = matrices[name][split]
                if adjustment == "within_recording":
                    values = center_groups(values, sessions)
                elif adjustment == "unit_normalized":
                    values = values / np.linalg.norm(values, axis=1, keepdims=True)
                values = values - values.mean(axis=0)
                centered[name] = values
                covariance = values.T @ values
                denominators[name] = np.linalg.norm(covariance)
                if denominators[name] <= np.finfo(float).tiny:
                    raise ValueError("Constant representation")
                if adjustment == "global":
                    raw = matrices[name][split]
                    norms = np.linalg.norm(raw, axis=1)
                    within = center_groups(raw, sessions)
                    statistics.append(dict(model=name, split=split, neurons=len(values),
                        median_norm=float(np.median(norms)), q25_norm=float(np.quantile(norms,.25)),
                        q75_norm=float(np.quantile(norms,.75)),
                        covariance_participation_ratio=float(np.trace(covariance)**2 / np.sum(covariance**2)),
                        recording_mean_variance_fraction=float(1-np.sum(within**2)/np.sum(values**2))))
            for i, name in enumerate(names):
                # Check the self-similarity normalization explicitly.
                auto = np.sum((centered[name].T @ centered[name])**2) / denominators[name]**2
                if not np.isclose(auto, 1, atol=1e-10):
                    raise ValueError("Incorrect CKA normalization")
                for other in names[i+1:]:
                    x, y = centered[name], centered[other]
                    denominator = denominators[name] * denominators[other]
                    score = float(np.sum((x.T @ y)**2)/denominator)
                    if not 0 <= score <= 1+1e-10:
                        raise ValueError("CKA outside its expected range")
                    # Paper comparisons include neuron-ID shuffles within each recording.
                    controls = [float(np.sum((x.T @ y[order])**2)/denominator)
                                for order in shuffled_orders] if other.startswith("Paper") else []
                    pairs.append(dict(split=split, adjustment=adjustment, model_a=name, model_b=other,
                        neurons=len(x), cka=score, shuffle_repeats=len(controls),
                        shuffle_mean=float(np.mean(controls)) if controls else "",
                        shuffle_min=float(min(controls)) if controls else "",
                        shuffle_max=float(max(controls)) if controls else ""))
            print(f"Completed {split}: {adjustment}", flush=True)
    return pairs, statistics


def plot_geometry(output, pairs, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for adjustment, title in (("global", "Matched-neuron embedding geometry"),
                              ("within_recording", "Embedding geometry after removing recording means")):
        fig, axes = plt.subplots(1, 2, figsize=(15, 7), layout="constrained")
        fig.suptitle(title, fontsize=17, weight="bold")
        for ax, split, label in zip(axes, ("pretrain", "eval"), ("Pretrain · 60,361 neurons", "Held-out eval · 12,009 neurons")):
            matrix = np.eye(len(names))
            for row in pairs:
                if row["split"] == split and row["adjustment"] == adjustment:
                    i, j = names.index(row["model_a"]), names.index(row["model_b"])
                    matrix[i,j] = matrix[j,i] = row["cka"]
            display = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
            for i in range(len(names)):
                for j in range(len(names)):
                    ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center",
                            color="white" if matrix[i,j]>.65 else "#172233", fontsize=9)
            ax.set(xticks=range(len(names)), yticks=range(len(names)), xticklabels=names,
                   yticklabels=names, title=label)
            ax.tick_params(axis="both", length=0)
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
            ax.axhline(4.5, color="#868E98", linewidth=1.2)
            ax.axvline(4.5, color="#868E98", linewidth=1.2)
        fig.colorbar(display, ax=axes, label="Linear CKA", shrink=.7)
        fig.savefig(output / f"cka_{adjustment}.png", dpi=180, facecolor="white")
        plt.close(fig)


def compare(config):
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=False)
    matrices, ids, names, coverage, metadata, protocol, inputs = load_matched(config)
    print("Exact neuron identities and splits match across all eight representations", flush=True)
    cutoffs = cutoff_comparison(config, protocol)
    pairs, statistics = geometry(matrices, ids, names, config["shuffle_repeats"])
    write_csv(output / "neuron_coverage.csv", coverage)
    write_csv(output / "geometry.csv", pairs)
    write_csv(output / "embedding_statistics.csv", statistics)
    write_csv(output / "held_out_cutoff_comparison.csv", cutoffs)
    plot_geometry(output, pairs, names)
    return dict(output=str(output), inputs=inputs, paper_metadata=metadata,
                max_cutoff_difference=max(abs(r["difference_seconds"]) for r in cutoffs))
