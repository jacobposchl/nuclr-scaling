"""Training-animal region readout and complementary ZEN embedding collections."""

import copy
import csv
import json
from pathlib import Path
import shutil

import h5py
import numpy as np
from sklearn.metrics import balanced_accuracy_score

from .brain_region_decoding import beryl_gray_mapping, region_cohorts
from .collections import load_unit_means
from .region_probe_directions import fit_region_readout
from .store import file_digest, implementation_stamp, write_json


def split_indices(rows, protocol):
    """Require exactly the baseline neurons' recording and animal partitions."""
    indices, seen_recordings, seen_animals = {}, set(), set()
    for split in ("train", "val", "test"):
        recordings = set(protocol["recording_ids"][split])
        selected = np.array([i for i, row in enumerate(rows) if row["session_id"] in recordings])
        if not len(selected) or {rows[i]["session_id"] for i in selected} != recordings:
            raise ValueError(f"Incomplete {split} recording coverage")
        animals = {rows[i]["subject_id"] for i in selected}
        if animals != set(protocol["subjects"][split]):
            raise ValueError(f"Animal metadata differs for {split}")
        if seen_recordings & recordings or seen_animals & animals:
            raise ValueError("Recording or animal leakage between decoder splits")
        seen_recordings.update(recordings)
        seen_animals.update(animals)
        indices[split] = selected
    if sum(map(len, indices.values())) != len(rows):
        raise ValueError("Collection has neurons outside the decoder splits")
    return indices


def fit_components(values, rows, protocol, mapping, min_neurons=50, min_animals=5):
    """Fit supported region contrasts and centering exclusively on training animals."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or len(values) != len(rows) or not np.isfinite(values).all():
        raise ValueError("Expected finite embeddings aligned with metadata")
    splits = split_indices(rows, protocol)
    training_rows = [rows[i] for i in splits["train"]]
    cohorts, coverage = region_cohorts(training_rows, mapping, min_neurons, min_animals)
    if set(cohorts) != {"allen_visual_behavior"}:
        raise ValueError("Expected only Allen Visual Behavior neurons")
    selected = splits["train"][cohorts["allen_visual_behavior"]]
    labels = np.array([mapping[rows[i]["brain_region"]] for i in selected])
    classes = np.unique(labels)
    model = fit_region_readout(values[selected], labels, classes)
    contrasts = model.coef_ if len(model.coef_) == 1 else model.coef_ - model.coef_.mean(axis=0)
    _, singular, vectors = np.linalg.svd(contrasts, full_matrices=True)
    rank = int(np.count_nonzero(singular > singular[0] * max(contrasts.shape) * np.finfo(float).eps))
    if not 0 < rank < values.shape[1]:
        raise ValueError("Region readout needs a nonempty, proper subspace")
    mean = values[splits["train"]].mean(axis=0)
    return dict(mean=mean, region_basis=vectors[:rank].T, residual_basis=vectors[rank:].T,
                model=model, classes=classes, contrasts=contrasts, selected=selected,
                splits=splits, coverage=coverage)


def project_components(values, fitted):
    """Keep the original dimension and training mean, without norm rescaling."""
    centered = np.asarray(values, dtype=np.float64) - fitted["mean"]
    region = centered @ fitted["region_basis"] @ fitted["region_basis"].T
    return {"region": fitted["mean"] + region,
            "residual": fitted["mean"] + centered - region}


def audit_components(values, rows, mapping, fitted, components):
    mean, contrasts = fitted["mean"], fitted["contrasts"]
    centered = values - mean
    score_scale = max(float(np.max(np.abs(centered @ contrasts.T))), 1.)
    removed = (components["residual"] - mean) @ contrasts.T
    score_error = float(np.max(np.abs(removed)) / score_scale)
    reconstruction_error = float(np.max(np.abs(components["region"] + components["residual"] - mean - values)))
    # Check the actual float32 payload that the decoder will consume as well.
    cast_error = float(np.max(np.abs((components["residual"].astype(np.float32) - mean) @ contrasts.T)) / score_scale)
    if score_error > 1e-10 or reconstruction_error > 1e-10 or cast_error > 1e-5:
        raise ValueError("Projection failed score-removal or reconstruction checks")
    summary = dict(region_rank=fitted["region_basis"].shape[1],
        residual_rank=fitted["residual_basis"].shape[1], output_dimensions=values.shape[1],
        region_classes=fitted["classes"].tolist(), fit_neurons=len(fitted["selected"]),
        fit_animals=len({rows[i]["subject_id"] for i in fitted["selected"]}),
        reconstruction_max_error=reconstruction_error, relative_score_error=score_error,
        float32_relative_score_error=cast_error, splits={},
        interpretation="Residual removes fitted class-score contrasts, not all region information")
    for split, indices in fitted["splits"].items():
        original_variance = np.var(values[indices], axis=0).sum()
        summary["splits"][split] = dict(neurons=len(indices),
            animals=len({rows[i]["subject_id"] for i in indices}),
            variance_fraction={name: float(np.var(array[indices], axis=0).sum() / original_variance)
                               for name, array in components.items()})
    selected = fitted["selected"]
    training_labels = np.array([mapping[rows[i]["brain_region"]] for i in selected])
    metrics = []
    features = {"full": values, "region": centered @ fitted["region_basis"],
                "residual": centered @ fitted["residual_basis"]}
    for name, features_for_probe in features.items():
        model = (fitted["model"] if name == "full" else
                 fit_region_readout(features_for_probe[selected], training_labels, fitted["classes"]))
        for split, indices in fitted["splits"].items():
            valid = np.array([i for i in indices if rows[i]["firing_rate_hz"] > 0
                              and mapping.get(rows[i]["brain_region"]) in fitted["classes"]], dtype=int)
            if not len(valid):
                raise ValueError(f"No supported region labels in {split}")
            labels = np.array([mapping[rows[i]["brain_region"]] for i in valid])
            predicted = model.predict(features_for_probe[valid])
            metrics.append(dict(component=name, split=split, neurons=len(valid),
                regions_present=len(set(labels)), fitted_regions=len(fitted["classes"]),
                balanced_accuracy=float(balanced_accuracy_score(labels, predicted))))
    return summary, metrics


def derive_component(store, source_id, projection_id, component, values, rows):
    parent = store.read("collections", source_id)
    source = store.path("collections", source_id)
    index = json.loads((source / "index.json").read_text())
    recipe = copy.deepcopy(parent["recipe"])
    recipe.update(operation="zen_region_component_v1", parent_collection=source_id,
        projection_analysis=projection_id, component=component,
        representation="mean_preserving_orthogonal_projection_of_unit_means",
        implementation=implementation_stamp())
    parents = [dict(kind="collections", id=source_id), dict(kind="analyses", id=projection_id)]
    with store.build("collections", recipe, f"ZEN VB E20 {component} embeddings", parents) as (stage, artifact_id):
        if stage is None:
            return artifact_id
        offset = 0
        for session in index["sessions"]:
            src, dest = source / session["shard"], stage / session["shard"]
            metadata = json.loads((src / "units.json").read_text())
            end = offset + len(metadata)
            if [row["unit_uid"] for row in metadata] != [row["unit_uid"] for row in rows[offset:end]]:
                raise ValueError("Projected neuron order differs from source")
            dest.mkdir()
            for name in ("units.json", "windows.json"):
                shutil.copyfile(src / name, dest / name)
            with h5py.File(src / "embeddings.h5") as original, h5py.File(dest / "embeddings.h5", "w") as target:
                if set(original) != {"unit_mean", "observation_count"}:
                    raise ValueError("Expected a unit-mean-only source collection")
                projected = values[offset:end].astype(np.float32)
                if projected.shape != original["unit_mean"].shape or not np.isfinite(projected).all():
                    raise ValueError("Invalid projected payload")
                target.create_dataset("unit_mean", data=projected)
                original.copy("observation_count", target)
            offset = end
        if offset != len(values):
            raise ValueError("Unwritten projected neurons")
        shutil.copyfile(source / "index.json", stage / "index.json")
    return artifact_id


def build_components(store, baseline_results, atlas_directory, min_neurons=50, min_animals=5):
    baseline_results, atlas = Path(baseline_results), Path(atlas_directory)
    embedding = json.loads((baseline_results / "embeddings.json").read_text())
    protocol = json.loads((baseline_results / "protocol.json").read_text())
    source_id = embedding["collection_id"]
    if protocol["dataset_id"] != "allen_visual_behavior" or protocol["task"] != "reward":
        raise ValueError("Expected the VB reward baseline")
    values, rows = load_unit_means(store, [source_id])
    mapping = beryl_gray_mapping(atlas)
    fitted = fit_components(values, rows, protocol, mapping, min_neurons, min_animals)
    components = project_components(values, fitted)
    summary, metrics = audit_components(values, rows, mapping, fitted, components)
    recipe = dict(operation="zen_training_animal_region_projection_v1", source_collection=source_id,
        baseline_protocol_sha256=file_digest(baseline_results / "protocol.json"),
        atlas_files={name: file_digest(atlas / name) for name in ("allen_structure_tree.csv", "beryl.npy")},
        atlas_source=(atlas / "source.txt").read_text().strip(),
        labels="Beryl gray matter; positive firing rate", min_training_neurons=min_neurons,
        min_training_animals=min_animals, fit="LDA automatic shrinkage; equal class priors; train animals only",
        projection="SVD of class-score contrasts; orthogonal complement; preserve training mean; no rescaling",
        mean_fit="all decoder training neurons", probe_audit="fresh LDA in intrinsic coordinates; train fit only",
        implementation=implementation_stamp())
    with store.build("analyses", recipe, "ZEN E20 region projection", [dict(kind="collections", id=source_id)]) as (stage, analysis_id):
        if stage is not None:
            np.savez(stage / "projection.npz", mean=fitted["mean"], region_basis=fitted["region_basis"],
                     residual_basis=fitted["residual_basis"], classes=fitted["classes"],
                     coefficient=fitted["model"].coef_, intercept=fitted["model"].intercept_)
            write_json(stage / "summary.json", summary)
            write_json(stage / "decoder_protocol.json", protocol)
            for name, records in (("region_probes.csv", metrics), ("training_region_coverage.csv", fitted["coverage"]),
                                  ("fit_neurons.csv", [{key: rows[i][key] for key in
                                    ("unit_uid", "session_id", "subject_id", "brain_region")} for i in fitted["selected"]])):
                with (stage / name).open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                    writer.writeheader()
                    writer.writerows(records)
    collections = {name: derive_component(store, source_id, analysis_id, name, array, rows)
                   for name, array in components.items()}
    return dict(source_collection=source_id, projection_analysis=analysis_id, collections=collections,
                summary=summary, region_probes=metrics)
