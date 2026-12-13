"""Fixed categorical region features for a matched ZEN reward control."""

from collections import Counter
import copy
import json
from pathlib import Path
import shutil

import h5py
import numpy as np

from .brain_region_decoding import beryl_gray_mapping
from .store import file_digest, implementation_stamp, write_json
from .zen_region_components import split_indices


def region_codes(rows, protocol, mapping, dimension):
    """Fit a training-only vocabulary; pool outside-gray and unseen regions."""
    splits = split_indices(rows, protocol)
    unknown = sorted({row["brain_region"] for row in rows} - mapping.keys())
    if unknown:
        raise ValueError(f"Unrecognized atlas acronyms: {unknown}")
    labels = [mapping[row["brain_region"]] for row in rows]
    classes = sorted({labels[i] for i in splits["train"] if labels[i] is not None})
    if not classes or len(classes) + 1 > dimension:
        raise ValueError("Region vocabulary must fit the nonempty fixed feature dimension")
    lookup = {label: i for i, label in enumerate(classes)}
    other_index = len(classes)
    indices = np.array([lookup.get(label, other_index) for label in labels])
    values = np.zeros((len(rows), dimension), dtype=np.float32)
    values[np.arange(len(rows)), indices] = 1.
    summary = dict(classes=classes, other_index=other_index, dimension=dimension,
                   active_dimensions=len(classes) + 1, splits={})
    for split, selected in splits.items():
        unseen = Counter(labels[i] for i in selected if labels[i] is not None and labels[i] not in lookup)
        summary["splits"][split] = dict(neurons=len(selected),
            outside_gray=sum(labels[i] is None for i in selected), unseen_regions=dict(sorted(unseen.items())),
            other_neurons=int(np.count_nonzero(indices[selected] == other_index)))
    return values, summary


def build_region_id_collection(store, baseline_results, atlas_directory):
    """Read only neuron metadata and sampling counts, never NuCLR feature arrays."""
    baseline, atlas = Path(baseline_results), Path(atlas_directory)
    embedding = json.loads((baseline / "embeddings.json").read_text())
    protocol = json.loads((baseline / "protocol.json").read_text())
    if protocol["dataset_id"] != "allen_visual_behavior" or protocol["task"] != "reward":
        raise ValueError("Expected a VB reward baseline")
    source_id = embedding["collection_id"]
    parent = store.read("collections", source_id)
    source = store.path("collections", source_id)
    index = json.loads((source / "index.json").read_text())
    rows, counts = [], []
    for session in index["sessions"]:
        shard = source / session["shard"]
        metadata = json.loads((shard / "units.json").read_text())
        windows = json.loads((shard / "windows.json").read_text())
        if (len(metadata) != session["units"] or not windows or len(windows) != session["windows"]
                or any(row["session_id"] != session["session_id"] or row["dataset_id"] != "allen_visual_behavior"
                       for row in metadata)):
            raise ValueError("Source metadata does not match the collection index")
        with h5py.File(shard / "embeddings.h5") as handle:
            observations = handle["observation_count"][:]
        if observations.shape != (len(metadata),) or not np.all(observations == len(windows)):
            raise ValueError("Source sampling counts differ from its extraction windows")
        rows.extend(metadata)
        counts.append(observations)
    if len({row["unit_uid"] for row in rows}) != len(rows):
        raise ValueError("Duplicate neuron identities in source collection")
    values, summary = region_codes(rows, protocol, beryl_gray_mapping(atlas), index["dimension"])
    recipe = dict(operation="zen_region_id_table_v1", sampling_reference_collection=source_id,
        sampling=copy.deepcopy(parent["recipe"]["sampling"]),
        representation="fixed_one_hot_region_id_zero_padded", normalization="none", nuclr_values_used=False,
        region_map="Beryl gray matter", classes=summary["classes"], other_index=summary["other_index"],
        dimension=index["dimension"], vocabulary_fit="all decoder training neurons; no support threshold",
        unknown_policy="Shared category for outside-gray regions and regions absent from training",
        fit_recordings=protocol["recording_ids"]["train"], fit_subjects=protocol["subjects"]["train"],
        observation_count="Copied sampling-reference counts for loader compatibility; no feature averaging",
        baseline_protocol_sha256=file_digest(baseline / "protocol.json"),
        atlas_files={name: file_digest(atlas / name) for name in ("allen_structure_tree.csv", "beryl.npy")},
        atlas_source=(atlas / "source.txt").read_text().strip(), implementation=implementation_stamp())
    with store.build("collections", recipe, "ZEN VB region-ID-only neuron features",
                     [dict(kind="collections", id=source_id)]) as (stage, collection_id):
        if stage is not None:
            offset = 0
            for session, observations in zip(index["sessions"], counts):
                src, dest = source / session["shard"], stage / session["shard"]
                dest.mkdir()
                end = offset + session["units"]
                for name in ("units.json", "windows.json"):
                    shutil.copyfile(src / name, dest / name)
                with h5py.File(dest / "embeddings.h5", "w") as handle:
                    handle.create_dataset("unit_mean", data=values[offset:end], compression="lzf")
                    handle.create_dataset("observation_count", data=observations)
                offset = end
            write_json(stage / "index.json", index)
            write_json(stage / "summary.json", summary)
            write_json(stage / "decoder_protocol.json", protocol)
    return dict(collection_id=collection_id, sampling_reference_collection=source_id, summary=summary)
