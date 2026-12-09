"""Build a coordinate-only artifact from registered, read-only source metadata."""

from collections import Counter
import csv
from dataclasses import fields
import importlib.metadata
import json
from pathlib import Path
from .lifecycle import resolve_path

import h5py
import numpy as np

from src.artifacts.store import ArtifactStore, digest, file_digest, write_json
from src.datasets.allen_sessions import AllenRegistry
from src.datasets.ccf_coordinates import (
    ALLEN_FIELDS, CONVENTION, DEFAULT_POLICY, CoordinateRows, ccf_to_ibl,
    read_strings, standardize,
)


def metadata_digest(rows):
    import hashlib
    result = {}
    for field in fields(rows):
        value = getattr(rows, field.name)
        result[field.name] = (value.tolist() if value.dtype.kind in "US"
                              else {"shape": value.shape, "dtype": str(value.dtype),
                                    "sha256": hashlib.sha256(value.tobytes()).hexdigest()})
    return digest(result)


def read_vc_metadata(path):
    path = resolve_path(path)
    provenance = json.loads(path.with_name("source.json").read_text())
    if file_digest(path) != provenance["sha256"]:
        raise ValueError("Visual Coding metadata checksum differs from source.json")
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    by_id = {row["unit_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate Visual Coding metadata unit IDs")
    return by_id, provenance


def read_session(path, dataset, vc):
    """Read only unit metadata. VC joins verify session, probe and channel."""
    with h5py.File(path, "r") as handle:
        units = handle["units"]
        ids = read_strings(units["id"])
        if dataset == "allen_visual_behavior":
            raw = np.column_stack([units[key][:] for key in ALLEN_FIELDS])
            return standardize(ids, raw, source="allen")
        if dataset == "allen_visual_coding":
            raw, matched = np.full((len(ids), 3), np.nan), np.zeros(len(ids), bool)
            for i, uid in enumerate(ids):
                probe, channel, unit_id = uid.split("/")
                row = vc.get(unit_id)
                if row is None:
                    continue
                if (row["session_id"] != path.stem or row["probe_id"] != probe
                        or int(row["probe_channel_number"]) != int(channel)):
                    raise ValueError(f"Visual Coding metadata identity mismatch: {path.stem}/{uid}")
                matched[i] = True
                raw[i] = [float(row[key]) if row[key].strip() else np.nan for key in ALLEN_FIELDS]
            return standardize(ids, raw, source="allen", matched=matched)
        if dataset == "ibl_brain_wide_bench_2026":
            raw = units["location"][:]
            separate = np.column_stack([units[key][:] for key in ("x", "y", "z")])
            if not np.array_equal(raw, separate, equal_nan=True):
                raise ValueError(f"IBL location and x/y/z disagree: {path}")
            return standardize(ids, raw, source="ibl",
                               alignment_quality=read_strings(units["qc_neural_alignment"]),
                               neural_quality=read_strings(units["qc_neural"]))
        raise ValueError(f"Unsupported coordinate dataset: {dataset}")


def counts(rows, mask=None):
    if mask is not None:
        rows = rows.select(mask)
    usable = rows.usable()
    return {"neurons": len(rows.unit_ids), "available": int(rows.available.sum()),
            "usable": int(usable.sum()), "masked": int((~usable).sum()),
            "available_outside_bounds": int((rows.available & ~rows.in_bounds).sum()),
            "alignment_fail": int((rows.alignment_quality == "FAIL").sum()),
            "alignment_warning": int((rows.alignment_quality == "WARNING").sum()),
            "alignment_not_reported": int((rows.alignment_quality == "NOT_REPORTED").sum()),
            "usable_excluding_warnings": int(rows.usable(include_warnings=False).sum())}


def build_coordinates(registry_path, vc_metadata_path, *, artifact_root="artifacts", protocol_path=None):
    registry_path = resolve_path(registry_path, root=artifact_root).resolve()
    registry = AllenRegistry(registry_path)
    vc, vc_provenance = ({}, None)
    if "allen_visual_coding" in registry.config["datasets"]:
        vc, vc_provenance = read_vc_metadata(resolve_path(vc_metadata_path, root=artifact_root))
    records, tables, summaries, by_split = [], {}, {}, {}
    split_by_rid = {}
    if protocol_path is not None:
        protocol = json.loads(resolve_path(protocol_path, root=artifact_root).read_text())
        for split, recordings in protocol["recording_ids"].items():
            for recording in recordings:
                if recording in split_by_rid:
                    raise ValueError(f"Duplicate protocol recording: {recording}")
                split_by_rid[recording] = split
    seen_protocol = set()
    max_roundtrip_error = 0.0
    for dataset in sorted(registry.config["datasets"]):
        total, retained, reasons = Counter(), Counter(), Counter()
        minimum, maximum = np.full(3, np.inf), np.full(3, -np.inf)
        sessions = registry.sessions(dataset)
        if not sessions:
            raise ValueError(f"No sessions for registered dataset: {dataset}")
        for session in sessions:
            path = registry.path(dataset, session)
            before = path.stat()
            rows = read_session(path, dataset, vc)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RuntimeError(f"Source changed during metadata read: {path}")
            if dataset == "ibl_brain_wide_bench_2026":
                finite = np.isfinite(rows.raw_coordinates).all(axis=1)
                if finite.any():
                    error = np.max(np.abs(ccf_to_ibl(rows.ccf_apdvml_um[finite])
                                          - rows.raw_coordinates[finite]))
                    max_roundtrip_error = max(max_roundtrip_error, float(error))
                    if error > 1e-12:
                        raise ValueError(f"Coordinate round trip failed: {path}")
                if session in split_by_rid:
                    seen_protocol.add(session)
                    split = split_by_rid[session]
                    by_split.setdefault(split, Counter()).update(
                        counts(rows, rows.neural_quality != "FAIL"))
                    by_split[split]["recordings"] += 1
            tables[(dataset, session)] = rows
            total.update(counts(rows))
            retained.update(counts(rows, rows.neural_quality != "FAIL"))
            reasons.update(rows.reason.tolist())
            if rows.available.any():
                minimum = np.minimum(minimum, rows.ccf_apdvml_um[rows.available].min(axis=0))
                maximum = np.maximum(maximum, rows.ccf_apdvml_um[rows.available].max(axis=0))
            records.append({"dataset": dataset, "recording": session, "source": str(path),
                            "source_size": before.st_size, "source_mtime_ns": before.st_mtime_ns,
                            "metadata_sha256": metadata_digest(rows),
                            "raw_convention": "IBL ML/AP/DV meters relative to bregma"
                            if dataset == "ibl_brain_wide_bench_2026" else "Allen CCF AP/DV/ML micrometers"})
        summaries[dataset] = {"sessions": len(sessions), "all_neurons": dict(total),
                              "neural_qc_retained": dict(retained), "coordinate_reasons": dict(reasons),
                              "available_minimum_apdvml_um": minimum.tolist() if total["available"] else None,
                              "available_maximum_apdvml_um": maximum.tolist() if total["available"] else None}
        print(dataset, json.dumps(summaries[dataset]["all_neurons"]), flush=True)
    if seen_protocol != set(split_by_rid):
        raise ValueError(f"Protocol recordings absent from IBL registry: {set(split_by_rid) - seen_protocol}")
    from src.datasets import ccf_coordinates
    recipe = {"analysis": "shared_ccf_coordinates", "schema_version": 1,
              "convention": CONVENTION, "default_policy": DEFAULT_POLICY,
              "registry_sha256": file_digest(registry_path), "sources": records,
              "visual_coding_metadata": vc_provenance,
              "protocol_sha256": file_digest(protocol_path) if protocol_path else None,
              "implementation_sha256": {"builder": file_digest(__file__),
                                        "coordinates": file_digest(ccf_coordinates.__file__)},
              "libraries": {name: importlib.metadata.version(name) for name in ("numpy", "h5py")}}
    summary = {"convention": CONVENTION, "default_policy": DEFAULT_POLICY,
               "datasets": summaries, "zen_neural_qc_retained": by_split,
               "maximum_ibl_roundtrip_error_m": max_roundtrip_error,
               "limitations": "Bounding-box validation does not establish tissue membership or registration accuracy. "
               "Allen alignment quality is not reported in these sources. No neurons are removed from this artifact."}
    store = ArtifactStore(artifact_root)
    with store.build("analyses", recipe, label="Shared Allen CCF neuron coordinates v1") as (stage, artifact_id):
        if stage is not None:
            with h5py.File(stage / "coordinates.h5", "w") as handle:
                handle.attrs["convention"] = json.dumps(CONVENTION)
                for (dataset, session), rows in tables.items():
                    group = handle.create_group(f"{dataset}/{session}")
                    for field in fields(CoordinateRows):
                        value = getattr(rows, field.name)
                        if value.dtype.kind in "US":
                            group.create_dataset(field.name, data=value.astype(object),
                                                 dtype=h5py.string_dtype(), compression="gzip")
                        else:
                            group.create_dataset(field.name, data=value, compression="gzip")
            write_json(stage / "summary.json", summary)
            write_json(stage / "registry.json", registry.config)
            if protocol_path:
                write_json(stage / "decoder_protocol.json", protocol)
    # Verify publication and ID-based lookup for every session in reordered neuron order.
    from src.datasets.ccf_coordinates import CoordinateStore
    with CoordinateStore(store.path("analyses", artifact_id)) as coordinates:
        for (dataset, session), expected in tables.items():
            actual = coordinates.lookup(dataset, session, expected.unit_ids[::-1])
            for field in fields(CoordinateRows):
                left, right = getattr(actual, field.name), getattr(expected, field.name)[::-1]
                equal = np.array_equal(left, right, equal_nan=True) if left.dtype.kind == "f" else np.array_equal(left, right)
                if not equal:
                    raise ValueError(f"Artifact lookup differs from source metadata: {dataset}/{session}/{field.name}")
    return store.path("analyses", artifact_id)
