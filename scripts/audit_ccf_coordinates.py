"""Audit small per-neuron anatomical metadata; never read spikes or waveforms."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts.lifecycle import resolve_path
from src.datasets.allen_sessions import AllenRegistry


ROOT = Path(__file__).resolve().parents[1]
ALLEN_FIELDS = ("anterior_posterior_ccf_coordinate", "dorsal_ventral_ccf_coordinate",
                "left_right_ccf_coordinate")


def strings(dataset):
    values = dataset.asstr()[:] if h5py.check_string_dtype(dataset.dtype) else dataset[:]
    return np.asarray(values, dtype=str)


def count_coords(xyz, mask):
    finite = np.isfinite(xyz).all(axis=1)
    zero = finite & (xyz == 0).all(axis=1)
    return dict(units=int(mask.sum()), finite_triplets=int((mask & finite).sum()),
                nonfinite_triplets=int((mask & ~finite).sum()),
                finite_nonzero_triplets=int((mask & finite & ~zero).sum()),
                all_zero_triplets=int((mask & zero).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "artifacts/.working/analysis/ccf-coordinate-audit-20261130")
    args = parser.parse_args()
    registry_path = ROOT / "configs/registries/parcc_allen_full_non_opto_ibl.json"
    registry = AllenRegistry(registry_path)
    vc_path = ROOT / "artifacts/.working/cache/allen_vc_cell_types/allen_vc_2019.csv"
    vc_digest = hashlib.sha256(vc_path.read_bytes()).hexdigest()
    assert vc_digest == json.loads((vc_path.parent / "source.json").read_text())["sha256"]
    with vc_path.open() as handle:
        vc_rows = list(csv.DictReader(handle))
    vc = {r["unit_id"]: r for r in vc_rows}
    assert len(vc) == len(vc_rows), "Duplicate Allen unit IDs"
    protocol_path = ROOT / "runs/zen-ibl/nuclr-ibl-e10-reward-full-20261126/reward/results/xxq1w39m/protocol.json"
    protocol = json.loads(resolve_path(protocol_path, root=ROOT / "artifacts").read_text())
    split_by_rid = {rid: split for split, ids in protocol["recording_ids"].items() for rid in ids}
    summaries, session_rows, missing_rows = {}, [], []
    for dataset, spec in registry.config["datasets"].items():
        base = registry.directory(dataset)
        files = [registry.path(dataset, sid) for sid in registry.sessions(dataset)]
        totals, schemas, missing_regions, qc_counts, split_counts = Counter(), Counter(), Counter(), Counter(), {}
        zero_regions, negative_regions = Counter(), Counter()
        minimum, maximum = np.full(3, np.inf), np.full(3, -np.inf)
        for path in files:
            with h5py.File(path, "r") as handle:
                units = handle["units"]
                ids = strings(units["id"])
                n = len(ids)
                assert len(set(ids)) == n
                regions = strings(units[spec["region_key"]])
                schemas["|".join(sorted(units.keys()))] += 1
                matched = np.ones(n, dtype=bool)
                if dataset == "allen_visual_coding":
                    xyz = np.full((n, 3), np.nan)
                    for i, uid in enumerate(ids):
                        probe, channel, original_id = uid.split("/")
                        row = vc.get(original_id)
                        matched[i] = row is not None
                        if row is None:
                            continue
                        assert row["session_id"] == path.stem, (path.stem, uid, "session mismatch")
                        assert row["probe_id"] == probe, (path.stem, uid, "probe mismatch")
                        assert int(row["probe_channel_number"]) == int(channel), (path.stem, uid, "channel mismatch")
                        xyz[i] = [float(row[key]) if row[key] else np.nan for key in ALLEN_FIELDS]
                elif dataset == "allen_visual_behavior":
                    xyz = np.column_stack([units[key][:] for key in ALLEN_FIELDS])
                else:
                    xyz = units["location"][:]
                    separate = np.column_stack([units[key][:] for key in ("x", "y", "z")])
                    assert np.array_equal(xyz, separate, equal_nan=True), path
                    for key in ("qc_neural", "qc_neural_alignment"):
                        qc_counts.update({key + ":" + label: count
                                          for label, count in Counter(strings(units[key])).items()})
                assert xyz.shape == (n, 3)
                finite = np.isfinite(xyz).all(axis=1)
                zero = finite & (xyz == 0).all(axis=1)
                negative = finite & (xyz < 0).any(axis=1)
                counts = count_coords(xyz, np.ones(n, dtype=bool))
                counts.update(unmatched_metadata=int((~matched).sum()),
                              negative_coordinate_triplets=int(negative.sum()))
                totals.update(counts)
                totals["sessions"] += 1
                totals["sessions_with_nonfinite"] += int((~finite).any())
                if finite.any():
                    minimum = np.minimum(minimum, xyz[finite].min(axis=0))
                    maximum = np.maximum(maximum, xyz[finite].max(axis=0))
                missing_regions.update(regions[~finite].tolist())
                zero_regions.update(regions[zero].tolist())
                if dataset != "ibl_brain_wide_bench_2026":
                    negative_regions.update(regions[negative].tolist())
                suspicious = negative if dataset != "ibl_brain_wide_bench_2026" else np.zeros(n, dtype=bool)
                for i in np.flatnonzero(~finite | zero | ~matched | suspicious):
                    missing_rows.append(dict(dataset=dataset, session_id=path.stem, unit_id=ids[i],
                                             region=regions[i], reason="unmatched" if not matched[i] else
                                             "nonfinite" if not finite[i] else
                                             "all_zero" if zero[i] else "negative_allen_coordinate"))
                session_rows.append(dict(dataset=dataset, session_id=path.stem, source=str(path), **counts))
                if dataset == "ibl_brain_wide_bench_2026":
                    keep = strings(units["qc_neural"]) != "FAIL"
                    alignment = strings(units["qc_neural_alignment"])
                    counts_kept = count_coords(xyz, keep)
                    counts_kept.update(alignment_fail=int((keep & (alignment == "FAIL")).sum()),
                                       alignment_warning=int((keep & (alignment == "WARNING")).sum()))
                    for group in ("all_sessions_qc_retained",):
                        split_counts.setdefault(group, Counter()).update(counts_kept)
                    if path.stem in split_by_rid:
                        split = split_by_rid[path.stem]
                        split_counts.setdefault(split, Counter()).update(counts_kept)
                        split_counts[split]["recordings"] += 1
        summaries[dataset] = dict(totals, source_directory=str(base),
            coordinate_source=str(vc_path) if dataset == "allen_visual_coding" else "HDF5 units metadata",
            coordinate_fields=list(ALLEN_FIELDS) if dataset != "ibl_brain_wide_bench_2026" else ["location", "x", "y", "z"],
            coordinate_convention="Allen CCF AP/DV/ML, micrometers" if dataset != "ibl_brain_wide_bench_2026" else "IBL ML/AP/DV, meters relative to bregma; requires conversion to Allen CCF",
            minimum=minimum.tolist(), maximum=maximum.tolist(),
            nonfinite_by_region=dict(missing_regions), all_zero_by_region=dict(zero_regions),
            negative_allen_coordinates_by_region=dict(negative_regions), unit_metadata_schemas=dict(schemas),
            quality_annotations=dict(qc_counts), qc_retained_subsets=split_counts)
        print(dataset, json.dumps({k: v for k, v in summaries[dataset].items()
                                   if k not in ("unit_metadata_schemas", "source_directory", "coordinate_source")}), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(datasets=summaries, registry=str(registry_path), decoder_protocol=str(protocol_path),
                  vc_metadata_sha256=vc_digest, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  checks="Every registered session; neuron ID, coordinate shape, finiteness, all-zero triplets; VC joins also checked by session, probe, channel; IBL location equals x/y/z",
                  limitations="Finite coordinates are not a validation of anatomical registration accuracy or atlas tissue membership. No model or spike arrays were loaded.",
                  coordinate_reference="https://docs.internationalbrainlab.org/_autosummary/iblatlas.atlas.html")
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, rows in (("sessions.csv", session_rows), ("missing_coordinates.csv", missing_rows)):
        if rows:
            with (args.output / name).open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    print("Audit saved:", args.output, flush=True)


if __name__ == "__main__":
    main()
