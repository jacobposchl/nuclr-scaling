"""Shared, continuous Allen CCF coordinates; no atlas volumes or model imports.

Convention v1: AP/DV/ML in micrometers from the Allen volume origin. The IBL
affine is the unscaled AllenAtlas.xyz2ccf(..., ccf_order='apdvml') transform.
Coordinates are never clipped, quantized, centered per session, or mirrored.
"""

from dataclasses import dataclass, fields
import json
from pathlib import Path

import h5py
import numpy as np

from src.artifacts.store import ArtifactStore


CONVENTION = {
    "version": 1,
    "frame": "Allen CCF",
    "axes": ["AP", "DV", "ML"],
    "units": "micrometers",
    "origin": "front-left-top atlas volume corner",
    "ibl_bregma_mlapdv_um": [5739.0, 5400.0, 332.0],
    "ibl_axis_signs_mlapdv": [1, -1, -1],
    "atlas_extent_apdvml_um": [13200.0, 8000.0, 11400.0],
    "reference": "https://docs.internationalbrainlab.org/_modules/iblatlas/atlas.html",
    "registration": "Source-provided Allen coordinates; no additional registration",
}
ALLEN_FIELDS = ("anterior_posterior_ccf_coordinate", "dorsal_ventral_ccf_coordinate",
                "left_right_ccf_coordinate")
DEFAULT_POLICY = {"alignment_fail": "mask", "alignment_warning": "retain",
                  "alignment_not_reported": "retain", "out_of_bounds": "mask",
                  "allen_all_zero": "missing", "ibl_all_zero": "bregma"}


def triplets(values):
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] != 3:
        raise ValueError("Coordinates must have shape (N, 3)")
    return result


def ibl_to_ccf(xyz_m):
    """IBL ML/AP/DV meters relative to bregma -> continuous CCF AP/DV/ML um."""
    xyz = triplets(xyz_m)
    mlapdv = (xyz * 1e6 * np.asarray(CONVENTION["ibl_axis_signs_mlapdv"])
              + np.asarray(CONVENTION["ibl_bregma_mlapdv_um"]))
    return mlapdv[:, [1, 2, 0]]


def ccf_to_ibl(ccf_um):
    """Inverse of ibl_to_ccf, also without clipping or voxel rounding."""
    mlapdv = triplets(ccf_um)[:, [2, 0, 1]]
    return ((mlapdv - np.asarray(CONVENTION["ibl_bregma_mlapdv_um"]))
            * np.asarray(CONVENTION["ibl_axis_signs_mlapdv"]) / 1e6)


def read_strings(dataset):
    values = dataset.asstr()[:] if h5py.check_string_dtype(dataset.dtype) else dataset[:]
    return np.asarray(values, dtype=str)


@dataclass
class CoordinateRows:
    """All fields share neuron order. NaNs stay in metadata, never model inputs."""

    unit_ids: np.ndarray
    raw_coordinates: np.ndarray
    ccf_apdvml_um: np.ndarray
    available: np.ndarray
    in_bounds: np.ndarray
    alignment_quality: np.ndarray
    neural_quality: np.ndarray
    reason: np.ndarray

    def select(self, indices):
        """Select/reorder every field together, e.g. after neuron dropout."""
        return CoordinateRows(**{f.name: getattr(self, f.name)[indices] for f in fields(self)})

    def usable(self, *, include_warnings=True):
        mask = self.available & self.in_bounds & (self.alignment_quality != "FAIL")
        if not include_warnings:
            mask &= self.alignment_quality != "WARNING"
        return mask

    def model_inputs(self, *, include_warnings=True):
        """Return finite placeholders AND required mask; mask encoded features too.

        Zero placeholders do not represent an actual location. Consumers must
        replace the *encoded* features of masked rows with their unknown-location
        representation (cos(0) is not zero).
        """
        mask = self.usable(include_warnings=include_warnings)
        return np.where(mask[:, None], self.ccf_apdvml_um, 0).astype(np.float32), mask


def standardize(unit_ids, raw, *, source, alignment_quality=None, neural_quality=None,
                matched=None):
    """Source-specific missing-value rules; alignment quality is kept separately."""
    ids, raw = np.asarray(unit_ids, dtype=str), triplets(raw)
    n = len(raw)
    if ids.shape != (n,) or len(set(ids)) != n:
        raise ValueError("Unit IDs must be unique and match coordinate rows")
    if source not in ("allen", "ibl"):
        raise ValueError(f"Unknown coordinate source convention: {source}")
    matched = np.ones(n, dtype=bool) if matched is None else np.asarray(matched, dtype=bool)
    alignment = (np.full(n, "NOT_REPORTED") if alignment_quality is None
                 else np.asarray(alignment_quality, dtype=str))
    neural = (np.full(n, "NOT_REPORTED") if neural_quality is None
              else np.asarray(neural_quality, dtype=str))
    if any(x.shape != (n,) for x in (matched, alignment, neural)):
        raise ValueError("Metadata must match coordinate rows")
    if not set(alignment).issubset({"PASS", "WARNING", "FAIL", "NOT_REPORTED"}):
        raise ValueError("Unrecognized alignment quality")
    finite = np.isfinite(raw).all(axis=1)
    zero_missing = (raw == 0).all(axis=1) if source == "allen" else np.zeros(n, bool)
    available = matched & finite & ~zero_missing
    ccf = ibl_to_ccf(raw) if source == "ibl" else raw.copy()
    in_bounds = (np.isfinite(ccf).all(axis=1) & (ccf >= 0).all(axis=1)
                 & (ccf < CONVENTION["atlas_extent_apdvml_um"]).all(axis=1))
    reason = np.full(n, "ok", dtype="U32")
    reason[available & ~in_bounds] = "outside_atlas_bounds"
    reason[zero_missing] = "allen_zero_sentinel"
    reason[~finite] = "nonfinite"
    reason[~matched] = "metadata_unmatched"
    return CoordinateRows(ids, raw.copy(), ccf, available, in_bounds, alignment, neural, reason)


class CoordinateStore:
    """Read a verified coordinate artifact; lookup requires exact local unit IDs.

    Dataset + recording provide the namespace. No suffix matching or positional
    joins: an unknown ID raises, rather than silently assigning another neuron.
    Use as a context manager. Opening the store verifies its payload checksums.
    """

    def __init__(self, path):
        self.path = Path(path).resolve()
        store = ArtifactStore(self.path.parent.parent)
        manifest = store.read("analyses", self.path.name)
        recipe = manifest["recipe"]
        if (recipe.get("analysis") != "shared_ccf_coordinates"
                or recipe.get("convention") != CONVENTION):
            raise ValueError("Unsupported coordinate artifact convention")
        self.manifest = manifest
        self._file = h5py.File(self.path / "coordinates.h5", "r")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self._file.close()

    def lookup(self, dataset, recording, unit_ids):
        # HDF5 paths cannot be supplied through user IDs.
        if any("/" in str(x) or str(x) in ("", ".", "..") for x in (dataset, recording)):
            raise ValueError("Invalid dataset or recording ID")
        group = self._file[f"{dataset}/{recording}"]
        rows = CoordinateRows(**{f.name: read_strings(group[f.name])
                                if h5py.check_string_dtype(group[f.name].dtype)
                                else group[f.name][:] for f in fields(CoordinateRows)})
        index = {uid: i for i, uid in enumerate(rows.unit_ids)}
        requested = np.asarray(unit_ids, dtype=str)
        if requested.ndim != 1:
            raise ValueError("Expected a one-dimensional list of local unit IDs")
        try:
            order = np.asarray([index[uid] for uid in requested], dtype=np.int64)
        except KeyError as error:
            raise KeyError(f"Coordinate unit not found in {dataset}/{recording}: {error.args[0]}") from None
        return rows.select(order)
