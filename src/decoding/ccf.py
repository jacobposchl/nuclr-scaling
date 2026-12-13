"""CPU-only ID joins for ZEN after neural QC, dropout and inactivity filtering."""

from dataclasses import dataclass

import numpy as np
import torch
from torch_brain.batching import chain

from src.artifacts.store import ArtifactStore
from src.datasets.ccf_coordinates import ALLEN_FIELDS, CONVENTION, CoordinateStore
from src.models.decoders.patched_transformer_v2a import PatchedTransformerV2a


def verify_ccf_baseline(baseline, current):
    """Require a paired run to change only the additive anatomy inputs/model."""
    from src.decoding.vb_epoch_comparison import SCIENCE_KEYS

    if baseline.get("ccf") is not None or not current.get("ccf"):
        raise ValueError("Expected a no-CCF baseline and a CCF variant")
    for key in (*SCIENCE_KEYS, "unit_encoder", "data_root"):
        if key != "decoder" and baseline.get(key) != current.get(key):
            raise ValueError(f"CCF run differs from baseline: {key}")
    expected = dict(baseline["decoder"])
    expected["_target_"] = "src.models.decoders.patched_transformer_ccf.PatchedTransformerCCF"
    actual = dict(current["decoder"])
    wavelengths = actual.pop("ccf_wavelengths_um", None)
    if actual != expected or not wavelengths:
        raise ValueError("CCF run changes the reference decoder beyond anatomical features")


@dataclass
class CCFDecoderTokenizer:
    # Plain arrays and scalars only: no CUDA model or open HDF5 handle in workers.
    indices: dict
    coordinates: np.ndarray
    valid: np.ndarray
    ctx_duration: float
    bin_size: float
    num_patches: int
    bins_per_patch: int

    def __call__(self, data):
        try:
            indices = [self.indices[str(uid)] for uid in data.units.id]
        except KeyError as error:
            raise ValueError(f"CCF metadata missing neuron ID: {error.args[0]}") from None
        output = PatchedTransformerV2a.tokenize(self, data)
        output["ccf_apdvml_um"] = chain(torch.from_numpy(self.coordinates[indices]))
        output["ccf_valid"] = chain(torch.from_numpy(self.valid[indices]))
        return output


def connect_ccf(decoder, datasets, cfg, artifact_root):
    """Validate all recordings up front, then install a picklable CPU tokenizer."""
    dataset_id = cfg.dataset_id
    if dataset_id not in {"ibl_brain_wide_bench_2026", "allen_visual_behavior"}:
        raise ValueError(f"Unsupported ZEN coordinate dataset: {dataset_id}")
    path = ArtifactStore(artifact_root).path("analyses", cfg.artifact_id)
    indices, coordinates, masks, coverage = {}, [], [], {}
    with CoordinateStore(path) as store:
        payload_hash = store.manifest["files"]["coordinates.h5"]
        for dataset in datasets:
            report = {"neurons": 0, "usable": 0, "masked": 0,
                      "alignment_fail": 0, "alignment_warning": 0}
            for rid in dataset.recording_ids:
                units = dataset.get_recording(rid).units
                ids = [str(uid) for uid in units.id]
                prefix = str(rid) + "/"
                if not all(uid.startswith(prefix) for uid in ids):
                    raise ValueError(f"Unexpected {dataset_id} unit namespace in {rid}")
                local_ids = [uid[len(prefix):] for uid in ids]
                rows = store.lookup(dataset_id, str(rid), local_ids)
                # A stale artifact must not silently overwrite current source metadata.
                if dataset_id == "ibl_brain_wide_bench_2026":
                    raw = units.location
                    alignment = units.qc_neural_alignment.astype(str)
                    neural = units.qc_neural.astype(str)
                else:
                    raw = np.column_stack([getattr(units, key) for key in ALLEN_FIELDS])
                    alignment = neural = np.full(len(ids), "NOT_REPORTED")
                if (not np.array_equal(rows.raw_coordinates, raw, equal_nan=True)
                        or not np.array_equal(rows.alignment_quality, alignment)
                        or not np.array_equal(rows.neural_quality, neural)):
                    raise ValueError(f"CCF artifact differs from current {dataset_id} source metadata: {rid}")
                values, valid = rows.model_inputs(include_warnings=cfg.include_warnings)
                keep = rows.neural_quality != "FAIL"
                report["neurons"] += int(keep.sum())
                report["usable"] += int((valid & keep).sum())
                report["masked"] += int((~valid & keep).sum())
                report["alignment_fail"] += int(((rows.alignment_quality == "FAIL") & keep).sum())
                report["alignment_warning"] += int(((rows.alignment_quality == "WARNING") & keep).sum())
                for uid, value, usable in zip(ids, values, valid):
                    if uid in indices:
                        raise ValueError(f"Duplicate CCF neuron across decoder recordings: {uid}")
                    indices[uid] = len(coordinates)
                    coordinates.append(value)
                    masks.append(usable)
            coverage[dataset.split] = report
    tokenizer = CCFDecoderTokenizer(indices, np.asarray(coordinates, dtype=np.float32),
                                    np.asarray(masks, dtype=bool), decoder.ctx_duration,
                                    decoder.bin_size, decoder.num_patches, decoder.bins_per_patch)
    for dataset in datasets:
        dataset.decoder_tokenizer = tokenizer
    return {"enabled": True, "artifact_id": cfg.artifact_id, "dataset_id": dataset_id,
            "coordinates_sha256": payload_hash, "convention": CONVENTION,
            "include_warnings": cfg.include_warnings, "coverage": coverage,
            "wavelengths_um": decoder.ccf_embedding.wavelengths_um.tolist(),
            "fusion": "add projected CCF features to NuCLR readin and spike patch",
            "missing": "shared learned unknown-location vector; neurons retained"}
