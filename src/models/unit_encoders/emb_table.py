"""Frozen neuron identities for ZEN, from a cache or a collection.

Collection row order is never assumed to match a recording's unit order. The
behavior datasets expose session/unit IDs, whereas collections include a dataset
prefix. Construct the former explicitly from the collection's metadata.
"""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import h5py
import numpy as np
import torch
from torch import nn
from torch_brain.batching import chain

from src.artifacts.store import ArtifactStore, file_digest
from src.artifacts.lifecycle import resolve_path


@dataclass
class UnitTableTokenizer:
    indices: dict[str, int]
    padding_idx: int
    missing_policy: str

    def __call__(self, data):
        ids = [str(uid) for uid in data.units.id]
        if not ids:
            return None
        missing = [uid for uid in ids if uid not in self.indices]
        if missing and self.missing_policy == "error":
            raise ValueError(f"Missing embeddings for {len(missing)} units, e.g. {missing[:3]}")
        return {"unit_idx": chain(torch.tensor(
            [self.indices.get(uid, self.padding_idx) for uid in ids], dtype=torch.long
        ))}


class EmbTable(nn.Module):
    """Exactly one source is required. Missing collection units fail by default.

    ``missing_policy=zero`` pads absent IDs. Only the reference IBL preset also
    permits a completely unmatched split. Collection payload verification reads
    metadata and unit means, never the much larger window-embedding arrays.
    """

    def __init__(self, embs_path=None, collection_id=None, artifact_root="artifacts",
                 dataset_id="ibl_brain_wide_bench_2026", ctx_duration=20.0,
                 missing_policy="error", reference_ibl_cache=False):
        super().__init__()
        if (embs_path is None) == (collection_id is None):
            raise ValueError("Specify exactly one of embs_path and collection_id")
        if missing_policy not in {"error", "zero"}:
            raise ValueError("missing_policy must be error or zero")
        if reference_ibl_cache and (embs_path is None or missing_policy != "zero"
                                    or dataset_id != "ibl_brain_wide_bench_2026"):
            raise ValueError("Reference IBL requires an IBL embedding cache with zero padding")
        self.ctx_duration = float(ctx_duration)
        self.missing_policy = missing_policy
        if embs_path is not None:
            path = resolve_path(embs_path, root=artifact_root).resolve(strict=True)
            data = torch.load(path, map_location="cpu", weights_only=False)
            values = torch.cat([data["train_embs"], data["eval_embs"]]).detach().float()
            ids = [str(x) for x in list(data["train_uids"]) + list(data["eval_uids"])]
            # Original cache lookup replaced NaNs with zero.
            if torch.isinf(values).any():
                raise ValueError("ZEN cache contains infinite embeddings")
            values = torch.nan_to_num(values, nan=0.0)
            self.provenance = {"kind": "zen_cache", "path": str(path),
                               "sha256": file_digest(path)}
            if dataset_id == "allen_visual_behavior" or reference_ibl_cache:
                self.provenance.update(dataset_id=dataset_id,
                                       extraction_metadata=data.get("meta", {}))
            if reference_ibl_cache:
                self.provenance["reference_ibl_cache"] = True
        else:
            ids, values, self.provenance = self._load_collection(
                artifact_root, collection_id, dataset_id
            )
        if values.ndim != 2 or len(ids) != len(values) or not ids:
            raise ValueError("Embedding matrix and unit IDs must be nonempty and aligned")
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate neuron IDs in embedding table")
        if not torch.isfinite(values).all():
            raise ValueError("Nonfinite collection embeddings")
        self.dim = self.emb_dim = values.shape[1]
        self.padding_idx = len(ids)
        self.id_to_idx_map = {uid: i for i, uid in enumerate(ids)}
        self.tokenizer = UnitTableTokenizer(self.id_to_idx_map, self.padding_idx, missing_policy)
        # Not a trainable parameter and not duplicated in each decoder checkpoint.
        self.register_buffer("embs", torch.cat([values, values.new_zeros(1, self.dim)]),
                             persistent=False)
        self.provenance.update(dimension=self.dim, units=len(ids), missing_policy=missing_policy)

    @staticmethod
    def _load_collection(root, collection_id, dataset_id):
        store = ArtifactStore(root)
        manifest = store.read("collections", collection_id, verify=False)
        folder = store.path("collections", collection_id).resolve()

        def payload(relative, verify=False):
            path = (folder / relative).resolve()
            # ArtifactStore records native path separators on the writing host.
            key = relative if relative in manifest["files"] else str(Path(relative))
            if not path.is_relative_to(folder) or key not in manifest["files"]:
                raise ValueError(f"Invalid collection payload: {relative}")
            if verify and file_digest(path) != manifest["files"][key]:
                raise ValueError(f"Corrupt collection metadata: {relative}")
            return path

        index = json.loads(payload("index.json", verify=True).read_text())
        ids, matrices = [], []
        consumed = hashlib.sha256()
        seen_sessions = set()
        for session in index["sessions"]:
            if session["dataset_id"] != dataset_id:
                continue
            sid = str(session["session_id"])
            if sid in seen_sessions:
                raise ValueError(f"Duplicate collection session: {sid}")
            seen_sessions.add(sid)
            shard = session["shard"]
            metadata_path = payload(f"{shard}/units.json", verify=True)
            units = json.loads(metadata_path.read_text())
            with h5py.File(payload(f"{shard}/embeddings.h5"), "r") as handle:
                values = np.asarray(handle["unit_mean"], dtype=np.float32)
                observations = np.asarray(handle["observation_count"])
            if values.shape != (len(units), index["dimension"]) or len(units) != session["units"]:
                raise ValueError(f"Unaligned collection rows in {shard}")
            if observations.shape != (len(units),) or (observations <= 0).any():
                raise ValueError(f"Units without observed windows in {shard}")
            for unit in units:
                if unit["dataset_id"] != dataset_id or str(unit["session_id"]) != sid:
                    raise ValueError(f"Mixed dataset/session metadata in {shard}")
                ids.append(f"{sid}/{unit['unit_id']}")
            consumed.update(metadata_path.read_bytes())
            consumed.update(values.tobytes())
            consumed.update(observations.astype(np.int64).tobytes())
            matrices.append(torch.from_numpy(values))
        if not matrices:
            raise ValueError(f"Collection has no sessions for {dataset_id}")
        return ids, torch.cat(matrices), {
            "kind": "collection", "collection_id": collection_id, "dataset_id": dataset_id,
            "consumed_unit_means_sha256": consumed.hexdigest(), "recipe": manifest["recipe"],
            "verification": "manifest identity, metadata hashes, consumed unit-mean fingerprint; "
                            "full window payloads are not scanned",
        }

    def connect_datasets(self, *datasets):
        """Check every QC-retained unit before any optimizer steps."""
        reference_ibl_cache = self.provenance.get("reference_ibl_cache", False)
        report = {}
        for ds in datasets:
            required = set()
            for rid in ds.recording_ids:
                units = ds.get_recording(rid).units
                if hasattr(units, "qc_neural"):
                    keep = units.qc_neural.astype(str) != "FAIL"
                elif self.provenance.get("dataset_id") == "allen_visual_behavior" or reference_ibl_cache:
                    # Match DropQCNeuralFailProbes when the source lacks a QC field.
                    keep = np.ones(len(units.id), dtype=bool)
                else:
                    raise ValueError(f"{ds.split}/{rid}: missing neural-QC metadata")
                required.update(str(uid) for uid in units.id[keep])
            missing = sorted(required - self.id_to_idx_map.keys())
            if not required or (not reference_ibl_cache and len(missing) == len(required)):
                raise ValueError(f"{ds.split}: no QC-retained neurons matched the embedding table")
            report[ds.split] = {"required_units": len(required), "missing_units": len(missing),
                                "missing_examples": missing[:10]}
            if missing and self.missing_policy == "error":
                raise ValueError(f"{ds.split}: missing {len(missing)} QC-retained unit embeddings; "
                                 f"examples: {missing[:3]}")
        self.provenance["coverage"] = report

    def tokenize(self, data):
        return self.tokenizer(data)

    def forward(self, unit_idx):
        return torch.nn.functional.embedding(unit_idx, self.embs, padding_idx=self.padding_idx)
