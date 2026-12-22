"""Expose one probe insertion per sample while preserving recording provenance."""

from collections import Counter
from copy import deepcopy

import numpy as np
from torch.utils.data import get_worker_info

from .allen_multi import AllenMultiDataset
from .constrastive_wrapper import ContrastiveDatasetWrapper
from src.utils.data import apply_unit_mask_


class ProbeBalancedDataset(AllenMultiDataset):
    def __init__(self, *args, window_length=20., **kwargs):
        super().__init__(*args, **kwargs)
        self.probe_sources = {}
        excluded = []
        for rid, (_, _, desc) in self._recordings.items():
            counts = Counter(row["probe_uid"] for row in desc["rows"])
            for probe, count in sorted(counts.items()):
                reason = ("fewer_than_two_neurons" if count < 2 else
                          "no_complete_window" if not any(b - a >= window_length
                                                         for a, b in desc["intervals"]) else None)
                if reason:
                    excluded.append({"probe_uid": probe, "reason": reason})
                else:
                    self.probe_sources[probe] = rid
        if not self.probe_sources:
            raise ValueError("No eligible probe insertions")
        self.provenance.update(
            sampling="equal_probe_quotas_uniform_valid_start_times",
            loss_weighting="equal_valid_probe_pairs",
            probes_by_dataset=dict(Counter(p.split("/")[0] for p in self.probe_sources)),
            eligible_probes=len(self.probe_sources), excluded_probes=excluded,
            augmentation="independent_50_to_100_percent_min_two_conditioned_on_shared_unit",
        )

    def get_sampling_intervals(self):
        recordings = super().get_sampling_intervals()
        return {probe: recordings[rid] for probe, rid in self.probe_sources.items()}

    def get_unit_ids(self):
        return np.array([row["unit_uid"] for _, _, desc in self._recordings.values()
                         for row in desc["rows"] if row["probe_uid"] in self.probe_sources])

    def get_raw_window(self, index):
        rid = self.probe_sources[index.recording_id]
        dataset, session, desc = self._recordings[rid]
        data = self.registry.window(dataset, session, index.start, index.end, desc)
        return apply_unit_mask_(data, data.units.probe_id == index.recording_id)

    def __getitem__(self, index):
        data = self.get_raw_window(index)
        return self.transform(data) if self.transform is not None else data


class ProbeUnitDropout:
    """Keep the usual random fraction, with at least two neurons for contrast."""
    def __init__(self, min_units=.5):
        if not 0 < min_units <= 1:
            raise ValueError("min_units must be in (0, 1]")
        self.min_units = min_units

    def __call__(self, data):
        count = len(data.units)
        if count < 2:
            raise ValueError("Probe contrast requires at least two neurons")
        keep = np.random.randint(max(2, int(count * self.min_units)), count + 1)
        mask = np.zeros(count, dtype=bool)
        mask[np.random.permutation(count)[:keep]] = True
        return apply_unit_mask_(data, mask)


class ProbeContrastiveDatasetWrapper(ContrastiveDatasetWrapper):
    def enable_two_views(self, max_distance, seed, *, stimulus_domains=None):
        super().enable_two_views(max_distance, seed)
        self._stimulus_domains = stimulus_domains or {}
        self._worker_seed = None

    def _get_second_view(self, v):
        domain = self._stimulus_domains.get(v.recording_id)
        if domain is None:
            return super()._get_second_view(v)
        other = deepcopy(v)
        other.start = domain.partner(v.start, v.end, self._rng)
        other.end = other.start + domain.duration
        return other

    def __getitem__(self, index):
        if not self._two_view:
            return super().__getitem__(index)
        worker = get_worker_info()
        if worker is not None and self._worker_seed != worker.seed:
            self._rng = np.random.default_rng(worker.seed)
            self._worker_seed = worker.seed
        # Keep time selection fixed while retrying rare disjoint dropout draws.
        # Otherwise small probes would lose more samples and receive less weight.
        raw = (self.dataset.get_raw_window(index),
               self.dataset.get_raw_window(self._get_second_view(index)))
        for _ in range(128):
            views = [deepcopy(data) for data in raw]
            if self.dataset.transform is not None:
                views = [self.dataset.transform(data) for data in views]
            if (min(len(data.units) for data in views) < 2
                    or not np.intersect1d(views[0].units.id, views[1].units.id).size):
                continue
            result = []
            for data in views:
                model_inputs = self.tokenizer(data)
                if model_inputs is None:
                    raise RuntimeError("A valid probe view could not be tokenized")
                result.append(dict(model_inputs=model_inputs, unit_seqlen=len(data.units),
                                   unit_ids=data.units.id.astype(str).tolist(),
                                   probe_ids=data.units.probe_id.astype(str).tolist()))
            return tuple(result)
        raise RuntimeError("Could not construct a valid probe pair; refusing to silently change probe weights")
