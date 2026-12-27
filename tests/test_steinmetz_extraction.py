"""Validate IDs, probe gaps and unit alignment without a GPU or live data."""

from contextlib import nullcontext
from pathlib import Path
import sys
import tempfile
import unittest
from types import ModuleType
from unittest.mock import Mock, patch

import h5py
import numpy as np

# This fixture reads local files only. Linux publication locks are never invoked.
with (patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}) if sys.platform == "win32"
      else nullcontext()):
    from scripts.extract_steinmetz import (
        DATASET, file_digest, make_registry, verify_collection, verify_source, write_json,
    )
from scripts.prepare_steinmetz import build


class SteinmetzExtractionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_check_probe_paths(self):
        registry = make_registry(self.root, self.root / "registry.json")
        self.assertEqual(registry.path(DATASET, "cori_20161214_p0").name, "cori_20161214_p0.h5")
        for name in ("../cori_20161214_p0", "123", "cori_20161214_p", "cori_20161214"):
            with self.assertRaises(ValueError):
                registry.path(DATASET, name)

    def test_verify_source_and_embeddings(self):
        raw = self.root / "raw" / "Cori_2016-12-14"
        raw.mkdir(parents=True)
        times = np.r_[0:25, 32:59] + 0.25
        for key, values in {
            "spikes.times": times, "spikes.clusters": np.arange(len(times)) % 2,
            "clusters.depths": [0, 1], "clusters.probes": [3, 3], "clusters.peakChannel": [2, 1],
        }.items():
            np.save(raw / (key + ".npy"), np.array(values)[:, None])
        (raw / "channels.brainLocation.tsv").write_text(
            "ccf_ap\tccf_dv\tccf_lr\tallen_ontology\n1\t2\t3\tVISa\n4\t5\t6\tVISp\n")
        data = build(self.root, raw.parent, [raw.name], "fixture")
        registry = make_registry(data, self.root / "registry.json")
        checksum = file_digest(data / "manifest.json")
        units, bounds, counts = verify_source(registry, checksum)
        name = "cori_20161214_p0"
        self.assertEqual(counts["shared_areas"]["VISp"], 1)
        self.assertEqual(bounds[name], [(0.25, 20.25), (33.0, 53.0)])
        self.assertEqual(units[name], [("cori_20161214_u0", "3", "VISp"),
                                       ("cori_20161214_u1", "3", "VISa")])
        with self.assertRaisesRegex(ValueError, "gap"):
            registry.window(DATASET, name, 20, 40)

        store = Mock()
        store.read.return_value = {"recipe": {"checkpoint_id": "encoder"}}
        store.path.return_value = self.root
        write_json(self.root / "index.json", {"dimension": 256,
                                              "sessions": [{"session_id": name, "shard": "s"}]})
        shard = self.root / "s"
        shard.mkdir()
        rows = registry.describe(DATASET, name)["rows"]
        write_json(shard / "units.json", rows)
        write_json(shard / "windows.json", [dict(start=a, end=b) for a, b in bounds[name]])
        with h5py.File(shard / "embeddings.h5", "w") as f:
            f["observation_count"] = [2, 2]
            f["unit_mean"] = np.ones((2, 256), np.float32)
        verify_collection(store, "output", "encoder", units, bounds)
        write_json(shard / "units.json", rows[::-1])
        with self.assertRaisesRegex(ValueError, "unit mapping"):
            verify_collection(store, "output", "encoder", units, bounds)
        (data / "units.csv").write_text("changed")
        with self.assertRaisesRegex(ValueError, "unit table"):
            verify_source(registry, checksum)
