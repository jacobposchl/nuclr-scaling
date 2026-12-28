"""Exercise matched cohort selection and the output format without requiring a GPU."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from scripts import decode_inductive_scaling as decoding
from scripts import run_inductive_anchormap as maps
from src.artifacts.store import ArtifactStore, file_digest, write_json


class InductiveAnchorMap(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.store = ArtifactStore(self.root)
        self.entries = [self.collection(m, e) for m, e in maps.EPOCHS.items()]
        sessions = patch.dict(decoding.SESSIONS, VB=(1, 1), VC=(2, 1), IBL=(1, 1))
        sessions.start()
        self.addCleanup(sessions.stop)

    def collection(self, model, epoch):
        recipe = dict(model=model, epoch=epoch)
        cid = self.store.identity("collections", recipe)
        folder = self.store.path("collections", cid)
        sessions, files = [], {}
        for d in (maps.DATASETS if model == "joint10" else [model]):
            for sid, split, n in [("A", "pretrain", 1), ("B", "eval", 1), ("816200189", "pretrain", 634)]:
                if n > 1 and d != "VC":
                    continue
                shard = folder / (d + sid)
                shard.mkdir(parents=True)
                session = dict(dataset_id=decoding.DATASET[d], session_id=sid, split=split)
                sessions.append(dict(**session, units=n, windows=2, shard=shard.name))
                rows = [dict(**session, unit_uid=f"{d}-{sid}-{i}", subject_uid=d + sid,
                             brain_region="VISp", firing_rate_hz=0 if split == "pretrain" else 0.5)
                        for i in range(n)]
                write_json(shard / "units.json", rows)
                write_json(shard / "windows.json", [0, 1])
                with h5py.File(shard / "embeddings.h5", "w") as handle:
                    handle["observation_count"] = np.full(n, 2)
                    handle["unit_mean"] = np.full((n, 256), len(sessions), dtype=np.float32)
                for path in shard.iterdir():
                    files[f"{shard.name}/{path.name}"] = file_digest(path)
        write_json(folder / "index.json", dict(sessions=sessions, dimension=256))
        files["index.json"] = file_digest(folder / "index.json")
        write_json(folder / "manifest.json", dict(id=cid, kind="collections", schema_version=1,
                                                   recipe=recipe, files=files))
        return dict(model=model, epoch=epoch, steps=epoch * 10, collection_id=cid,
                    checkpoint_id=model + "-checkpoint", source=".")

    def test_matches_raw_means_and_exports_only_coordinates_and_metadata(self):
        with patch.object(decoding, "entries", return_value=self.entries):
            selected = maps.select(self.root)
        with (patch.object(maps, "project", side_effect=lambda x: x[:, :2]),
              patch.object(maps, "version", return_value="fixture"),
              patch.object(maps, "ProcessPoolExecutor", side_effect=lambda *a, **kw: ThreadPoolExecutor(1))):
            maps.run(self.root, self.root, selected, job_deps=False)
        counts = json.loads((self.root / "counts.json").read_text())
        manifest = json.loads((self.root / "eden-artifacts.json").read_text())
        self.assertEqual({i["collectionId"] for i in manifest["inputs"]}, set(maps.COLLECTIONS.values()))
        self.assertEqual(len(manifest["outputs"]), 4)
        for model, result in zip(selected, manifest["outputs"]):
            datasets = maps.DATASETS if model == "joint10" else [model]
            self.assertEqual(counts[model], {d: dict(pretrain=1, eval=1) for d in datasets})
            self.assertEqual(result["versionId"], file_digest(self.root / f"{model}.npz"))
            with np.load(self.root / result["path"], allow_pickle=False) as out:
                self.assertEqual(set(out), {"xy", "unit_uid", "dataset", "split", "session_id",
                                            "subject", "brain_region", "firing_rate_hz"})
                np.testing.assert_array_equal(out["dataset"], np.repeat(datasets, 2))
                np.testing.assert_array_equal(out["unit_uid"], [d + "-" + s + "-0" for d in datasets for s in "AB"])
                np.testing.assert_array_equal(out["firing_rate_hz"], [0, 0.5] * len(datasets))
                expected = [1, 2, 3, 4, 6, 7] if model == "joint10" else [1, 2]
                np.testing.assert_array_equal(out["xy"][:, 0], expected)

    def test_checks_session_before_excluding_it_and_verifies_payload(self):
        entry = self.entries[1]
        with patch.dict(decoding.SESSIONS, VC=(1, 1)), self.assertRaisesRegex(ValueError, "session counts"):
            maps.inputs(self.root, entry)
        shard = self.store.path("collections", entry["collection_id"]) / "VC816200189"
        with h5py.File(shard / "embeddings.h5", "r+") as handle:
            handle["unit_mean"][0, 0] = -1
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            maps.inputs(self.root, entry)

    def test_invalid_projection_is_not_written(self):
        with patch.object(maps, "project", return_value=np.full((2, 2), np.nan)):
            with self.assertRaisesRegex(ValueError, "Invalid projection"):
                maps.fit(self.root, self.root, self.entries[0])
        self.assertFalse((self.root / "VB.npz").exists())

    def test_compiler_headers_must_match_interpreter(self):
        with patch.dict(os.environ, CPATH="existing"):
            with self.assertRaisesRegex(ValueError, "Python.h"):
                maps.configure_python_include(self.root)
            (self.root / "Python.h").touch()
            header = self.root / "patchlevel.h"
            header.write_text("#define PY_MAJOR_VERSION 2\n#define PY_MINOR_VERSION 7\n")
            with self.assertRaisesRegex(ValueError, "major/minor"):
                maps.configure_python_include(self.root)
            self.assertEqual(os.environ["CPATH"], "existing")
            header.write_text(f"#define PY_MAJOR_VERSION    {sys.version_info.major}\n"
                              f"#define PY_MINOR_VERSION    {sys.version_info.minor}\n"
                              "#define PY_MICRO_VERSION    999\n")
            maps.configure_python_include(self.root)
            self.assertEqual(os.environ["CPATH"], "existing" + os.pathsep + str(self.root.resolve()))
            del os.environ["CPATH"]
            maps.configure_python_include(self.root)
            self.assertEqual(os.environ["CPATH"], str(self.root.resolve()))

    def test_job_dependencies_are_opt_in_and_hash_pinned(self):
        with patch.object(maps.subprocess, "run") as install, patch.object(sys, "path", sys.path.copy()):
            maps.stage_dependencies(self.root)
            self.assertEqual(sys.path[0], str(self.root / "packages"))
            flags = install.call_args.args[0]
            for flag in ["--require-hashes", "--no-deps", "--no-cache-dir", "--only-binary=:all:"]:
                self.assertIn(flag, flags)
            self.assertEqual(flags[flags.index("--target") + 1], sys.path[0])
            self.assertEqual(Path(flags[-1]).read_text().count("--hash=sha256:"), 2)
