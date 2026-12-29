"""Validate IDs, probe gaps and unit alignment without a GPU or live data."""

from contextlib import nullcontext
import json
import os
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
    from scripts import extract_steinmetz as extract
    from scripts.extract_steinmetz import (
        DATASET, file_digest, make_registry, verify_collection, verify_source, write_json,
    )
from scripts.prepare_steinmetz import build


class SteinmetzExtractionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_single_50k_one_pass_and_receipts(self):
        specs = json.loads(extract.SINGLE_PLAN.read_text())["checkpoints"]
        self.assertEqual([(i["family"], i["seed"], i["epoch"], i["step"]) for i in specs], [
            ("vb-only", 42, 112, 50176), ("vc-only", 42, 214, 50076), ("ibl-only", 42, 45, 49950)])
        store = Mock(root=self.root)
        store.read.side_effect = [{"recipe": {
            "checkpoint_sha256": i["checkpoint_sha256"],
            "training": ({"completed_epochs": 45} if i["family"] == "ibl-only" else
                         dict(config={"seed": 42}, run_id=i["run_id"], completed_epochs=i["epoch"],
                              train_step=i["step"]))}} for i in specs]
        store.checkpoint_path.side_effect = lambda cid: self.root / cid
        torch = Mock()
        torch.load.return_value = dict(cfg={"seed": 42}, run_id="061dk8lx", epoch=44, train_step=49950)
        multi = Mock()
        multi.extract_many.side_effect = lambda config, **kwargs: [
            dict(label=i["label"], collection_id=i["family"]) for i in config["checkpoints"]]
        argv = ["extract", "--root", str(self.root), "--store", str(self.root), "--single-50k"]
        with (patch.object(sys, "argv", argv), patch.dict(os.environ, EDEN_OUTPUT_DIR=str(self.root)),
              patch.dict(sys.modules, {"torch": torch, "src.artifacts.multi_extract": multi}),
              patch.object(extract, "ArtifactStore", return_value=store),
              patch.object(extract, "verify_source", return_value=({}, {}, {})) as source,
              patch.object(extract, "verify_collection") as verify):
            extract.main()
        source.assert_called_once_with(unittest.mock.ANY, json.loads(extract.PLAN.read_text())["manifest_sha256"])
        multi.extract_many.assert_called_once()
        config = multi.extract_many.call_args.args[0]
        self.assertEqual(config["datasets"], [{"dataset_id": DATASET, "sessions": "all", "split": "eval"}])
        self.assertEqual((config["output"], config["step_seconds"]), ("unit_mean", 20.0))
        self.assertEqual(verify.call_count, 3)
        manifest = json.loads((self.root / "eden-artifacts.json").read_text())
        self.assertEqual([r["collectionId"] for r in manifest["inputs"][1:]], [
            "nuclr-checkpoints-8zqz0ko7", "nuclr-checkpoints-fgfhqhn2", "nuclr-checkpoints-061dk8lx"])
        for item, receipt in zip(specs, manifest["outputs"], strict=True):
            self.assertEqual(receipt["collectionId"], "nuclr-embeddings-steinmetz-single-10m")
            self.assertEqual(receipt["versionId"], item["family"])
            output = json.loads((self.root / receipt["path"]).read_text())
            self.assertEqual(output["checkpoint_id"], item["checkpoint_id"])

    def test_repeat_grid_and_fixed_region_probes(self):
        import csv
        import gzip

        from scripts import evaluate_steinmetz_regions as regions
        entries = json.loads(extract.REPEAT_PLAN.read_text())["checkpoints"]
        self.assertEqual([(i["run_id"], i["seed"], i["epoch"], i["step"]) for i in entries], [
            ("wl2b48dd", 43, 112, 50176), ("6hd5z8tw", 44, 112, 50176),
            ("yixf7exe", 43, 45, 49950), ("62d9iksc", 44, 45, 49950)])
        store = Mock(root=self.root)
        store.read.side_effect = [{"recipe": dict(
            checkpoint_sha256=i["checkpoint_sha256"], training=dict(
                config={"seed": i["seed"]}, run_id=i["run_id"], completed_epochs=i["epoch"],
                train_step=i["step"]))} for i in entries]
        multi = Mock()
        multi.extract_many.side_effect = lambda config, **kwargs: [
            dict(label=i["label"], collection_id=i["run_id"]) for i in config["checkpoints"]]
        test = np.arange(19872) >= 12735
        labels = np.resize(regions.FOUR, len(test))
        mice = np.concatenate((np.resize(list("abcdefg"), 12735), np.resize(["cori", "forssmann", "hench"], 7137)))
        x = np.random.default_rng(1).normal(size=(len(test), 4)).astype(np.float32)
        x[test] += 1
        data = (x, np.arange(len(x)), mice, labels, labels, np.where(test, "test", "train"))
        argv = ["extract", "--root", str(self.root), "--store", str(self.root), "--single-region-repeats"]
        with (patch.object(sys, "argv", argv), patch.dict(os.environ, EDEN_OUTPUT_DIR=str(self.root)),
              patch.dict(sys.modules, {"src.artifacts.multi_extract": multi}),
              patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}) if sys.platform == "win32" else nullcontext(),
              patch.object(extract, "ArtifactStore", return_value=store),
              patch.object(extract, "verify_source", return_value=({}, {}, {})),
              patch.object(extract, "verify_collection"), patch("scripts.transfer_steinmetz_vis.load_units"),
              patch.object(regions, "target_data", return_value=data)):
            extract.main()
        multi.extract_many.assert_called_once()
        self.assertEqual(multi.extract_many.call_args.kwargs,
                         dict(device="cuda", workers=4, batch_windows=32, max_batch_units=16000))
        manifest = json.loads((self.root / "eden-artifacts.json").read_text())
        self.assertEqual([r["collectionId"] for r in manifest["inputs"][1:]],
                         ["nuclr-checkpoints-8zqz0ko7"] * 2 + ["nuclr-checkpoints-ibl-only-50k-triton-s43-s44"] * 2)
        self.assertEqual(len({r["path"] for r in manifest["outputs"]}), 13)
        results = json.loads((self.root / "regions.json").read_text())["conditions"]
        self.assertEqual([r["target_id"] for r in results], [i["run_id"] for i in entries])
        for row in results:
            self.assertEqual(row["scores"]["steinmetz_three"]["n"], 7137)
            folder = self.root / f"{row['family']}-s{row['seed']}"
            with np.load(folder / "heads.npz") as heads:
                self.assertEqual(len(heads.files), 5)
                np.testing.assert_allclose(heads["steinmetz_seven_scaler_mean"], x[~test].mean(0, dtype=np.float64))
            with gzip.open(folder / "predictions.csv.gz", "rt", newline="") as stream:
                np.testing.assert_array_equal([bool(r["stz"]) for r in csv.DictReader(stream)], test)

    def test_checkpoint_guards_and_joint_compatibility(self):
        store = Mock()
        joint = json.loads(extract.PLAN.read_text())["checkpoints"][0]
        training = dict(config={"seed": 42}, run_id="gy8rikh7", completed_epochs=14, train_step=51212)
        store.read.return_value = {"recipe": {"training": training}}
        self.assertEqual(extract.checkpoint(store, joint)["label"], "steinmetz-joint-s42-e14")
        with self.assertRaisesRegex(ValueError, "metadata mismatch"):
            extract.checkpoint(store, dict(joint, step=49950))

        ibl = json.loads(extract.SINGLE_PLAN.read_text())["checkpoints"][-1]
        recipe = dict(training={"completed_epochs": 45}, checkpoint_sha256="wrong")
        store.read.return_value = {"recipe": recipe}
        with self.assertRaisesRegex(ValueError, "Wrong payload"):
            extract.checkpoint(store, ibl)
        recipe["checkpoint_sha256"] = ibl["checkpoint_sha256"]
        torch = Mock()
        torch.load.return_value = dict(cfg={"seed": 43}, run_id="061dk8lx", epoch=44, train_step=49950)
        with patch.dict(sys.modules, {"torch": torch}), self.assertRaisesRegex(ValueError, "metadata mismatch"):
            extract.checkpoint(store, ibl)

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
