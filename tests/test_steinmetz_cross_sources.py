"""Synthetic VIS5 source collections, including a reusable IBL-on-VB cache."""

from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

import h5py
import numpy as np

# The fixture never publishes or acquires a Linux file lock.
with (patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}) if sys.platform == "win32"
      else nullcontext()):
    from scripts import extract_steinmetz_cross_sources as cross
    from scripts import steinmetz_source_probe as probe


class CrossSourceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = Mock(root=self.root)
        self.store.path.side_effect = lambda kind, aid: self.root / aid[:10]
        self.recipes = {}
        self.store.read.side_effect = lambda kind, aid, verify: dict(recipe=self.recipes[aid])
        self.entries = {n: e for n, e, *_ in cross.conditions(json.loads(cross.SPEC.read_text()))
                        if n in cross.DATASETS}
        self.rows = {}
        self.training = {n: [n, n + "-empty"] for n in cross.DATASETS}
        self.training["VC"].append(cross.FLAGGED)
        parts = dict(pretrain=[], eval=[])
        for name, dataset in cross.DATASETS.items():
            parts["pretrain"].append(dict(dataset_id=dataset, sessions=self.training[name]))
            parts["eval"].append(dict(dataset_id=dataset, sessions=[name + "-test"]))
            groups = {name: self.training[name]}
            if name == "IBL":
                groups["VB"] = self.training["VB"]
            self.make_collection(cross.SOURCES[name][1], self.entries[name], groups)
        self.split = self.root / "split.json"
        cross.write_json(self.split, dict(partitions=parts))
        self.multi = Mock()
        self.multi.extract_many.side_effect = self.extract
        self.registry = Mock()
        self.registry.describe.side_effect = lambda dataset, sid: dict(rows=self.rows[sid], intervals=[(0., 40.)])

    def make_collection(self, aid, item, groups):
        self.recipes[aid] = dict(checkpoint_id=item["checkpoint_id"], representation="encoder",
                                 output="unit_mean", normalization="none", dtype="bfloat16",
                                 population="all_source_units_grouped_by_probe_no_dropout",
                                 window=dict(duration_seconds=20., step_seconds=20.))
        folder = self.store.path("collections", aid)
        folder.mkdir()
        index = dict(dimension=256, sessions=[])
        for name, sessions in groups.items():
            dataset = cross.DATASETS[name]
            for sid in sessions:
                shard = folder / sid
                shard.mkdir()
                labels = list(probe.VIS) if name != "IBL" else [a + "2/3" for a in probe.VIS]
                labels += ["VISal", "VISa"]
                if sid == cross.FLAGGED:
                    labels = ["VISp"] * 634
                rows = [dict(dataset_id=dataset, session_id=sid, unit_uid=f"{sid}-{i}",
                             subject_uid=sid, brain_region=area, qc_neural="PASS", probe_id="p",
                             split="pretrain", firing_rate_hz=float(sid == name))
                        for i, area in enumerate(labels)]
                self.rows[sid] = rows
                cross.write_json(shard / "units.json", rows)
                cross.write_json(shard / "windows.json", [dict(start=0., end=20.), dict(start=20., end=40.)])
                with h5py.File(shard / "embeddings.h5", "w") as f:
                    f["unit_mean"] = np.ones((len(rows), 256))
                    f["observation_count"] = np.full(len(rows), 2)
                index["sessions"].append(dict(dataset_id=dataset, session_id=sid, split="pretrain",
                                              units=len(rows), windows=2, shard=sid))
        cross.write_json(folder / "index.json", index)

    def extract(self, config, **options):
        dataset, = config["datasets"]
        name, = [s for s in cross.DATASETS if cross.DATASETS[s] == dataset["dataset_id"]]
        self.assertEqual(options, cross.OPTIONS)
        self.assertEqual(dataset["split"], "pretrain")
        self.assertEqual(set(dataset["sessions"]), {name, cross.FLAGGED} if name == "VC" else {name})
        results = []
        for item in config["checkpoints"]:
            aid = cross.digest(item["label"])
            self.make_collection(aid, item, {name: dataset["sessions"]})
            results.append(dict(label=item["label"], epoch=item["epoch"], collection_id=aid,
                                path=str(self.store.path("collections", aid))))
        return results

    def launch(self, *args):
        argv = ["extract", "--store", str(self.root), *args]
        with (patch.dict(os.environ, EDEN_OUTPUT_DIR=str(self.root)),
              patch.object(sys, "argv", argv),
              patch.dict(sys.modules, {"src.artifacts.multi_extract": self.multi}),
              patch.dict(probe.EXPECTED, dict.fromkeys(cross.DATASETS, (1, 1, 1, 1, 1))),
              patch.object(cross, "SPLIT", self.split),
              patch.object(cross, "ArtifactStore", return_value=self.store),
              patch.object(cross, "AllenRegistry", return_value=self.registry),
              patch.object(cross, "checkpoint", side_effect=lambda store, entry: entry)):
            cross.main()

    def test_group_missing_encoders_reuse_complete_pair_and_keep_historical_vc(self):
        self.launch()
        calls = self.multi.extract_many.call_args_list
        self.assertEqual([len(c.args[0]["checkpoints"]) for c in calls], [1, 2, 2])
        mapping = json.loads((self.root / "cross-sources.json").read_text())
        for name in cross.DATASETS:
            self.assertEqual(set(mapping[name]), set(cross.DATASETS) - {name})
        self.assertEqual(mapping["IBL"]["VB"]["versionId"], cross.SOURCES["IBL"][1])
        registry = json.loads(cross.REGISTRY.read_text())
        del registry["datasets"][cross.DATASETS["VC"]]["session_paths"]
        self.assertEqual(json.loads((self.root / "historical-registry.json").read_text()), registry)
        manifest = json.loads((self.root / "eden-artifacts.json").read_text())
        self.assertEqual(len(manifest["inputs"]), 6)
        outputs = [out for out in manifest["outputs"] if out["kind"] == "embeddings"]
        self.assertEqual(len(outputs), 5)
        for out in outputs:
            receipt = json.loads((self.root / out["path"]).read_text())
            self.assertEqual(receipt["epoch"], out["epoch"])
            self.assertEqual(receipt["path"], str(self.store.path("collections", out["versionId"])))

    def test_plan_only_and_selected_source(self):
        self.launch("--sources", "IBL", "--plan-only")
        self.multi.extract_many.assert_not_called()
        self.assertFalse((self.root / "cross-sources.json").exists())
        plan = json.loads((self.root / "summary.json").read_text())
        self.assertEqual(list(plan["sources"]), ["IBL"])
        self.assertEqual(plan["sources"]["IBL"]["counts"], dict(sessions=1, units=7, unit_windows=14))

    def test_reject_changed_context_even_outside_five_area_cohort(self):
        folder = self.store.path("collections", cross.SOURCES["IBL"][1])
        path = folder / "VB/units.json"
        rows = json.loads(path.read_text())
        rows[-1]["probe_id"] = "other"
        cross.write_json(path, rows)
        with self.assertRaisesRegex(ValueError, "population"):
            self.launch("--sources", "VB")
        self.multi.extract_many.assert_not_called()

    def test_reject_changed_raw_window_before_extraction(self):
        self.registry.describe.side_effect = lambda ds, sid: dict(rows=self.rows[sid], intervals=[(1., 41.)])
        with self.assertRaisesRegex(ValueError, "Changed windows"):
            self.launch("--sources", "VC")
        self.multi.extract_many.assert_not_called()


if __name__ == "__main__":
    unittest.main()
