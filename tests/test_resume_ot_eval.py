"""Synthetic paired resumption with the same immutable markers as multi_extract."""
from contextlib import nullcontext
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import h5py
import numpy as np


# On Windows the tests exercise real hard links and payloads, with the Linux
# advisory lock mocked. No model, CUDA runtime or dataset is needed.
with (patch.dict(sys.modules, {"fcntl": Mock(LOCK_SH=1, LOCK_NB=4)}) if sys.platform == "win32"
      else nullcontext()):
    from src.artifacts import resume_ot_eval as resume
    from src.artifacts.store import ArtifactStore, file_digest, write_json


class ResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.old = Path(tmp.name) / "old"
        self.new = Path(tmp.name) / "new"
        self.old.mkdir()
        self.new.mkdir()
        (self.old / "runner.lock").touch()
        self.selection = [dict(dataset_id="vb", session_id=str(i), split="pretrain") for i in range(3)]
        self.store = ArtifactStore(tmp.name)
        self.old_plan = self.plan("a", "b")
        self.new_plan = self.plan("c", "d")
        write_json(self.old / "plan.json", self.old_plan)
        for i, item in enumerate(self.selection):
            for j, e in enumerate(self.old_plan["collections"]):
                name = f"session-{i:05d}"
                folder = self.old / e["collection_id"] / name
                if i == 2 and j == 1:
                    folder.with_suffix(".partial").mkdir()
                    continue
                folder.mkdir(parents=True)
                write_json(folder / "units.json", [
                    dict(**item, unit_uid=f"{i}-{k}", subject_uid="mouse", firing_rate_hz=1.) for k in range(2)])
                write_json(folder / "windows.json", [dict(index=0, start=0., end=20.)])
                with h5py.File(folder / "embeddings.h5", "w") as h:
                    h["unit_mean"] = np.full((2, 256), j, dtype=np.float32)
                    h["observation_count"] = np.ones(2, dtype=int)
                    g = h.create_group("mixing")
                    for key in ("full", "gabors", "matched_spontaneous", "flashes", "active", "passive"):
                        g.create_dataset(key, data=np.full((2, 256), j)).attrs["windows"] = 1
                self.write_marker(folder, dict(item, shard=name, units=2, windows=1))

    def write_marker(self, folder, summary):
        checksums = {k: file_digest(folder / k) for k in resume.PAYLOADS}
        write_json(folder / "complete.json", dict(files=checksums, summary=summary))

    def plan(self, src, driver):
        entries = []
        for i, label in enumerate(("joint", "ot")):
            cid = str(i) * 64
            recipe = dict(checkpoint_id=cid, selection=copy.deepcopy(self.selection),
                          implementation=dict(source_sha256=src * 64, packages=dict(torch="2.9")),
                          extra_means=dict(driver=driver * 64, datasets=["vb"], stride=10))
            entries.append(dict(label=label, checkpoint_id=cid, recipe=recipe,
                                collection_id=self.store.identity("collections", recipe)))
        return dict(collections=entries)

    def run_adoption(self, minimum=2, src="a", driver="b"):
        with patch.object(resume, "MIN_PAIRS", minimum):
            return resume.adopt(self.old, self.new, self.new_plan, self.selection, src * 64, driver * 64)

    def test_verified_prefix_hard_links_and_trailing_one_sided_ignored(self):
        before = {p: file_digest(p) for p in self.old.rglob("*") if p.is_file()}
        summaries = self.run_adoption()
        self.assertEqual([s["session_id"] for s in summaries], ["0", "1"])
        self.assertEqual(before, {p: file_digest(p) for p in self.old.rglob("*") if p.is_file()})
        for orig, dest in zip(self.old_plan["collections"], self.new_plan["collections"]):
            new = self.new / dest["collection_id"]
            self.assertEqual(sorted(p.name for p in new.iterdir()), ["session-00000", "session-00001"])
            for file in new.rglob("*"):
                if file.is_file():
                    self.assertTrue(file.samefile(self.old / orig["collection_id"] / file.relative_to(new)))
        with self.assertRaisesRegex(ValueError, "not fresh"):
            self.run_adoption()

    def test_missing_pair_or_corrupt_payload_publishes_nothing(self):
        self.assertEqual(resume.MIN_PAIRS, 161)
        with self.assertRaisesRegex(ValueError, "Only 2"):
            self.run_adoption(161)
        target = self.old / self.old_plan["collections"][1]["collection_id"] / "session-00001"
        (target / "embeddings.h5").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            self.run_adoption()
        self.assertFalse(list(self.new.iterdir()))

    def test_invalid_revision_or_recipe_is_rejected(self):
        for src, driver in (("f", "b"), ("a", "f")):
            with self.assertRaisesRegex(ValueError, "pinned"):
                self.run_adoption(src=src, driver=driver)
        changed = self.old_plan["collections"][1]
        changed["recipe"]["extra_means"]["stride"] = 20
        write_json(self.old / "plan.json", self.old_plan)
        with self.assertRaisesRegex(ValueError, "identity"):
            self.run_adoption()
        changed["collection_id"] = self.store.identity("collections", changed["recipe"])
        write_json(self.old / "plan.json", self.old_plan)
        with self.assertRaisesRegex(ValueError, "recipes"):
            self.run_adoption()
        self.assertFalse(list(self.new.iterdir()))

    def test_matching_but_misidentified_units_are_rejected(self):
        for entry in self.old_plan["collections"]:
            folder = self.old / entry["collection_id"] / "session-00000"
            rows = json.loads((folder / "units.json").read_text())
            rows[0]["session_id"] = "other"
            write_json(folder / "units.json", rows)
            self.write_marker(folder, json.loads((folder / "complete.json").read_text())["summary"])
        with self.assertRaisesRegex(ValueError, "unit identities"):
            self.run_adoption()
        self.assertFalse(list(self.new.iterdir()))

    def test_busy_lock_or_incomplete_marker_is_rejected(self):
        with patch.object(resume.fcntl, "flock", side_effect=BlockingIOError):
            with self.assertRaises(BlockingIOError):
                self.run_adoption()
        folder = self.old / self.old_plan["collections"][1]["collection_id"] / "session-00000"
        marker = json.loads((folder / "complete.json").read_text())
        del marker["files"]["windows.json"]
        write_json(folder / "complete.json", marker)
        with self.assertRaisesRegex(ValueError, "completion marker"):
            self.run_adoption()
        self.assertFalse(list(self.new.iterdir()))


if __name__ == "__main__":
    unittest.main()
