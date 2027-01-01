"""Exercise the E424 source extraction with synthetic complete and reduced shards."""

from contextlib import nullcontext
import json
import os
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

from tests import test_steinmetz_cross_sources as fixtures

with (patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}) if sys.platform == "win32"
      else nullcontext()):
    from scripts import extract_steinmetz_e424_sources as job
    from scripts import steinmetz_source_probe as probe


class E424SourceTests(unittest.TestCase):
    def setUp(self):
        f = self.fixture = fixtures.CrossSourceTests()
        self.addCleanup(f.doCleanups)
        f.setUp()
        self.root = f.root
        f.store.checkpoint_path.return_value = self.root / "encoder.pt"
        f.recipes[job.ENTRY["checkpoint_id"]] = dict(training=dict(
            config=dict(seed=42), run_id="6ryqx3eg", completed_epochs=424, train_step=50032))

    def launch(self):
        f = self.fixture
        with (patch.dict(os.environ, EDEN_OUTPUT_DIR=str(self.root)),
              patch.object(sys, "argv", ["extract", "--store", str(self.root)]),
              patch.dict(sys.modules, {"src.artifacts.multi_extract": f.multi}),
              patch.dict(probe.EXPECTED, dict.fromkeys(job.cross.DATASETS, (1, 1, 1, 1, 1))),
              patch.object(job.cross, "SPLIT", f.split),
              patch.object(job.cross, "ArtifactStore", return_value=f.store),
              patch.object(job.cross, "AllenRegistry", return_value=f.registry)):
            job.main()

    def test_three_pinned_collections_and_historical_vc(self):
        self.launch()
        mapping = json.loads((self.root / "cross-sources.json").read_text())
        summary = json.loads((self.root / "summary.json").read_text())
        manifest = json.loads((self.root / "eden-artifacts.json").read_text())
        self.assertEqual(summary["collections"], mapping)
        self.assertEqual(set(mapping), {"Steinmetz"})
        self.assertEqual(set(mapping["Steinmetz"]), {"VB", "VC", "IBL"})
        self.assertEqual(len({r["versionId"] for r in manifest["outputs"]}), 5)
        self.assertEqual(len(manifest["inputs"]), 4)
        self.assertIn(dict(collectionId="nuclr-steinmetz-only-s42-50k-checkpoints",
                           versionId=job.ENTRY["checkpoint_id"]), manifest["inputs"])
        self.assertEqual(self.fixture.multi.extract_many.call_count, 3)
        for call in self.fixture.multi.extract_many.call_args_list:
            config = call.args[0]
            item, = config["checkpoints"]
            self.assertEqual({k: item[k] for k in job.ENTRY}, job.ENTRY)
            self.assertEqual((config["step_seconds"], config["output"]), (20., "unit_mean"))
        for out in manifest["outputs"]:
            if out["kind"] == "metadata":
                self.assertEqual(out["versionId"], job.file_digest(self.root / out["path"]))
                continue
            receipt = json.loads((self.root / out["path"]).read_text())
            name = receipt["source"]
            self.assertEqual(mapping["Steinmetz"][name],
                             dict(collectionId=job.cross.OUTPUTS, versionId=receipt["collection_id"]))
            self.assertEqual(out["versionId"], receipt["collection_id"])
            self.assertEqual(receipt["reference_id"], job.cross.SOURCES[name][1])
            self.assertEqual(receipt["sessions"], 2 if name == "VC" else 1)
            self.assertEqual(receipt["assignment_sha256"], summary["sources"][name]["reference"]["assignment_sha256"])
        vc = summary["sources"]["VC"]
        self.assertEqual(vc["reference"]["flagged_session"]["positive"], 0)
        self.assertIn(job.cross.FLAGGED, vc["selected"])

    def test_reject_wrong_run_before_inference(self):
        self.fixture.recipes[job.ENTRY["checkpoint_id"]]["training"]["run_id"] = "wrong"
        with self.assertRaisesRegex(ValueError, "Checkpoint metadata mismatch"):
            self.launch()
        self.fixture.multi.extract_many.assert_not_called()

    def test_reject_changed_context_before_receipting(self):
        def changed(config, **options):
            result, = self.fixture.extract(config, **options)
            path = self.fixture.store.path("collections", result["collection_id"]) / "VB/units.json"
            rows = json.loads(path.read_text())
            rows[-1]["firing_rate_hz"] += 1
            job.write_json(path, rows)
            return [result]

        self.fixture.multi.extract_many.side_effect = changed
        with self.assertRaisesRegex(ValueError, "population, rates or windows"):
            self.launch()
        self.assertFalse((self.root / "eden-artifacts.json").exists())


if __name__ == "__main__":
    unittest.main()
