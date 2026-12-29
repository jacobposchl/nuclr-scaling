"""Check exact extraction provenance and probe outputs without GPU access."""

from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

from scripts import evaluate_steinmetz_single as runner


class SteinmetzSingleTest(unittest.TestCase):
    def setUp(self):
        plan = runner.SPEC.parents[1] / "extraction/steinmetz_single_50k.json"
        self.entries = json.loads(plan.read_text())["checkpoints"]
        inputs = [dict(collectionId=runner.DATA, versionId=runner.DATA_SHA)]
        outputs = []
        for i in self.entries:
            inputs.append(dict(collectionId="nuclr-checkpoints-" + i["run_id"],
                               versionId=i["checkpoint_id"]))
            outputs.append(dict(collectionId=runner.EMBEDDINGS, versionId=runner.TARGETS[i["family"]],
                                seed=42, epoch=i["epoch"], step=i["step"]))
        self.manifest = dict(inputs=inputs, outputs=outputs[::-1])

    def test_reject_mismatched_inputs_and_versions(self):
        runner.verify_extraction(self.entries, self.manifest)
        for group, key, value in (("inputs", "versionId", "wrong"), ("outputs", "seed", 43),
                                  ("outputs", "versionId", runner.TARGETS["vb-only"])):
            with patch.dict(self.manifest[group][0], {key: value}), self.assertRaises(ValueError):
                runner.verify_extraction(self.entries, self.manifest)
        self.manifest["outputs"].pop()
        with self.assertRaises(ValueError):
            runner.verify_extraction(self.entries, self.manifest)

    def test_matched_evaluation_and_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / runner.EXTRACTION_JOB / "output"
            source.mkdir(parents=True)
            (source / "eden-artifacts.json").write_text(json.dumps(self.manifest))
            output = root / "results"

            def evaluate(store, entry, aid, spec, processed, folder, joint):
                self.assertEqual(aid, runner.TARGETS[entry["family"]])
                self.assertEqual(joint, root / runner.JOINT_JOB / "output/predictions-42-14.csv.gz")
                for name in ("heads.npz", "predictions.csv.gz"):
                    (folder / name).write_bytes((aid + name).encode())
                return dict(**entry, target_id=aid, scores={})

            argv = ["run", "--store", tmp, "--processed", tmp, "--runs", tmp]
            with (patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}) if sys.platform == "win32"
                  else nullcontext(), patch.object(sys, "argv", argv),
                  patch.dict(os.environ, EDEN_OUTPUT_DIR=str(output)), patch.object(runner, "evaluate", evaluate)):
                runner.main()
            results = json.loads((output / "summary.json").read_text())["conditions"]
            self.assertEqual([r["family"] for r in results], ["vb-only", "vc-only", "ibl-only"])
            manifest = json.loads((output / "eden-artifacts.json").read_text())
            self.assertEqual({i["versionId"] for i in manifest["inputs"]},
                             {runner.DATA_SHA, *runner.TARGETS.values()})
            self.assertEqual(len({r["path"] for r in manifest["outputs"]}), 7)
            self.assertTrue(all((output / r["path"]).is_file() for r in manifest["outputs"]))
