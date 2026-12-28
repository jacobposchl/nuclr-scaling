"""Offline checks for the seven-mouse Steinmetz pretraining baseline."""

from contextlib import nullcontext
import json
from pathlib import Path, PurePosixPath
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import h5py
from hydra import compose, initialize_config_dir
import numpy as np

with (patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}) if sys.platform == "win32"
      else nullcontext()):
    from scripts.run_steinmetz_pretraining import (
        CHECKPOINTS, PRESET, PROJECT, SOURCE, build_command, finish, make_registry, schedule,
    )
    from src.datasets.steinmetz_training import DATASET, TEST_MICE, TRAIN_MICE, preload, pretraining_split


class SteinmetzPretrainingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = dict(pairs_per_epoch=10011, **schedule(10011, 7, 50000))

    def test_published_subject_split(self):
        sessions = (PROJECT / "preprocess/steinmetz_2019/session_ids.txt").read_text().splitlines()
        heldout = json.loads((PROJECT / "configs/analyses/steinmetz_regions.json").read_text())["test_mice"]
        records = []
        for n, raw in enumerate(sessions):
            session = raw.lower().replace("-", "")
            records.append(dict(session=session, probe_files=[
                f"{session}_p{i}.h5" for i in range(2 + int(11 <= n < 18))]))
        split = pretraining_split(records, heldout, "fixture")
        probes = split["partitions"]["pretrain"][0]["sessions"]
        self.assertEqual(len(probes), 63)
        self.assertEqual({p.split("_")[0] for p in probes}, TRAIN_MICE)
        self.assertFalse(set(split["train_mice"]) & TEST_MICE)
        self.assertEqual(split["partitions"]["eval"], [])
        with self.assertRaisesRegex(ValueError, "held-out"):
            pretraining_split(records, ["cori"], "fixture")
        with self.assertRaisesRegex(ValueError, "recording"):
            pretraining_split(records + [records[-1]], heldout, "fixture")
        records[-1]["probe_files"][0] = records[0]["probe_files"][0]
        with self.assertRaisesRegex(ValueError, "probe file"):
            pretraining_split(records, heldout, "fixture")

    def test_cache_respects_gaps_and_exclusive_right_boundary(self):
        registry = make_registry(self.root, self.root / "registry.json")
        probe = "moniz_20170515_p0"
        (self.root / DATASET).mkdir()
        with h5py.File(registry.path(DATASET, probe), "w") as f:
            f.create_group("subject").attrs["id"] = "moniz"
            f["units/id"] = [b"u1", b"u2"]
            f["units/probe_id"] = [0, 0]
            f["units/brain_area"] = [b"VISa", b"VISp"]
            for key in ["domain", "spikes/domain"]:
                f[key + "/start"] = [0., 8.]
                f[key + "/end"] = [5., 48.]
            f["spikes/timestamps"] = [0., 2., 4., 8., 9., 27.5, 28., 45., 46.]
            f["spikes/unit_index"] = np.arange(9, dtype=np.uint32) % 2
        desc = registry.describe(DATASET, probe)
        ds = SimpleNamespace(_recordings={"p": (DATASET, probe, desc)}, registry=registry)
        with self.assertRaises(MemoryError):
            preload(ds, budget=1)
        result = preload(ds)
        self.assertEqual(result["events"], 9)
        self.assertFalse(desc["_spike_cache"][0].flags.writeable)
        data = registry.window(DATASET, probe, 8., 28., desc)
        np.testing.assert_array_equal(data.spikes.timestamps, [0., 1., 19.5])
        with self.assertRaisesRegex(ValueError, "gap"):
            registry.window(DATASET, probe, 1., 21., desc)
        desc["subject_id"] = "cori"
        with self.assertRaisesRegex(ValueError, "pretraining record"):
            preload(ds)

    def test_composed_recipe_and_schedule(self):
        self.assertEqual(self.plan["steps_per_epoch"], 120)
        self.assertEqual(self.plan["scheduled_steps"], 50040)
        self.assertEqual(self.plan["keep_epochs"], [83, 167, 250, 334, 417])
        with self.assertRaises(ValueError):
            schedule(10011, 8, 50000)
        path = PurePosixPath("/tmp/steinmetz")
        args = SimpleNamespace(root=path, artifact_root=path, deadline_unix=2000000000,
                               resume_run=None, micro_batch_size=7)
        cmd = build_command(args, path, path, self.plan)
        with initialize_config_dir(config_dir=str(PROJECT / "configs"), version_base="1.2"):
            cfg = compose(config_name=PRESET, overrides=cmd[cmd.index("--override") + 1::2])
        self.assertEqual(cfg.trainer._target_, "src.trainers.steinmetz_pretrainer.SteinmetzPreTrainer")
        self.assertEqual(cfg.loss.weighting, "positive_matches")
        self.assertEqual((cfg.batch_size, cfg.micro_batch_size, cfg.num_epochs), (84, 7, 417))
        self.assertEqual((cfg.seed, cfg.model.dim, cfg.model.ctx_duration), (42, 256, 20))
        self.assertEqual(cfg.keep_epochs, self.plan["keep_epochs"])
        self.assertEqual([t._target_ for t in cfg.train_transform.transforms],
                         ["src.transforms.unit_dropout.UnitDropout"])
        self.assertEqual(cfg.triton_kernels, "temporal")
        self.assertTrue(cfg.ckpt.save_last and cfg.compile_kernels)
        self.assertFalse(cfg.ckpt.resume or cfg.save_embs.enable)

    def test_resume_requires_matching_inputs_and_schedule(self):
        run, out = self.root / "run", self.root / "out"
        checkpoint = run / "checkpoints" / "prior" / "last.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.touch()
        out.mkdir()
        args = SimpleNamespace(root=self.root, artifact_root=self.root, deadline_unix=2000000000,
                               resume_run=run, micro_batch_size=7)
        for directory in (run, out):
            for name in ("registry.json", "split_manifest.json"):
                (directory / name).write_text("{}")
        status = dict(state="time_limit", last_completed_checkpoint=str(checkpoint),
                      micro_batch_size=7, target_epochs=417, steps_per_epoch=120)
        (run / "status.json").write_text(json.dumps(status))
        cmd = build_command(args, run, out, self.plan)
        self.assertEqual(cmd[-2:], ["--resume", str(checkpoint)])
        with self.assertRaisesRegex(ValueError, "Schedule mismatch"):
            build_command(args, run, out, dict(self.plan, target_epochs=500))
        (out / "split_manifest.json").write_text('{"changed":true}')
        with self.assertRaisesRegex(ValueError, "Changed training inputs"):
            build_command(args, run, out, self.plan)

    def test_deadline_and_final_receipts(self):
        run, out = self.root / "run", self.root / "out"
        run.mkdir()
        out.mkdir()
        last, index = run / "last.pt", run / "checkpoints.json"
        last.touch()
        plan = dict(self.plan, split={"manifest_sha256": "fixture"})
        status = dict(run_id="id", sessions={DATASET: 63}, last_completed_checkpoint=str(last),
                      checkpoint_inventory=str(index), steps_per_epoch=120)
        store = Mock()
        for epoch, state in [(1, "time_limit"), (417, "complete")]:
            status.update(completed_epochs=epoch, state=state, last_epoch={"train_step": 120 * epoch})
            (run / "status.json").write_text(json.dumps(status))
            if state == "complete":
                ids = {f"epoch:{n}": {"artifact_id": str(n)} for n in plan["keep_epochs"]}
                index.write_text(json.dumps(dict(checkpoints=ids)))
                cfg = dict(data_provenance={"split_manifest": plan["split"]}, seed=42, batch_size=84,
                           loss={"weighting": "positive_matches"}, triton_kernels="temporal")
                store.read.side_effect = lambda kind, cid, verify: {"recipe": {"training": dict(
                    completed_epochs=int(cid), train_step=int(cid) * 120, config=cfg, run_id="id")}}
                store.checkpoint_path.return_value = run / "immutable.pt"
            finish(store, run, out, plan)
            summary = json.loads((out / "summary.json").read_text())
            artifacts = json.loads((out / "eden-artifacts.json").read_text())
            self.assertEqual(summary["state"], state)
            self.assertEqual(artifacts["inputs"][0]["collectionId"], SOURCE)
            if state == "time_limit":
                self.assertEqual(artifacts["outputs"], [])
                self.assertIsNone(summary["checkpoint_id"])
            else:
                self.assertEqual(summary["checkpoint_id"], "417")
                self.assertEqual(len(artifacts["outputs"]), 5)
                self.assertEqual(artifacts["outputs"][-1]["collectionId"], CHECKPOINTS)


if __name__ == "__main__":
    unittest.main()
