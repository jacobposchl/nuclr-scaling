"""Exercise the CCF queue and the Linux worker path without a dataset or GPU."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import run_zen_vb_ccf as ccf


class PaperCCFTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.store = ccf.ArtifactStore(self.root / "store")
        self.cache = self.root / "cache.pt"
        self.cache.write_bytes(b"test cache")
        self.embedding = dict(kind="zen_cache", sha256=ccf.file_digest(self.cache), path=str(self.cache))
        self.recipe = dict(operation="zen_decoder_training", run_id="control", embedding=self.embedding)
        self.previous = dict(seed=42, unit_encoder=dict(embs_path=str(self.cache)))

    def baseline(self):
        with self.store.build("analyses", self.recipe) as (stage, analysis):
            ccf.atomic_json(stage / "embeddings.json", self.embedding)
            ccf.atomic_json(stage / "protocol.json", {"recording_counts": {"train": 73, "val": 15, "test": 15}})
            (stage / "config.yaml").write_text(json.dumps(self.previous))
        return dict(id=analysis, path=str(self.store.path("analyses", analysis)), run_id="control")

    def test_reference_requires_exact_cache_and_baseline(self):
        published = self.baseline()
        args = (self.store, published["id"], published, self.previous, self.embedding)
        self.assertEqual(ccf.paper_cache(*args), str(self.cache))
        with self.assertRaisesRegex(ValueError, "reference analysis"):
            ccf.paper_cache(self.store, "0" * 64, *args[2:])
        with self.assertRaisesRegex(ValueError, "seed-42"):
            ccf.paper_cache(*args[:3], dict(self.previous, seed=43), self.embedding)
        self.cache.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "cache differs"):
            ccf.paper_cache(*args)

    def test_paper_pair_validates_trains_and_publishes_without_collection(self):
        self.check_paper_pair("reward")

    def test_running_speed_pair_inherits_task_and_reports_r2(self):
        self.check_paper_pair("running_speed")

    def check_paper_pair(self, task):
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
        import torch

        with initialize_config_dir(version_base="1.2", config_dir=str(ccf.PROJECT / "configs")):
            cfg = compose(config_name="train_zen_vb", overrides=[f"task={task}", "unit_encoder=zen_vb_paper",
                f"unit_encoder.embs_path={self.cache}", f"artifact_root={self.store.root}",
                f"data_root={self.root}", f"output_dir={self.root}"])
        self.previous = OmegaConf.to_container(cfg, resolve=True)
        published = self.baseline()
        baseline = self.root / "baseline"
        ccf.atomic_json(baseline / "published_results.json", published)
        (baseline / "exit_code").write_text("0")
        args = SimpleNamespace(paper_reference=published["id"], ccf_artifact="b" * 64, local=True)
        coords = dict(artifact_id=args.ccf_artifact, coverage={"test": {"usable": 10}})
        protocol = json.loads((Path(published["path"]) / "protocol.json").read_text())
        calls = []

        def start(command, **kwargs):
            calls.append(command)
            if "scripts/validate_zen_decoder.py" in command:
                self.assertEqual(command[command.index("--task")+1], task)
                self.assertEqual(command[command.index("--embeddings")+1], "zen_vb_paper")
                self.assertEqual(command[command.index("--embedding-cache")+1], str(self.cache))
                self.assertNotIn("--collection-id", command)
                self.assertEqual(command[command.index("--ccf-artifact")+1], args.ccf_artifact)
                folder = Path(command[command.index("--output")+1])
                ccf.atomic_json(folder / "validation.json", dict(status="passed", task=task, embedding_source=self.embedding,
                    batches={s: dict(queries=96, samples=2) for s in ("train", "val", "test")},
                    ccf=coords, zen_reference_behavior=True, reward_protocol="change_aligned", context_window=.8,
                    batch_size=128, num_workers=25, persistent_workers=True, split_counts=protocol["recording_counts"]))
            else:
                self.assertIn("train_zen_vb_ccf", command)
                self.assertIn(f"task={task}", command)
                self.assertIn("unit_encoder=zen_vb_paper", command)
                self.assertIn(f"unit_encoder.embs_path={self.cache}", command)
                self.assertIn(f"ccf.artifact_id={args.ccf_artifact}", command)
                self.assertIn("seed=42", command)
                folder = self.root / "out/paper42"
                results = folder / "results"
                ccf.atomic_json(folder / "published_results.json", dict(run_id="paired", path=str(results)))
                ccf.atomic_json(results / "protocol.json", protocol)
                ccf.atomic_json(results / "embeddings.json", self.embedding)
                ccf.atomic_json(results / "ccf.json", coords)
                ccf.atomic_json(results / "best.json", dict(best_epoch_1based=2, best_val_metric=.8, best_test_metric=.7))
                checkpoint = folder / "checkpoints/paired/best.pt"
                checkpoint.parent.mkdir(parents=True)
                torch.save(dict(epoch=1, train_step=2, cfg=dict(self.previous, ccf=coords),
                           embedding_provenance=self.embedding, decoder_protocol=protocol, ccf_provenance=coords), checkpoint)
            return SimpleNamespace(pid=1, wait=lambda: 0)

        # Leave subprocess available to libraries that inspect the platform on import.
        with patch.object(ccf, "verify_source"), patch.object(ccf, "subprocess", wraps=subprocess) as child:
            child.Popen.side_effect = start
            result = ccf.run_pair(args, self.root / "out", baseline, None)
        self.assertEqual(len(calls), 2)
        self.assertEqual(result["state"], "complete")
        self.assertEqual(result["task"], task)
        metric = "r2" if task == "running_speed" else "balanced_accuracy"
        self.assertEqual(result[f"validation_{metric}"], .8)
        self.assertEqual(result[f"test_{metric}"], .7)
        if task == "running_speed":
            self.assertNotIn("test_balanced_accuracy", result)
        self.assertEqual(result["embedding_sha256"], self.embedding["sha256"])
        manifest = self.store.read("checkpoints", result["selected_checkpoint"])
        self.assertEqual(manifest["parents"], [dict(kind="analyses", id=args.ccf_artifact)])
        self.assertEqual(manifest["recipe"]["training"]["embedding"], self.embedding)


class CCFQueueTests(unittest.TestCase):
    def test_worker_socket_under_long_job_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Eden's TMPDIR may itself already exceed the 77-byte test threshold.
            deep = Path(tmp) / ("a" * max(1, 76 - len(os.fsencode(tmp))))
            deep.mkdir()
            with patch.dict(os.environ, TMPDIR=str(deep)):
                with ccf.stage_environment() as env:
                    subprocess.run([sys.executable, "-c",
                        "from multiprocessing.connection import Listener\n"
                        "with Listener(family='AF_UNIX') as listener:\n"
                        "    print(listener.address)"], check=True, env=env, capture_output=True)
                self.assertEqual(os.environ["TMPDIR"], str(deep))
                self.assertFalse(Path(env["TMPDIR"]).exists())

    def test_short_scratch_path_is_unchanged(self):
        with patch.dict(os.environ, TMPDIR="/tmp"), ccf.stage_environment() as env:
            self.assertEqual(env["TMPDIR"], "/tmp")

    def test_sequential_baselines_and_preserve_finished_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for epoch in (5, 10, 30):
                folder = root / f"e{epoch}"
                folder.mkdir()
                (folder / "exit_code").write_text("0")
                (folder / "published_results.json").write_text(json.dumps({"id": f"baseline{epoch}"}))
            output = root / "out"
            argv = ["queue", "--local", "--root", str(output), "--ccf-artifact", "coords",
                    "--baseline", str(root), "--epochs", "5", "10", "30"]
            first = dict(encoder_epoch=5, collection_id="collection", run_id="decoder",
                         results="result", selected_checkpoint="best", selected_decoder_epoch=20,
                         validation_balanced_accuracy=.86, test_balanced_accuracy=.85)
            with (patch("sys.argv", argv),
                  patch.object(ccf, "run_pair", side_effect=[first, ValueError("invalid pair")]) as run):
                with self.assertRaisesRegex(ValueError, "invalid pair"):
                    ccf.main()
                self.assertEqual([c.args[2] for c in run.call_args_list], [root / "e5", root / "e10"])
                self.assertEqual([c.args[4:] for c in run.call_args_list],
                                 [(5, "baseline5"), (10, "baseline10")])
                self.assertEqual(json.loads((output / "completed.json").read_text()), [first])
                with self.assertRaises(FileExistsError):
                    ccf.main()
                self.assertEqual(run.call_count, 2)

    def test_eden_rejects_source_changes(self):
        with patch.object(ccf.subprocess, "check_output", side_effect=["revision", b" M train.py"]):
            with self.assertRaisesRegex(RuntimeError, "checkout changed"):
                ccf.verify_source("revision")

    def test_single_run_still_accepts_original_arguments(self):
        argv = ["ccf", "--local", "--baseline", "e20", "--root", "out", "--ccf-artifact", "coords"]
        with patch("sys.argv", argv), patch.object(ccf, "run_pair") as run:
            ccf.main()
            self.assertEqual(run.call_args.args[1:3], (Path("out").resolve(), Path("e20").resolve()))
            self.assertTrue(run.call_args.args[0].local)


if __name__ == "__main__":
    unittest.main()
