"""CPU-only checks for the VB progress runner, including historical Hydra settings."""
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import run_zen_vb_progress as sweep


class VBProgressTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cli = ["--output-dir", temp.name, "--artifact-root", temp.name, "--data-root", temp.name,
                    "--ccf-artifact", "a" * 64, "--checkpoint", "init-s42", "b" * 64, __file__, "c" * 64]
        self.args = sweep.parse_args(self.cli)

    def test_schedule(self):
        for label, (run, epoch, step) in sweep.SCHEDULE.items():
            meta = dict(run_id=run, completed_epochs=epoch, train_step=step, config={"seed": 42},
                        checkpoint_role="synthetic_initialization" if not epoch else "epoch")
            sweep.check_schedule(label, meta)
            for field, wrong in [("completed_epochs", epoch + 1), ("config", {"seed": 43}),
                                 ("train_step", step + 1), ("run_id", "other")]:
                with self.assertRaises(ValueError):
                    sweep.check_schedule(label, {**meta, field: wrong})
        with self.assertRaises(ValueError):
            sweep.check_schedule("init-s42", dict(run_id="nuclr-init-s42", completed_epochs=0,
                                                 train_step=0, config={"seed": 42}))

    def priority_args(self):
        cli = self.cli[:-5]
        for i, label in enumerate(sweep.PRIORITY, start=1):
            cli.extend(["--checkpoint", label, str(i) * 64, __file__, "b" * 64])
        return cli + ["--reuse-reward", "vb-e112-s43", "d" * 64, "--reuse-reward", "vb-e112-s44", "e" * 64]

    def test_priority_schedule(self):
        for label, (run, epoch, step, seed) in sweep.PRIORITY.items():
            meta = dict(run_id=run, completed_epochs=epoch, train_step=step, config={"seed": seed})
            sweep.check_schedule(label, meta)
            with self.assertRaises(ValueError):
                sweep.check_schedule(label, {**meta, "config": {"seed": 42}})
        cli = self.priority_args()
        for invalid in (cli[:-3], cli[:-1] + ["d" * 64], cli + ["--tasks", "reward"],
                        cli[:8] + cli[13:18] + cli[8:13] + cli[18:]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                sweep.parse_args(invalid)

    def test_priority_runs_only_missing_fits(self):
        args = sweep.parse_args(self.priority_args())
        entries = {label: dict(epoch=e, checkpoint_id=label, encoder_cohort="joint_inductive")
                   for label, (_, e, _, _) in sweep.PRIORITY.items()}
        rewards = {label: dict(collection_id=label, analysis_id=aid) for label, aid in args.reuse_reward}
        with (patch.object(sweep, "prepare_inputs", return_value=entries),
              patch.object(sweep, "reuse_rewards", return_value=rewards),
              patch.object(sweep, "verify_extraction", return_value={"collection_id": "d" * 64}),
              patch.object(sweep, "verify_result", return_value={"analysis_id": "e" * 64}) as verify,
              patch("src.utils.run_resources.check_free_storage"),
              patch.object(sweep.subprocess, "run") as launch, contextlib.redirect_stdout(io.StringIO())):
            sweep.run(args)
        status = sweep.read(self.root / "sweep/queue-status.json")
        self.assertEqual((status["state"], status["total"], status["reused"]), ("completed", 22, rewards))
        self.assertEqual(launch.call_count, 22 + 4)
        fits = [(r["label"], r["task"], r["ccf"]) for r in status["completed"]]
        self.assertEqual(fits, [(label, task, ccf) for label in entries for task in sweep.TASKS
                                for ccf in (False, True) if ccf or task != "reward" or label not in rewards])
        self.assertTrue(all("e14" not in label for label, _, _ in fits[:14]))
        self.assertTrue(all("e14" in label for label, _, _ in fits[14:]))
        for i in (0, 3):
            self.assertEqual(verify.call_args_list[i].args[-1], rewards[fits[i][0]])

    def test_invalid_labels_and_duplicates(self):
        for label in ("../vb", "vb-e30", "joint-e41", "init-s42"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                sweep.parse_args(self.cli + ["--checkpoint", label, "d" * 64, __file__, "e" * 64])

    def test_hydra_fits(self):
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf

        store = SimpleNamespace(root=self.root)
        for task in sweep.TASKS:
            for ccf in (False, True):
                cmd = sweep.train_command(store, self.args, "b" * 64, task, ccf, self.root / "fit")
                with initialize_config_dir(version_base="1.2", config_dir=str(sweep.PROJECT / "configs")):
                    cfg = OmegaConf.to_container(compose(config_name=cmd[2], overrides=cmd[3:]), resolve=True)
                self.assertEqual(cfg["task"], task)
                self.assertEqual(cfg["dataset"]["task"], task)
                self.assertEqual(cfg["dataset"]["reward_protocol"], "change_aligned")
                self.assertEqual(cfg["dataset"]["context_window"], .8)
                self.assertEqual((cfg["seed"], cfg["num_workers"], cfg["batch_size"]), (42, 25, 128))
                self.assertTrue(cfg["persistent_workers"] and cfg["zen_reference_behavior"])
                self.assertEqual((cfg["num_epochs"], cfg["early_stopping"]["patience"]), (30, 10))
                ckpt = cfg["ckpt"]
                self.assertTrue(ckpt["metrics_only"])
                self.assertFalse(ckpt["save_last"] or ckpt["publish_best"] or ckpt["every_n_epochs"])
                if ccf:
                    self.assertEqual(cfg["decoder"]["ccf_wavelengths_um"], sweep.BANDS)
                    self.assertEqual(cfg["ccf"]["artifact_id"], "a" * 64)
                else:
                    self.assertNotIn("ccf", cfg)

    def test_validation_selection_and_recording_checks(self):
        splits = {s: [f"{s}-{i}" for i in range(15)] for s in ("val", "test")}
        best = dict(best_epoch_1based=2, best_val_metric=.8, best_test_metric=.2)
        path = self.root / "best.json"
        path.write_text(json.dumps(best))
        for epoch in range(1, 13):
            for split in splits:
                value = (.8 if epoch <= 2 else .75) if split == "val" else (.2 if epoch == 2 else .9)
                metrics = {name: dict.fromkeys(splits[split], value) for name in sweep.TASKS.values()}
                means = {f"{split}/avg_{name}": value for name in metrics}
                (self.root / f"{split}_epoch_{epoch:03d}.json").write_text(json.dumps(
                    dict(split=split, epoch=epoch, per_recording=metrics, means=means)))
        for task in sweep.TASKS:
            self.assertEqual(sweep.verify_selection(self.root, splits, task, 12), best)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            sweep.verify_selection(self.root, splits, "reward", 11)
        path.write_text(json.dumps(dict(best_epoch_1based=1, best_val_metric=.8, best_test_metric=.9)))
        with self.assertRaisesRegex(ValueError, "validation"):
            sweep.verify_selection(self.root, splits, "reward", 11)
        path.write_text(json.dumps(best))
        splits["test"][2] = "unexpected"
        with self.assertRaisesRegex(ValueError, "recording"):
            sweep.verify_selection(self.root, splits, "running_speed", 12)

    def test_progress_and_failure(self):
        entries = {"init-s42": dict(epoch=0, checkpoint_id="b" * 64, encoder_cohort="vb_only")}
        queue = self.root / "sweep/queue-status.json"
        with (patch.object(sweep, "prepare_inputs", return_value=entries),
              patch.object(sweep, "verify_extraction", return_value={"collection_id": "d" * 64}),
              patch.object(sweep, "verify_result", return_value={"analysis_id": "e" * 64}),
              patch("src.utils.run_resources.check_free_storage"),
              patch.object(sweep.subprocess, "run") as launch, contextlib.redirect_stdout(io.StringIO())):
            sweep.run(self.args)
            status = sweep.read(queue)
            self.assertEqual((status["state"], status["total"]), ("completed", 4))
            self.assertEqual(launch.call_count, 5)
            self.assertEqual([(r["task"], r["ccf"]) for r in status["completed"]],
                             [(t, c) for t in sweep.TASKS for c in (False, True)])
            with self.assertRaises(FileExistsError):
                sweep.run(self.args)
            self.args.output_dir = self.root / "second"
            launch.side_effect = RuntimeError("simulated stage failure")
            with self.assertRaisesRegex(RuntimeError, "stage failure"):
                sweep.run(self.args)
            status = sweep.read(self.args.output_dir / "sweep/queue-status.json")
            self.assertEqual((status["state"], status["current"]), ("failed", "extract-init-s42"))
            self.assertFalse(status["completed"])


if __name__ == "__main__":
    unittest.main()
