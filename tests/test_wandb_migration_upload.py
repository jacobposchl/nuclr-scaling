"""Metadata-only migration checks; no SDK initialization or network."""
import json
from pathlib import Path
import tempfile
import unittest

from scripts.upload_wandb_migration import artifact_projects, clean, freeze_histories, histories, select_inventory, should_upload
from scripts.prepare_wandb_migration import Inventory


class UploadTests(unittest.TestCase):
    def test_legacy_upload_switch_is_rejected_before_reading_the_inventory(self):
        from scripts import upload_wandb_migration as migration
        from contextlib import redirect_stderr
        from io import StringIO
        from unittest.mock import patch

        with patch("sys.argv", ["upload_wandb_migration.py", "--upload"]), \
                patch.object(migration, "read") as read, redirect_stderr(StringIO()), \
                self.assertRaises(SystemExit) as error:
            migration.main()
        self.assertEqual(error.exception.code, 2)
        read.assert_not_called()

    def test_reports_require_inventory_and_ledger_from_same_directory(self):
        from scripts import upload_wandb_migration as migration
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            new, old = Path(tmp) / "current", Path(tmp) / "historical"
            for directory in (new, old):
                directory.mkdir()
            (new / "inventory.json").touch()
            (old / "upload_ledger.json").touch()
            with patch.multiple(migration, REPORTS=new, LEGACY=old):
                self.assertEqual(migration.migration_directory(), new)
                with self.assertRaises(FileNotFoundError):
                    migration.migration_directory(with_ledger=True)
                (old / "inventory.json").touch()
                self.assertEqual(migration.migration_directory(with_ledger=True), old)
                (new / "upload_ledger.json").touch()
                self.assertEqual(migration.migration_directory(with_ledger=True), new)

    def test_retry_does_not_shift_history_when_source_keeps_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "epochs.jsonl"
            source.write_text('{"epoch":1,"mean_loss":2}\n')
            record = {"kind":"nuclr_pretrain","epoch_history":{"path":"epochs.jsonl"}}
            first = freeze_histories(root, record, root / "snapshot")
            source.write_text('{"epoch":1,"mean_loss":2}\n{"epoch":2,"mean_loss":1}\n')
            second = freeze_histories(root, record, root / "snapshot")
            self.assertEqual(list(histories(root, first)), list(histories(root, second)))
            self.assertEqual(len(list(histories(root, second))), 1)

    def test_workflow_purpose_routes_smoke_outputs_not_all_small_collections(self):
        data = {"target":{"project":"research", "sandbox_project":"sandbox"}, "runs":[],
            "artifacts":[{"id":"small-science", "label":"Small cohort"}, {"id":"smoke", "label":"E10"}],
            "workflows":[{"source":"artifacts/extraction_runs/model-smoke", "planned_artifact_ids":["smoke"]}]}
        self.assertEqual(artifact_projects(data), {"small-science":"research", "smoke":"sandbox"})

    def test_no_tensor_or_large_neuron_payload_is_uploaded(self):
        for name, size in [("weights.pt", 1), ("embeddings.h5", 1),
                           ("cohort.json", 100_000_000), ("session-1/units.json", 100)]:
            self.assertFalse(should_upload(name, size))
        self.assertTrue(should_upload("results.csv", 1000))
        self.assertTrue(should_upload("figure.png", 1000))

    def test_missing_numbers_and_credentials(self):
        self.assertEqual(clean({"loss": float("nan"), "wandb": {"api_key": "private"}}),
                         {"loss": None, "wandb": {"api_key": "[REDACTED]"}})

    def test_histories_keep_original_step_and_epoch_axes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "steps.jsonl").write_text('{"train_step":5,"epoch":1,"loss":2.5}\n')
            (root / "epochs.jsonl").write_text('{"train_step":10,"epoch":1,"mean_loss":2.0}\n')
            rows = list(histories(root, {"kind":"nuclr_pretrain",
                "step_history":{"path":"steps.jsonl"}, "epoch_history":{"path":"epochs.jsonl"}}))
            self.assertEqual(rows[0]["optimizer_step"], 5)
            self.assertEqual(rows[1]["training_epoch"], 1)
            self.assertEqual(rows[1]["epoch/mean_loss"], 2.0)

    def test_malformed_middle_of_history_is_not_silently_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "epochs.jsonl"
            path.write_text('{"epoch":1}\nbroken\n{"epoch":2}\n')
            record = {"kind":"nuclr_pretrain","epoch_history":{"path":"epochs.jsonl"}}
            with self.assertRaises(ValueError):
                list(histories(Path(tmp), record))
            path.write_text('{"epoch":1}\n{"epoch":')
            self.assertEqual(len(list(histories(Path(tmp), record))), 1)

    def test_pilot_includes_transitive_coordinate_parents(self):
        artifacts = [{"id":"cp", "parents":[]}, {"id":"emb", "parents":[{"id":"cp"}]},
                     {"id":"ccf", "parents":[{"id":"emb"}]}, {"id":"other", "parents":[]}]
        run = {"id":"decoder", "coordinate_artifact_id":"ccf"}
        data = {"runs":[run], "artifacts":artifacts,
                "pilot":{"run_ids":["decoder"], "artifact_ids":[]}}
        _, selected = select_inventory(data, True)
        self.assertEqual({a["id"] for a in selected}, {"cp","emb","ccf"})

    def test_alternative_status_key_and_support_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            owner = root / "runs/smoke-check"
            owner.mkdir(parents=True)
            (owner / "resolved_config.yaml").write_text("num_epochs: 30\n")
            (owner / "status.json").write_text(json.dumps({"status":"running"}))
            data = Inventory(root, {"entity":"team", "project":"research", "sandbox_project":"sandbox"}).build()
            self.assertEqual(data["runs"][0]["recorded_state"], "running")
            self.assertEqual(data["runs"][0]["target_project"], "sandbox")


if __name__ == "__main__":
    unittest.main()
