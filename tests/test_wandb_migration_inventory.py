"""Small filesystem fixtures; no model execution, scheduler, or W&B access."""

import json
import os
from pathlib import Path
import tempfile
import unittest

from scripts.prepare_wandb_migration import Inventory, write_inventory


class MigrationInventoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.target = dict(entity="nuclr-scaling", project="nuclr-scaling")

    def put(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content) if isinstance(content, (dict, list)) else content)
        return path

    def manifest(self, kind, identity, recipe, parents=()):
        self.put(f"artifacts/{kind}/{identity}/manifest.json", dict(
            id=identity, kind=kind, label="fixture", recipe=recipe, parents=list(parents), files={}))

    def test_resumed_run_is_one_record_and_hardlinks_are_counted_once(self):
        owner = self.root / "runs/model"
        self.put("runs/model/resolved_config.yaml", "num_epochs: 30\nwandb:\n  mode: disabled\n")
        first = self.put("runs/model/checkpoints/attempt-a/epoch_5.pt", "fixture")
        second = owner / "checkpoints/attempt-b/epoch_5.pt"
        second.parent.mkdir(parents=True)
        os.link(first, second)
        last_a = self.put("runs/model/checkpoints/attempt-a/last.pt", "epoch-seven")
        last_b = self.put("runs/model/checkpoints/attempt-b/last.pt", "epoch-eight")
        self.put("runs/model/epochs.jsonl", '\n'.join(json.dumps(row) for row in [
            dict(epoch=7, train_step=70, checkpoint=str(last_a)),
            dict(epoch=8, train_step=80, checkpoint=str(last_b))]) + '\n')
        self.put("runs/model/status.json", dict(state="running", completed_epochs=8,
            last_completed_checkpoint=str(last_b), last_epoch=dict(train_step=80)))
        # Frozen source snapshots must never be mistaken for additional runs.
        self.put("runs/model/runtime/runs/copy/resolved_config.yaml", "num_epochs: 30\n")
        data = Inventory(self.root, self.target).build()
        self.assertEqual(len(data["runs"]), 1)
        run = data["runs"][0]
        self.assertEqual(run["checkpoint_epochs"], [5, 7, 8])
        self.assertEqual(run["optimizer_steps"], 80)
        self.assertEqual(data["counts"]["unique_checkpoint_files"], 3)
        self.assertEqual(run["migration_route"], "reconstruct_history")

    def test_partial_collections_and_unresolved_parents_are_visible(self):
        checkpoint, full, subset = "a" * 64, "b" * 64, "c" * 64
        self.manifest("checkpoints", checkpoint, dict(training=dict(completed_epochs=10)))
        self.put(f"artifacts/checkpoints/{checkpoint}/reference.json", dict(path="missing.pt"))
        for identity, count in ((full, 5), (subset, 1)):
            self.manifest("collections", identity, dict(checkpoint_id=checkpoint),
                          [dict(kind="checkpoints", id=checkpoint)])
            self.put(f"artifacts/collections/{identity}/index.json", dict(dimension=256,
                sessions=[dict(dataset_id="ibl", session_id=str(i), units=2) for i in range(count)]))
        self.manifest("analyses", "d" * 64, {}, [dict(kind="collections", id="e" * 64)])
        data = Inventory(self.root, self.target).build()
        rows = {r["id"]: r for r in data["artifacts"]}
        self.assertEqual(rows[subset]["coverage"], "subset_or_unknown")
        self.assertEqual(rows[full]["coverage"], "matches_largest_local_session_counts")
        self.assertIn("checkpoint_payload", rows[checkpoint]["missing"])
        self.assertIn("unresolved_artifact_parent", {r["code"] for r in data["issues"]})

    def test_decoder_offline_symlink_deduplication_and_summary_state(self):
        owner = "runs/zen-ibl/full/reward"
        result = owner + "/results/abc12345"
        self.put(result + "/config.yaml", "decoder: {}\ntask: reward\nnum_epochs: 30\nwandb:\n  mode: offline\n")
        self.put(result + "/progress.json", dict(phase="train", epoch=30))
        self.put(result + "/timing_epoch_030.json", dict(epoch=30))
        self.put("runs/zen-ibl/full/summary.json", dict(state="complete", runs={
            "reward": dict(run_id="abc12345", completed_epochs=30)}))
        self.put(owner + "/wandb/wandb/offline-run-abc12345/run-abc12345.wandb", "fixture")
        base = self.root / owner / "wandb/wandb"
        (base / "latest-run").symlink_to(base / "offline-run-abc12345", target_is_directory=True)
        data = Inventory(self.root, self.target).build()
        run = data["runs"][0]
        self.assertEqual(run["recorded_state"], "complete")
        self.assertEqual(run["completed_epochs"], 30)
        self.assertEqual(len(run["offline_recordings"]), 1)
        self.assertEqual(run["migration_route"], "sync_offline")

    def test_incomplete_history_line_is_reported_not_fabricated(self):
        self.put("runs/model/resolved_config.yaml", "num_epochs: 10\n")
        self.put("runs/model/epochs.jsonl", '{"epoch": 1, "train_step": 10}\n{"epoch":')
        data = Inventory(self.root, self.target).build()
        self.assertEqual(data["runs"][0]["completed_epochs"], 1)
        self.assertIn("invalid_history_line", {r["code"] for r in data["issues"]})

    def test_metadata_only_record_is_stable_and_exports_escape_html(self):
        self.put("runs/model/resolved_config.yaml", 'num_epochs: 10\nwandb:\n  name: "<script>fixture</script>"\n')
        first = Inventory(self.root, self.target).build()
        second = Inventory(self.root, self.target).build()
        self.assertEqual(first["runs"][0]["id"], second["runs"][0]["id"])
        self.assertIsNone(first["runs"][0]["completed_epochs"])
        self.assertEqual(first["runs"][0]["migration_route"], "metadata_only")
        output = self.root / "output"
        write_inventory(first, output)
        self.assertIn('&lt;script&gt;fixture&lt;/script&gt;', (output / "inventory.html").read_text())
        self.assertNotIn('<script>fixture</script>', (output / "inventory.html").read_text())
        self.assertEqual(json.loads((output / "inventory.json").read_text())["counts"]["runs"], 1)

    def test_planned_extractions_are_not_completed_artifacts(self):
        self.put("artifacts/extraction_runs/unfinished/plan.json", dict(collections=[
            dict(collection_id="f" * 64)]))
        self.put("runs/unrecognized/checkpoints/attempt/epoch_1.pt", "fixture")
        data = Inventory(self.root, self.target).build()
        self.assertEqual(data["artifacts"], [])
        self.assertEqual(data["workflows"][0]["unpublished_planned_artifact_ids"], ["f" * 64])
        codes = {r["code"] for r in data["issues"]}
        self.assertIn("planned_output_not_published", codes)
        self.assertIn("unclassified_checkpoint_owner", codes)

    def test_recorded_running_run_is_not_ready_for_historical_sync(self):
        self.put("runs/model/resolved_config.yaml", "num_epochs: 30\n")
        self.put("runs/model/status.json", dict(state="running", completed_epochs=2))
        data = Inventory(self.root, self.target).build()
        self.assertIn("active_or_stale_status", data["runs"][0]["migration_readiness"])


if __name__ == "__main__":
    unittest.main()
