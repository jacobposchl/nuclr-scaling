"""Expose retained NuCLR epochs to Eden's existing Job monitor.

The job directory holds small per-version receipts. The complete checkpoint
packages remain in the artifact store under checkpoints/<versionId>.
"""

import json
from pathlib import Path

from .lifecycle import atomic_json


class EpochReceipts:
    """One writer per Eden job, including serial runs with different seeds."""

    def __init__(self, output, store, seed, run_id, steps_per_epoch, inputs):
        self.output = Path(output).resolve(strict=True)
        self.store = store
        self.seed = seed
        self.run_id = run_id
        self.steps = steps_per_epoch
        self.path = self.output / "eden-artifacts.json"
        self.inputs = inputs
        self.epochs = {}
        if self.path.exists():
            saved = json.loads(self.path.read_text())
            if saved["inputs"] != inputs:
                raise ValueError("Epoch receipt inputs changed")
            for item in saved["outputs"]:
                key = item["seed"], item["epoch"]
                if item["kind"] != "checkpoint" or key in self.epochs:
                    raise ValueError("Unexpected existing epoch receipt")
                self.epochs[key] = item

    def _add(self, record, epoch, step, *, inherited=False):
        if (not record or record.get("role") != "epoch" or record["epoch"] != epoch
                or epoch < 1 or step != self.steps * epoch
                or record.get("train_step", step) != step):
            raise ValueError(f"Expected the completed epoch {epoch} at step {step}")
        version = record["artifact_id"]
        folder = self.store.path("checkpoints", version)
        payload = folder / "checkpoint.pt"
        if (Path(record["path"]) != payload or payload.resolve(strict=True) != payload
                or not payload.stat().st_size):
            raise ValueError("Expected a store-owned epoch checkpoint")
        manifest = self.store.read("checkpoints", version, verify=True)
        recipe = manifest["recipe"]
        train = recipe["training"]
        reference = json.loads((folder / "reference.json").read_text())
        provenance = {"provenance/" + key: value for key, value in train["code"].items()}
        if (set(provenance) != {"provenance/commit_id.txt", "provenance/diff.patch"}
                or any(manifest["files"].get(k) != v for k, v in provenance.items())
                or reference.get("relative") is not True or reference["path"] != payload.name
                or reference["size"] != payload.stat().st_size):
            raise ValueError("Expected a complete checkpoint package with code provenance")
        if (train["model"] != "nuclr" or train["checkpoint_role"] != "epoch"
                or train["config"]["seed"] != self.seed or train["completed_epochs"] != epoch
                or train["train_step"] != step or (not inherited and train["run_id"] != self.run_id)
                or manifest["files"].get("checkpoint.pt") != recipe["checkpoint_sha256"]
                or "reference.json" not in manifest["files"]):
            raise ValueError("Checkpoint provenance does not match the completed epoch")

        key = self.seed, epoch
        item = dict(kind="checkpoint", versionId=version, seed=self.seed, epoch=epoch,
                    step=step, path=f"checkpoints/{version}.json")
        if key in self.epochs and self.epochs[key] != item:
            raise ValueError(f"Conflicting checkpoint for seed {self.seed} epoch {epoch}")
        receipt = self.output / item["path"]
        data = dict(item, run_id=train["run_id"], checkpoint_sha256=recipe["checkpoint_sha256"])
        if receipt.exists():
            if json.loads(receipt.read_text()) != data:
                raise ValueError("Conflicting checkpoint receipt")
        else:
            atomic_json(receipt, data)
        self.epochs[key] = item

    def _write(self):
        outputs = [self.epochs[k] for k in sorted(self.epochs)]
        atomic_json(self.path, dict(inputs=self.inputs, outputs=outputs))

    def restore(self, directory, completed):
        """Rebuild a resumed Job's snapshot from retained epochs, never last.pt."""
        if any(seed == self.seed and epoch > completed for seed, epoch in self.epochs):
            raise ValueError("Existing receipt is ahead of resumed training")
        if completed:
            path = Path(directory) / "checkpoint_artifacts.json"
            records = json.loads(path.read_text())["checkpoints"]
            for epoch in range(1, completed + 1):
                self._add(records.get(f"epoch:{epoch}"), epoch, epoch * self.steps, inherited=True)
            self._write()

    def publish(self, record, epoch, step):
        if epoch > 1 and (self.seed, epoch - 1) not in self.epochs:
            raise ValueError("Missing preceding epoch receipt")
        self._add(record, epoch, step)
        self._write()
