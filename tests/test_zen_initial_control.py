"""CPU checks for the ZEN untrained control and its extraction provenance."""
import json
from pathlib import Path
import tempfile
import unittest

from omegaconf import OmegaConf
import torch

from scripts.zen_initial_control import CONFIGS, FINAL, _initialize, make_control
from src.artifacts.store import ArtifactStore, file_digest, write_json


class InitialControl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = OmegaConf.to_container(OmegaConf.load(CONFIGS / "unit_encoder/nuclr.yaml"))
        cls.partitions = json.loads((CONFIGS / "splits/vb_pretrain_only.json").read_text())["partitions"]
        # Distinct from the control by construction, with small storage for fixtures.
        cls.trained = {k: v.new_zeros(()).expand_as(v) for k, v in _initialize(cls.model, 42).items()}

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = ArtifactStore(Path(temp.name) / "references")
        self.root = Path(temp.name).resolve() / "controls"

    def parent(self, arm, seed=42, model=None, state=None):
        epoch, step = FINAL[arm]
        config = dict(seed=seed, model=model or self.model, views=dict(duration=20.))
        if arm == "VB":
            config["data_provenance"] = dict(split_manifest=dict(partitions=self.partitions))
        payloads = self.store.root / "checkpoints" / "payloads"
        payloads.mkdir(parents=True, exist_ok=True)
        path = Path(tempfile.mkdtemp(dir=payloads)) / "checkpoint.pt"
        torch.save(dict(cfg=OmegaConf.create(config), model_state_dict=state or self.trained,
                        run_id=arm, epoch=epoch - 1, train_step=step), path)
        training = dict(completed_epochs=epoch, family="NuCLR")
        if arm != "IBL":
            training.update(config=config, train_step=step, run_id=arm)
        sha = file_digest(path)
        recipe = dict(training=training, checkpoint_sha256=sha)
        cid = self.store.identity("checkpoints", recipe)
        folder = self.store.path("checkpoints", cid)
        folder.mkdir()
        write_json(folder / "manifest.json", dict(kind="checkpoints", id=cid, schema_version=1, recipe=recipe))
        return cid, path, sha

    def test_control_uses_fresh_matching_cpu_state_and_preserves_split(self):
        parents = [self.parent(arm) for arm in ("VB", "IBL", "joint")]
        before = torch.get_rng_state()
        cid, path, sha = make_control(self.root, 42, parents)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        manifest = ArtifactStore(self.root).read("checkpoints", cid)
        self.assertEqual(path, self.root / "checkpoints" / cid / "checkpoint.pt")
        self.assertEqual(sha, file_digest(path))
        self.assertEqual([p["id"] for p in manifest["parents"]], [p[0] for p in parents])
        training = manifest["recipe"]["training"]
        self.assertEqual((training["completed_epochs"], training["train_step"]), (0, 0))
        self.assertEqual(training["checkpoint_role"], "synthetic_initialization")
        self.assertEqual(training["config"]["data_provenance"]["split_manifest"]["partitions"], self.partitions)
        raw = torch.load(path, map_location="cpu", weights_only=False)
        self.assertEqual((raw["epoch"], raw["train_step"], raw["cfg"].seed), (-1, 0, 42))
        for k, tensor in _initialize(self.model, 42).items():
            self.assertTrue(torch.equal(raw["model_state_dict"][k], tensor), k)
        self.assertTrue(raw["model_state_dict"]["read_in.weight"].any())

    def test_two_parent_control_and_seed(self):
        cid, path, _ = make_control(self.root, 43, [self.parent(arm, 43) for arm in ("IBL", "joint")])
        training = ArtifactStore(self.root).read("checkpoints", cid)["recipe"]["training"]
        self.assertNotIn("data_provenance", training["config"])
        state = torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"]
        self.assertFalse(torch.equal(state["read_in.weight"], _initialize(self.model, 42)["read_in.weight"]))

    def test_reject_mismatched_references_before_publication(self):
        first, last = self.parent("IBL"), self.parent("joint")
        for error, parents in [
            ("checksum", [(first[0], first[1], "0" * 64), last]),
            ("seed", [first, self.parent("joint", 43)]),
            ("architecture", [first, self.parent("joint", model=dict(self.model, ctx_duration=10.))]),
            ("state layout", [first, self.parent("joint", state={"invalid": torch.zeros(1)})]),
        ]:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                make_control(self.root, 42, parents)
        self.assertFalse(self.root.exists())
