"""Create a shared, seed-matched untrained NuCLR control for ZEN extraction.

The trained checkpoints supply configuration and validation evidence only.
No trained tensor is copied into the control. No original E0 snapshot is assumed.
"""
import hashlib
import json
from pathlib import Path
import tempfile

from omegaconf import OmegaConf
import torch

from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp
from src.models.unit_encoders.nuclr import NuCLR


CONFIGS = Path(__file__).resolve().parents[1] / "configs"
FINAL = {"VB": (112, 50176), "IBL": (50, 55500), "joint": (41, 149978)}


def _state_digest(state):
    checksum = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        checksum.update(name.encode())
        checksum.update(str((str(tensor.dtype), tuple(tensor.shape))).encode())
        checksum.update(tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return checksum.hexdigest()


def _initialize(model_config, seed):
    # The trainer constructs the CPU model before moving it to CUDA. Preserve
    # the caller's RNG and avoid touching any CUDA generator in this process.
    kwargs = dict(model_config)
    kwargs.pop("_target_")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.default_generator.manual_seed(seed)
        return NuCLR(**kwargs).state_dict()


def _reference(arm, parent, seed, expected):
    cid, path, sha = parent
    store = ArtifactStore(next(p.parent for p in path.parents if p.name == "checkpoints"))
    recipe = store.read("checkpoints", cid, verify=False)["recipe"]
    if recipe["checkpoint_sha256"] != sha or file_digest(path) != sha:
        raise ValueError(f"{arm} checkpoint checksum mismatch")
    raw = torch.load(path, map_location="cpu", weights_only=False)
    training = recipe["training"]
    epoch, step = FINAL[arm]
    if (raw["epoch"] + 1 != epoch or raw["train_step"] != step
            or training["completed_epochs"] != epoch or training.get("train_step", step) != step
            or training.get("run_id") not in (None, raw["run_id"])):
        raise ValueError(f"Wrong {arm} run or final checkpoint")

    # Legacy IBL manifests lack config. The verified payload still carries cfg.
    cfg = raw["cfg"]
    for source in (cfg, training.get("config", cfg)):
        if source["seed"] != seed:
            raise ValueError(f"Wrong {arm} pretraining seed")
        if dict(source["model"]) != expected or source.get("views", {}).get("duration", 20) != 20:
            raise ValueError(f"Wrong {arm} NuCLR architecture or context")
    state = _initialize(cfg["model"], seed)
    trained = raw["model_state_dict"]
    if trained.keys() != state.keys() or any(
            v.shape != trained[k].shape or v.dtype != trained[k].dtype for k, v in state.items()):
        raise ValueError(f"Wrong {arm} state layout")

    partitions = None
    if arm == "VB":
        partitions = training["config"]["data_provenance"]["split_manifest"]["partitions"]
        if partitions != json.loads((CONFIGS / "splits/vb_pretrain_only.json").read_text())["partitions"]:
            raise ValueError("Wrong VB reference split")
    evidence = dict(arm=arm, checkpoint_id=cid, checkpoint_sha256=sha, run_id=raw["run_id"],
                    epoch=epoch, train_step=step, initialized_state_sha256=_state_digest(state))
    return state, evidence, partitions


def make_control(root: Path, seed: int, parents: list[tuple[str, Path, str]]) -> tuple[str, Path, str]:
    """Validate final [VB,] IBL, joint references in that order, then publish locally."""
    if len(parents) not in (2, 3):
        raise ValueError("Expected [VB,] IBL and joint references")
    model = OmegaConf.to_container(OmegaConf.load(CONFIGS / "unit_encoder/nuclr.yaml"))
    config = dict(seed=seed, model=model, views=dict(duration=20.0))
    references = []
    for arm, parent in zip(tuple(FINAL)[-len(parents):], parents):
        state, evidence, partitions = _reference(arm, parent, seed, model)
        if references and evidence["initialized_state_sha256"] != references[0]["initialized_state_sha256"]:
            raise ValueError("Seeded initial states differ across reference configurations")
        if partitions is not None:
            config["data_provenance"] = dict(split_manifest=dict(partitions=partitions),
                                              purpose="VB extraction split only")
        references.append(evidence)

    run_id = f"nuclr-init-s{seed}"
    training = dict(run_id=run_id, family="NuCLR", model="nuclr", config=config,
                    checkpoint_role="synthetic_initialization", completed_epochs=0, train_step=0,
                    origin="Fresh NuCLR CPU initialization from the seeded PyTorch generator. "
                           "References establish configuration only. "
                           "Identity with the historical initial weights is unverified.",
                    references=references, parents=[dict(kind="checkpoints", id=p[0]) for p in parents],
                    implementation=implementation_stamp(), script_sha256=file_digest(__file__))
    store = ArtifactStore(root)
    store.root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=store.root) as tmp:
        path = Path(tmp) / "control.pt"
        # The extraction code adds one to the zero-based last completed epoch.
        torch.save(dict(cfg=OmegaConf.create(config), model_state_dict=state, epoch=-1,
                        train_step=0, run_id=run_id, checkpoint_role=training["checkpoint_role"]), path)
        with torch.random.fork_rng(devices=[]):
            loaded = NuCLR.from_pretrained(path).state_dict()
        if _state_digest(loaded) != references[0]["initialized_state_sha256"]:
            raise ValueError("Initial state changed on reload")
        cid = store.publish_checkpoint(path, training, label=f"Untrained NuCLR control, seed {seed}")
    path = store.checkpoint_path(cid)
    return cid, path, file_digest(path)
