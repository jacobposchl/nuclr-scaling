# --------------------------------------------------
# Acknowledgments
# Adapted from code by: Vinam Arora, Divyansh Lachi
# --------------------------------------------------

import sys
from pathlib import Path
from typing import Any, Dict, Iterable

import git
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
from wandb.sdk.wandb_run import Run

import wandb
from src.utils.util import get_cli_logger

EPOCH_PBAR_FMT = "{l_bar}{bar}| Epoch {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]"
STEP_PBAR_FMT = "{l_bar}{bar}| Step {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]"


def skip_if_dummy(func):
    def wrapper(self, *args, **kwargs):
        if self.dummy:
            return
        return func(self, *args, **kwargs)

    return wrapper


class Logger:
    r"""A wrapper for TQDM based progress bar and WandB"""

    _pbar = None
    _epoch_pbar = None
    log_to_pbar = {}
    log_to_wandb = {}
    dummy: bool = False
    wandb_run: Run | None = None
    run_id: str = None
    pbar_prefix: str = ""

    def __init__(self, rank: int, disable_pbar: bool = False):
        self.rank = rank
        self.dummy = rank != 0
        self.disable_pbar = disable_pbar

        self.cli_log = get_cli_logger(all_ranks=True)
        self.info(
            f"Rank {rank} online",
            all_ranks=True,
        )

    @skip_if_dummy
    def init_wandb(self, cfg: DictConfig, upload_code: bool = True):
        self.upload_code = upload_code
        Path(cfg.dir).mkdir(exist_ok=True, parents=True)
        wandb.init(**cfg)  # type: ignore
        wandb.define_metric("train/step")
        wandb.define_metric("*", step_metric="train/step")
        assert wandb.run is not None
        self.wandb_run = wandb.run
        if upload_code:
            self.wandb_run.log_code(root=".", include_fn=wandb_code_include_fn)
        self.run_id = self.wandb_run.id

    @skip_if_dummy
    def save_config(self, cfg: DictConfig):
        config = OmegaConf.to_container(cfg, resolve=True)
        # Get git info
        try:
            repo = git.Repo(search_parent_directories=True)
            commit_id = repo.head.commit.hexsha
            diff = repo.git.diff()

            # Add git info to config
            config["git"] = {"commit_id": commit_id}
            if diff and getattr(self, "upload_code", True):
                config["git"]["diff"] = diff
        except Exception:
            # If git info can't be retrieved, continue without it
            pass

        # Git diffs can contain literal shell ${...}; do not parse them as config.
        wandb.config.update(config, allow_val_change=True)

    def info(self, msg, all_ranks=False):
        if all_ranks or not self.dummy:
            self.cli_log.info(msg, stacklevel=2)

    def warn(self, msg, all_ranks=False):
        if all_ranks or not self.dummy:
            self.cli_log.warn(msg, stacklevel=2)

    def error(self, msg):
        self.cli_log.error(msg, stacklevel=2)

    @skip_if_dummy
    def push(self):
        self._push_pbar()
        self._push_wandb()

    def _push_wandb(self):
        if self.wandb_run is None:
            return

        self.wandb_run.log(self.log_to_wandb)
        self.log_to_wandb = {}

    def _push_pbar(self):
        if self._pbar is None:
            return

        formatted_dict = {k: _pbar_value_format(v) for k, v in self.log_to_pbar.items()}
        desc = " | ".join([f"{k}: {v}" for k, v in formatted_dict.items()])
        if len(self.pbar_prefix) > 0:
            desc = f"[{self.pbar_prefix}] {desc}"
        desc += " "
        self._pbar.set_description(desc)
        self.log_to_pbar = {}

    @skip_if_dummy
    def log(self, name: str, value: Any, pbar: bool | str = False, wandb: bool = True):
        if pbar:
            if isinstance(pbar, str):
                self.log_to_pbar[pbar] = value
            else:
                self.log_to_pbar[name] = value

        if wandb:
            self.log_to_wandb[name] = value

    @skip_if_dummy
    def log_dict(self, data: Dict[str, Any]):
        self.log_to_wandb.update(data)

    def get_pbar(self, iterable: Iterable, prefix: str = "", leave: bool = False):
        self._pbar = tqdm(
            iterable,
            desc=f"[{prefix}]",
            bar_format=STEP_PBAR_FMT,
            total=len(iterable),
            disable=self.dummy or self.disable_pbar,
            dynamic_ncols=True,
            leave=leave,
        )
        self.pbar_prefix = prefix

        for d in self._pbar:
            yield d

        self.pbar_prefix = ""

    def set_epoch_pbar(self, pbar):
        self._epoch_pbar = pbar

    @skip_if_dummy
    def update_epoch_postfix(self, postfix: dict):
        if self._epoch_pbar is not None:
            formatted = {k: _pbar_value_format(v) for k, v in postfix.items()}
            self._epoch_pbar.set_postfix(formatted)


def _pbar_value_format(value):
    if isinstance(value, str):
        return value

    if isinstance(value, (int, float)):
        if abs(value) < 0.001 or abs(value) > 1000:
            return f"{value:.2e}"
        return f"{value:.3f}"

    return str(value)


def wandb_code_include_fn(path: str):
    _path = Path(path)
    # Execution snapshots and retained outputs have their own artifact records.
    # Walking them into every live training code snapshot duplicates history.
    if any(part in {"artifacts", "runs", "figures", ".git", ".validation-deps", ".uv-cache"}
           for part in _path.parts):
        return False
    if sys.prefix in str(_path):
        # Ignore any paths containing the Python path (virtual env)
        return False
    if "venv" in str(_path):
        return False
    if "logs/" in str(_path):
        return False
    if "wandb/" in str(_path):
        return False
    if "notebooks/" in str(_path):
        return False
    if "results" in str(_path):
        return False
    if "outputs" in str(_path):
        return False
    if "torch_brain/" in str(_path):
        return False
    if _path.suffix == ".py":
        return True
    if _path.name == "pyproject.toml":
        return True
    if _path.name == "setup.sh":
        return True
    return False


def log_on_rank_zero(msg: str):
    if dist.is_initialized() and dist.get_rank() != 0:
        return

    import logging

    logging.info(msg)
