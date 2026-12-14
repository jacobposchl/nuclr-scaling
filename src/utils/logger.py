# --------------------------------------------------
# Acknowledgments
# Adapted from code by: Vinam Arora, Divyansh Lachi
# --------------------------------------------------

import re
from pathlib import Path
from typing import Any, Dict, Iterable
from uuid import uuid4

import git
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from src.training_tracking import scalar_metrics, start_training_run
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
    dummy: bool = False
    pbar_prefix: str = ""

    def __init__(self, rank: int, disable_pbar: bool = False):
        self.rank = rank
        self.wandb_run = None
        self.run_id = None
        self.log_to_pbar = {}
        self.log_to_wandb = {}
        self.dummy = rank != 0
        self.disable_pbar = disable_pbar

        self.cli_log = get_cli_logger(all_ranks=True)
        self.info(
            f"Rank {rank} online",
            all_ranks=True,
        )

    @skip_if_dummy
    def init_wandb(self, cfg: DictConfig):
        self.wandb_run = start_training_run(cfg)
        # Checkpoint and result directories need an ID even without the SDK.
        self.run_id = self.wandb_run.id if self.wandb_run is not None else uuid4().hex[:12]
        self.figure_dir = Path(cfg.output_dir) / "figures" / self.run_id

    @skip_if_dummy
    def save_config(self, cfg: DictConfig):
        if self.wandb_run is None:
            return
        config = OmegaConf.to_container(cfg, resolve=True)
        # Full provenance, including a dirty-tree patch, stays on the host.
        config.pop("git", None)
        config.pop("wandb_upload_code", None)
        config.pop("wandb", None)
        try:
            repo = git.Repo(search_parent_directories=True)
            config["git"] = {"commit_id": repo.head.commit.hexsha}
        except Exception:
            # A copied source tree can lack Git metadata.
            pass
        self.wandb_run.config.update(config, allow_val_change=True)

    @skip_if_dummy
    def save_figure(self, name, figure, step):
        self.figure_dir.mkdir(exist_ok=True, parents=True)
        stem = re.sub(r"[^a-zA-Z0-9_.-]+", "_", name)
        figure.savefig(self.figure_dir / f"{step:08d}_{stem}.png")

    def finish(self):
        if self.wandb_run is not None:
            self.wandb_run.finish()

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
        if self.wandb_run is not None:
            metrics = scalar_metrics(self.log_to_wandb)
            if metrics:
                self.wandb_run.log(metrics)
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


def log_on_rank_zero(msg: str):
    if dist.is_initialized() and dist.get_rank() != 0:
        return

    import logging

    logging.info(msg)
