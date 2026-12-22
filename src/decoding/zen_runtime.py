"""Select and scope the verified single-GPU ZEN VB reward runtime."""
from contextlib import contextmanager
import os
from pathlib import Path
import socket
import sys
import sysconfig


def _workstation():
    if os.environ.get("SLURM_JOB_ID") or socket.gethostname().split(".")[0] != "nerdslab-ws02":
        return False
    import torch
    return torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA GeForce RTX 5090"


def _supported(cfg):
    # These kernels assume a single reward query, fixed rotary width and BF16.
    # The loader cache also requires deterministic evaluation inputs.
    decoder = cfg.decoder
    return (
        cfg.task == "reward" and cfg.zen_reference_behavior and cfg.precision == "bf16"
        and cfg.dataset._target_ == "src.datasets.allen_vb_benchmark.AllenVisualBehaviorBenchmark"
        and cfg.dataset.reward_protocol == "change_aligned" and cfg.dataset.context_window == .8
        and cfg.unit_encoder._target_ == "src.models.unit_encoders.emb_table.EmbTable"
        and decoder._target_ in {
            "src.models.decoders.patched_transformer_v2a.PatchedTransformerV2a",
            "src.models.decoders.patched_transformer_ccf.PatchedTransformerCCF",
        }
        and decoder.dim == 256 and decoder.num_heads == 4 and decoder.rot_ratio == .5
        and decoder.enc_layers == 8 and decoder.dec_layers == 4 and decoder.rotate_value
        and decoder.patch_size == .2 and decoder.bin_size == .02 and decoder.lin_dropout == .1
        and cfg.batch_size == 128 and cfg.micro_batch_size in (None, 128)
        and cfg.num_workers == 25 and cfg.persistent_workers and not cfg.pin_memory
        and cfg.model_ema.enable and not cfg.model_ema.elastic and cfg.test.enable
        and not cfg.val.first and cfg.val.every_n_epochs == 1 and cfg.debug is None
        and cfg.eval_transform == {
            "_target_": "torch_brain.transforms.Compose",
            "transforms": [{"_target_": "src.transforms.drop_qc_neural.DropQCNeuralFailProbes"}],
        }
    )


def resolve_runtime(cfg, ckpt):
    """Resolve auto once, before config and checkpoint serialization."""
    requested = cfg.zen_runtime
    if requested not in ("auto", "optimized", "reference"):
        raise ValueError("zen_runtime must be auto, optimized or reference")
    if cfg.eval_only:
        return "reference"
    if ckpt is not None and cfg.ckpt.resume:
        previous = ckpt["cfg"].get("zen_runtime", "reference")
        if previous not in ("reference", "optimized") or requested not in ("auto", previous):
            raise ValueError("Cannot change zen_runtime on resume")
        requested = previous
    if requested == "reference":
        return requested
    if _workstation() and _supported(cfg):
        return "optimized"
    if requested == "optimized":
        raise ValueError("Optimized ZEN requires the compatible workstation VB reward setup")
    return "reference"


@contextmanager
def _compiler_environment(output):
    # The workstation venv can lack Python.h. Use its matching local Conda
    # development headers when necessary, without changing the host environment.
    old = {key: os.environ.get(key) for key in ("CPATH", "TRITON_CACHE_DIR")}
    try:
        os.environ.setdefault("TRITON_CACHE_DIR", str(Path(output).resolve() / "triton"))
        if not (Path(sysconfig.get_path("include")) / "Python.h").is_file():
            version = f"{sys.version_info.major}.{sys.version_info.minor}"
            packages = Path.home() / "miniconda3" / "pkgs"
            headers = sorted(packages.glob(f"python-{version}.*-*/include/python{version}/Python.h"))
            if headers:
                os.environ["CPATH"] = os.pathsep.join(filter(None, (
                    old["CPATH"], str(headers[-1].parent))))
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextmanager
def optimized_fit(trainer):
    """Keep publication, EMA, checkpointing, logging and selection in the trainer."""
    import torch
    from .zen_loaders import CachedEvaluation, PrefetchedTraining

    with _compiler_environment(trainer.cfg.output_dir):
        from .zen_kernels.blocks import block_kernels
        from .zen_kernels.rotary import fused_rotations
        from .zen_kernels.check_attention import warmup
        from .zen_kernels.check_blocks import synthetic
        from .zen_kernels.check_rotary import test_rotations

        with torch.random.fork_rng(devices=[0]):
            test_rotations()
            if not synthetic()["passed"]:
                raise RuntimeError("ZEN kernel verification failed")
            warmup()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        train, val, test = trainer.train_loader, trainer.val_loader, trainer.test_loader
        if (len(train), len(val), len(test)) != (156, 36, 13):
            raise ValueError("Unexpected VB reward batch counts for optimized ZEN")
        cached_val, cached_test = CachedEvaluation(val, 3), CachedEvaluation(test, 2)
        with fused_rotations(trainer), block_kernels(trainer, fast=True):
            trainer.logger.info("ZEN checks passed. Triton kernels, train prefetch, cached eval (25/3/2 workers)")
            trainer.train_loader = PrefetchedTraining(train, cached_val, cached_test)
            trainer.val_loader, trainer.test_loader = cached_val, cached_test
            try:
                yield
            finally:
                trainer.train_loader, trainer.val_loader, trainer.test_loader = train, val, test
