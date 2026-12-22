"""Benchmark ZEN VB reward fits with the production trainer and frozen inputs.

No changes to the schedule, loss, EMA, evaluation, or best/last local saves.
The benchmark deliberately skips artifact publication and online tracking.
"""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from functools import wraps
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def measure(trainer, out):
    import torch
    import src.nn.rotary_attention as rotary
    import src.trainers.nuclr_behavior as behavior
    import src.trainers.zeroshot_base as base

    # CPU wall spans overlap GPU execution. CUDA event spans include any
    # device idle time between submissions, and parent spans include children.
    records = []
    split = "train"
    index = 0
    batches = defaultdict(list)
    detailed = set(range(10, 156, 10))
    profiled = {71, 72, 73}
    trace = {}
    profiler = None

    def event():
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def timed(target, name, label, *, detail=False, wall=False):
        original = getattr(target, name)

        @wraps(original)
        def call(*a, **kw):
            if detail and (split != "train" or index not in detailed):
                return original(*a, **kw)
            # The outer inference call starts before its loader sets split.
            phase, batch = split, index
            if name == "inference_epoch":
                phase, batch = (kw["name"] if "name" in kw else a[1]), 0
            elif name.startswith("_save_"):
                phase, batch = "checkpoint", 0
            t = perf_counter()
            start = None if wall else event()
            result = original(*a, **kw)
            end = None if wall else event()
            records.append((phase, batch, label, (perf_counter() - t) * 1000, start, end))
            return result

        stack.enter_context(patch.object(target, name, call))

    get_batches = trainer.logger.get_pbar

    def measured_batches(loader, prefix="", *args, **kwargs):
        nonlocal split, index, profiler
        split = prefix.lower()
        stream = iter(get_batches(loader, prefix, *args, **kwargs))
        index = 0
        while True:
            t = perf_counter()
            try:
                data = next(stream)
            except StopIteration:
                return
            index += 1
            wait = (perf_counter() - t) * 1000
            if data is None:
                yield data
                continue
            counts = data[0]["decoder_input"]["unit_seqlen"]
            batches[split].append(dict(batch=index, wait_ms=wait, neurons=int(sum(counts)),
                                       max_neurons=int(max(counts))))
            if split == "train" and index == min(profiled):
                # No shape or stack capture: avoid holding large activations.
                try:
                    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
                    profiler = torch.profiler.profile(activities=activities)
                    profiler.start()
                except Exception as err:
                    trace["start_error"] = str(err)
                    profiler = None
            yield data
            if split == "train" and index == max(profiled) and profiler is not None:
                try:
                    profiler.stop()
                    ops = profiler.key_averages()
                    trace["ops"] = sorted(
                        [(x.key, x.count, round(x.self_device_time_total / 1000, 4),
                          round(x.self_cpu_time_total / 1000, 4))
                         for x in ops if x.device_type == torch.autograd.DeviceType.CPU],
                        key=lambda x: -x[2])
                    kernels = defaultdict(float)
                    for x in profiler.events():
                        if x.device_type == torch.autograd.DeviceType.CUDA:
                            kernels[x.name] += x.time_range.elapsed_us() / 1000
                    trace["kernels_ms"] = sorted(kernels.items(), key=lambda x: -x[1])
                except Exception as err:
                    trace["end_error"] = str(err)
                profiler = None
                (out / "trace.json").write_text(json.dumps(trace, indent=2))

    with ExitStack() as stack:
        stack.enter_context(patch.object(trainer.logger, "get_pbar", measured_batches))
        stack.enter_context(patch.object(trainer, "_publish_results", lambda: None))
        for target, name, label in [
            (trainer, "train_batch", "update"), (behavior, "ema_update", "ema"),
            (behavior, "move_to_device", "transfer"), (base, "move_to_device", "transfer"),
            (trainer, "forward", "forward"), (trainer.unit_encoder, "forward", "lookup"),
            (torch.autograd, "backward", "backward"), (trainer, "grad_clip", "clip"),
            (trainer.optimizer, "step", "adamw"),
        ]:
            timed(target, name, label)
        for method in ("train_epoch", "inference_epoch", "_save_best_checkpoint", "_save_last_checkpoint"):
            timed(trainer, method, method, wall=True)

        model = trainer.decoder
        for module, label in [(model.ccf_embedding, "ccf_features"),
                              (model.uemb_readin.ccf_projection, "ccf_projection"),
                              (model.uemb_readin, "readin"), (model.patch_readin, "bin_projection")]:
            timed(module, "forward", label, detail=True)
        for attention, mlp in model.self_attns:
            timed(attention, "forward", "context_attention", detail=True)
            timed(mlp, "forward", "context_mlp", detail=True)
        for cross, self_attn, mlp in model.query_cattns:
            for module in (cross, self_attn, mlp):
                timed(module, "forward", "query_blocks", detail=True)
        timed(rotary, "varlen_attn", "attention_core", detail=True)
        timed(rotary, "_seqlen_to_cuseq", "lengths", detail=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        trainer.train()
        torch.cuda.synchronize()

    rows = [dict(split=s, batch=i, name=key, cpu_ms=ms,
                 stream_ms=None if start is None else start.elapsed_time(end))
            for s, i, key, ms, start, end in records]
    (out / "timings.json").write_text(json.dumps(dict(events=rows, batches=batches)))
    summary = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                   peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                   peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                   timing=json.loads((trainer.result_dir / "timing_epoch_001.json").read_text()),
                   result_dir=str(trainer.result_dir), trace_batches=sorted(profiled))
    for phase, info in batches.items():
        summary[phase] = dict(count=len(info), first_wait_ms=info[0]["wait_ms"],
                              wait_ms=sum(b["wait_ms"] for b in info),
                              neurons_per_batch=statistics.mean(b["neurons"] for b in info))
    for phase, name in sorted({(r["split"], r["name"]) for r in rows}):
        chosen = [r for r in rows if r["split"] == phase and r["name"] == name]
        summary.setdefault(phase, {})[name] = [
            len(chosen), round(sum(r["cpu_ms"] for r in chosen), 3),
            round(sum(r["stream_ms"] or 0 for r in chosen), 3),
        ]
    summary["sampled_steps"] = sorted(detailed)
    summary["clock_columns"] = ["calls", "total_host_ms", "total_stream_ms"]
    summary["training_loss_progress"] = json.loads((trainer.result_dir / "progress.json").read_text())
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)
    if trainer.train_step != 156 or trainer.epoch != 0:
        raise RuntimeError("Expected one 156-update epoch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--ccf", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rotary", choices=["reference", "check", "triton"], default="reference")
    parser.add_argument("--python-include", type=Path)
    parser.add_argument("--blocks", choices=["off", "probe", "fused"], default="off")
    parser.add_argument("--attention-probe", action="store_true")
    parser.add_argument("--loader-study", choices=("baseline", "prefetch"),
                        help="Time three epochs of the current optimized decoder")
    parser.add_argument("--full-fit", action="store_true",
                        help="Run the full reward fit with reference early stopping and prefetch")
    parser.add_argument("--paired-replay", action="store_true",
                        help="Alternate kernel selections on matched batches without training")
    parser.add_argument("--fast-reward", action="store_true",
                        help="Fused dropout/GELU and single-query attention backward")
    args = parser.parse_args()
    if args.full_fit and args.loader_study != "prefetch":
        parser.error("--full-fit requires --loader-study prefetch")
    if args.loader_study and (not args.fast_reward or args.rotary != "triton"
                              or args.attention_probe or args.paired_replay):
        parser.error("Loader study needs the optimized reward decoder alone")
    if args.fast_reward and args.blocks != "fused":
        parser.error("--fast-reward requires --blocks fused")
    if args.blocks != "off" and args.rotary == "reference":
        parser.error("Block benchmarks require --rotary check or triton")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.environ.update(WANDB_MODE="disabled", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", TORCHINDUCTOR_CACHE_DIR=str(out / "inductor"))
    if args.rotary != "reference":
        os.environ["TRITON_CACHE_DIR"] = str(out / "triton")
        if args.python_include is not None:
            from scripts.benchmark_zen_vb_extraction import python_environment
            os.environ["CPATH"] = python_environment(out / "inductor", args.python_include)["CPATH"]
    if args.rotary == "check":
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    from src.utils.run_resources import check_free_storage, require_idle_gpu
    check_free_storage(out, 2)
    require_idle_gpu(os.environ.get("CUDA_VISIBLE_DEVICES") or "0")
    import torch
    from hydra import compose, initialize_config_dir
    from src.utils import instantiate

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected a single visible GPU")
    torch.cuda.set_device(0)
    if args.attention_probe:
        from src.decoding.zen_kernels.check_attention import probe
        probe(out)
        return
    if args.blocks == "probe":
        from src.decoding.zen_kernels.check_blocks import probe
        probe(out)
        return
    stop = "null" if args.full_fit else (3 if args.loader_study else 1)
    overrides = [
        f"artifact_root={args.artifact_root.resolve()}", f"data_root={args.data_root.resolve()}",
        f"output_dir={out}", f"unit_encoder.collection_id={args.collection}",
        f"ccf.artifact_id={args.ccf}", f"stop_after_epochs={stop}",
        # Profiling selects its kernels and loaders independently of production.
        "disable_pbar=true", "zen_runtime=reference",
        "ckpt.every_n_epochs=null", "ckpt.publish_best=false",
        "decoder.ccf_wavelengths_um=[32000,16000,8000,4000,2000,1000,500,250,125,62.5,31.25,15.625]",
    ]
    with initialize_config_dir(version_base="1.2", config_dir=str(ROOT / "configs")):
        cfg = compose(config_name="train_zen_vb_ccf", overrides=overrides)
    if not (cfg.task == "reward" and cfg.zen_reference_behavior and cfg.num_epochs == 30
            and cfg.seed == 42 and cfg.batch_size == 128 and cfg.num_workers == 25):
        raise ValueError("Unexpected ZEN reference settings")
    if args.full_fit and not (cfg.stop_after_epochs is None and cfg.early_stopping.enable
                              and cfg.early_stopping.patience == 10 and cfg.test.enable
                              and cfg.val.every_n_epochs == 1 and cfg.model_ema.enable):
        raise ValueError("Unexpected full-fit selection protocol")
    # Forked workers need a short Unix socket path, as in the production queue.
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="zen-prof-") as tmp:
        tempfile.tempdir = tmp
        start = perf_counter()
        trainer = instantiate(cfg.trainer, cfg=cfg)
        print(f"Trainer setup {perf_counter() - start:.3f} s", flush=True)
        if args.paired_replay:
            from src.decoding.zen_kernels.check_attention import paired_replay
            paired_replay(trainer, out)
        elif args.rotary == "check":
            from src.decoding.zen_kernels.check_rotary import check
            check(trainer, out, blocks=args.blocks == "fused", fast=args.fast_reward)
        elif args.rotary == "triton":
            from src.decoding.zen_kernels.rotary import fused_rotations
            from src.decoding.zen_kernels.check_rotary import test_rotations
            start = perf_counter()
            with torch.random.fork_rng(devices=[0]):
                cases = test_rotations()
                if args.blocks == "fused":
                    from src.decoding.zen_kernels.check_blocks import synthetic
                    from src.decoding.zen_kernels.blocks import block_kernels
                    if not synthetic()["passed"]:
                        raise ValueError("Block verification failed")
                    if args.fast_reward:
                        from src.decoding.zen_kernels.check_attention import warmup
                        warmup()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            print(f"Compiled and checked {cases} cases in {perf_counter() - start:.3f} s", flush=True)
            with ExitStack() as stack:
                stack.enter_context(fused_rotations(trainer))
                if args.blocks == "fused":
                    stack.enter_context(block_kernels(trainer, fast=args.fast_reward))
                if args.loader_study:
                    from scripts.profile_zen_loaders import measure_loaders
                    measure_loaders(trainer, out, args.loader_study)
                else:
                    measure(trainer, out)
        else:
            measure(trainer, out)
        del trainer


if __name__ == "__main__":
    main()
