"""Full-memory batch sweep in an existing allocation, then resume a saved run.

This deliberately stops the specified live run after checking its last completed
checkpoint. The unfinished epoch is repeated on resume. No allocation is created.
"""
import argparse
from collections import Counter
from functools import partial
import gc
import itertools
import json
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts.lifecycle import resolve_path, working_path
import signal
import time


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def training_process(run, allow_absent=False):
    candidates = {}
    for directory in Path('/proc').iterdir():
        if not directory.name.isdigit():
            continue
        try:
            args = (directory/'cmdline').read_bytes().split(b'\0')
            if b'scripts/run_allen_pretraining.py' not in args or str(run).encode() not in args:
                continue
            if b'python' not in args[0] or directory.stat().st_uid != os.getuid():
                continue
            parent = next(line for line in (directory/'status').read_text().splitlines() if line.startswith('PPid:'))
            candidates[int(directory.name)] = int(parent.split()[1])
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass
    roots = [pid for pid, parent in candidates.items() if parent not in candidates]
    if not roots and allow_absent:
        return None
    if len(roots) != 1:
        raise RuntimeError(f'Expected one training process, found {roots}')
    return roots[0]


def benchmark(args, output):
    import copy
    import numpy as np
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from scripts.benchmark_pretraining_batches import FixedPairs, FixedSampler, check_gradients
    from src.datasets.constrastive_wrapper import ContrastiveDatasetWrapper
    from src.utils import instantiate, move_to_device

    with initialize_config_dir(config_dir=str(Path.cwd()/'configs'), version_base='1.2'):
        cfg = compose(config_name='train_nuclr_allen_ibl_parcc')
    cfg.ckpt.enable = False
    cfg.save_embs.enable = False
    cfg.wandb.mode = 'disabled'
    cfg.wandb.dir = str(output/'wandb')
    cfg.num_epochs = 50
    OmegaConf.update(cfg, 'disable_pbar', True, force_add=True)
    trainer = instantiate(cfg.trainer, cfg=cfg)
    trainer.optimizer.register_step_pre_hook(check_gradients)
    initial_model = {k: v.detach().cpu().clone() for k, v in trainer.model.state_dict().items()}
    initial_loss = {k: v.detach().cpu().clone() for k, v in trainer.ssl_loss.state_dict().items()}
    initial_optimizer = copy.deepcopy(trainer.optimizer.state_dict())
    initial_scheduler = copy.deepcopy(trainer.lr_scheduler.state_dict())
    base = trainer.train_dataset.dataset
    inventory = [dict(recording_id=rid, dataset_id=dataset, session_id=session, units=len(desc['rows']))
                 for rid, (dataset, session, desc) in base._recordings.items()]
    largest = max(inventory, key=lambda row: row['units'])
    dataset, session, desc = base._recordings[largest['recording_id']]
    begin = next(a for a, b in desc['intervals'] if b-a >= cfg.views.duration)
    data = base.registry.window(dataset, session, begin, begin+cfg.views.duration, desc)
    stress_item = dict(model_inputs=trainer.model.tokenize(data), unit_seqlen=len(data.units),
                       unit_ids=data.units.id.tolist(), probe_ids=data.units.probe_id.tolist())
    del data
    trainer.train_loader.sampler.set_epoch(0)
    indices = [dict(recording_id=x.recording_id, start=float(x.start), end=float(x.end))
               for x in itertools.islice(iter(trainer.train_loader.sampler), args.final_samples + args.steady_warmup)]
    write(output/'windows.json', indices)
    write(output/'inventory.json', inventory)
    total_memory = torch.cuda.get_device_properties(0).total_memory / 2**30
    result = dict(state='running', gpu=torch.cuda.get_device_name(0), total_gpu_gib=total_memory,
                  windows_per_epoch=len(trainer.train_loader.sampler), effective_batch=84,
                  workers=28, stress_population=largest, screening_samples=args.samples,
                  finalist_samples=args.final_samples, steady_warmup=args.steady_warmup,
                  candidates=[], finalists=[])
    write(output/'results.json', result)
    counts = Counter()
    def observe(module, positional, kwargs, pair):
        counts['pairs'] += len(kwargs['seqlen'])//2
        counts['neurons'] += len(kwargs['unit_ids'])
        # Production runner also copies these lengths and reads a scalar per micro-batch.
        counts['matched_weight'] += pair[1].get('train/loss_weight', pair[1].get('loss_weight'))
        lengths = kwargs['seqlen'].detach().cpu().numpy().reshape(-1, 2).sum(1)
        offsets = np.r_[0, lengths.cumsum()[:-1]]
        counts.update(str(kwargs['unit_ids'][int(offset)]).split('/')[0] for offset in offsets)
        if not np.isfinite(float(pair[0].detach())):
            raise RuntimeError('Nonfinite loss')
    trainer.ssl_loss.register_forward_hook(observe, with_kwargs=True)

    def reset(micro):
        trainer.optimizer.zero_grad(set_to_none=True)
        trainer.model.load_state_dict(initial_model)
        trainer.ssl_loss.load_state_dict(initial_loss)
        trainer.optimizer.load_state_dict(initial_optimizer)
        trainer.lr_scheduler.load_state_dict(initial_scheduler)
        trainer.train_step = 0
        trainer.epoch = 0
        trainer.accumulation_steps = 84//micro
        trainer.micro_batch_size = micro
        cfg.micro_batch_size = micro
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        gc.collect()
        torch.cuda.empty_cache()

    def stress(micro):
        batch = move_to_device(ContrastiveDatasetWrapper.collate([(stress_item, stress_item)]*micro, two_view=True), trainer.device)
        torch.cuda.reset_peak_memory_stats()
        for iteration in range(3):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                z = trainer.model(**batch['model_inputs'])
                loss, _ = trainer.ssl_loss(x=z, seqlen=batch['unit_seqlen'], unit_ids=batch['unit_ids'], probe_ids=batch['probe_ids'])
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite stress loss')
            loss.backward()
            if iteration == 0:
                trainer.optimizer.step()
                trainer.optimizer.zero_grad(set_to_none=True)
            del z, loss
        check_gradients(trainer.optimizer)
        torch.cuda.synchronize()
        return dict(peak_gib=torch.cuda.max_memory_allocated()/2**30,
                    reserved_gib=torch.cuda.max_memory_reserved()/2**30)

    def timing(micro, samples, repeats, label):
        fixed = FixedPairs(trainer.train_dataset, indices[:samples + args.steady_warmup], cfg.seed)
        loader = torch.utils.data.DataLoader(fixed, sampler=FixedSampler(len(fixed)), batch_size=micro,
            collate_fn=partial(ContrastiveDatasetWrapper.collate, two_view=True), num_workers=28,
            pin_memory=True, persistent_workers=True, multiprocessing_context='fork')
        trainer.train_loader = loader
        rows = []
        try:
            for repeat in range(repeats+1):
                counts.clear()
                before = trainer.train_step
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                measured_start = None
                def start_after_warmup(optimizer, positional, kwargs):
                    nonlocal measured_start
                    if trainer.train_step - before + 1 == args.steady_warmup // 84:
                        torch.cuda.synchronize()
                        counts.clear()
                        torch.cuda.reset_peak_memory_stats()
                        measured_start = time.perf_counter()
                handle = trainer.optimizer.register_step_post_hook(start_after_warmup) if args.steady_warmup else None
                try:
                    trainer.train_epoch()
                finally:
                    if handle is not None:
                        handle.remove()
                torch.cuda.synchronize()
                if args.steady_warmup and measured_start is None:
                    raise RuntimeError('Steady-state warmup boundary was not reached')
                elapsed = time.perf_counter()-(measured_start if measured_start is not None else started)
                # The wrapper drops genuinely unusable views, also in production.
                # Require identical usable cohorts for every candidate, not a
                # fictitious assumption that every sampled view is usable.
                key = f'expected_usable_pairs_{samples}'
                expected = result.setdefault(key, counts['pairs'])
                if not 0 < counts['pairs'] <= samples or counts['pairs'] != expected or trainer.train_step-before != (samples + args.steady_warmup)//84:
                    raise RuntimeError(f'Incomplete pass: {dict(counts)}, {trainer.train_step-before} updates')
                row = dict(seconds=elapsed, pairs_per_second=samples/elapsed,
                           peak_gib=torch.cuda.max_memory_allocated()/2**30,
                           reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                           counts=dict(counts), optimizer_steps=trainer.train_step-before,
                           warmup_window_pairs=args.steady_warmup)
                print('PASS', label, micro, repeat, json.dumps(row), flush=True)
                if repeat:
                    rows.append(row)
            return dict(timings=rows, median_pairs_per_second=float(np.median([r['pairs_per_second'] for r in rows])))
        finally:
            if loader._iterator is not None:
                loader._iterator._shutdown_workers()
            trainer.train_loader = None

    original_forwards = {module: module.forward for module in trainer.model.modules()
                         if module.__class__.__name__ == 'FFN'}
    original_rotates = {module: module.rotate for module in trainer.model.modules()
                       if module.__class__.__name__ == 'RotarySelfAttention'}
    compiled_forwards = compiled_rotates = None
    def set_mode(compiled):
        nonlocal compiled_forwards, compiled_rotates
        if compiled and compiled_forwards is None:
            trainer.model.enable_compiled_kernels()
            compiled_forwards = {m: m.forward for m in original_forwards}
            compiled_rotates = {m: m.rotate for m in original_rotates}
        for module, forward in (compiled_forwards if compiled else original_forwards).items():
            module.forward = forward
        for module, rotate in (compiled_rotates if compiled else original_rotates).items():
            module.rotate = rotate

    # Measure compiled first this time; baseline was first in earlier experiments.
    for compiled in (True, False):
        set_mode(compiled)
        if args.confirm_micros:
            micros = args.confirm_micros if compiled else (6,)
        else:
            micros = (6, 7, 12, 14, 21, 28, 42, 84) if compiled or not args.compiled_only else (6,)
        for micro in micros:
            row = dict(compiled=compiled, micro=micro, accumulation_steps=84//micro, state='running')
            result['candidates'].append(row)
            write(output/'results.json', result)
            print('CANDIDATE', json.dumps(row), flush=True)
            try:
                reset(micro)
                row['stage'] = 'stress'
                row['stress'] = stress(micro)
                print('STRESS_PASS', compiled, micro, json.dumps(row['stress']), flush=True)
                reset(micro)
                row['stage'] = 'timing'
                row.update(timing(micro, args.samples, 2, f'compiled={compiled}'))
                row['state'] = 'passed'
            except torch.OutOfMemoryError as error:
                row.update(state='out_of_memory', error=str(error))
                print('OOM', compiled, micro, row['stage'], flush=True)
            except Exception as error:
                row.update(state='failed', error=f'{type(error).__name__}: {error}')
                print('FAILED', json.dumps(row), flush=True)
            finally:
                trainer.optimizer.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                write(output/'results.json', result)

    eligible = [row for row in result['candidates'] if row['state'] == 'passed']
    if not eligible:
        raise RuntimeError('No candidate passed')
    eligible.sort(key=lambda row: row['median_pairs_per_second'], reverse=True)
    if args.confirm_micros:
        result['finalists'] = eligible
        result['winner'] = eligible[0]
        result['state'] = 'complete'
        write(output/'results.json', result)
        trainer.logger.wandb_run.finish()
        print('BENCHMARK_COMPLETE', json.dumps(result['winner']), flush=True)
        return
    # Longer confirmation of the two fastest candidates and the active baseline.
    choices = eligible[:2]
    baseline = next((r for r in eligible if not r['compiled'] and r['micro'] == 6), None)
    if baseline is not None and baseline not in choices:
        choices.append(baseline)
    # Reverse the screening order to reduce time/order effects.
    for candidate in reversed(choices):
        compiled, micro = candidate['compiled'], candidate['micro']
        set_mode(compiled)
        reset(micro)
        row = dict(compiled=compiled, micro=micro, stress=candidate['stress'])
        row.update(timing(micro, args.final_samples, 3, 'finalist'))
        result['finalists'].append(row)
        write(output/'results.json', result)
    result['finalists'].sort(key=lambda row: row['median_pairs_per_second'], reverse=True)
    result['winner'] = result['finalists'][0]
    result['state'] = 'complete'
    write(output/'results.json', result)
    trainer.logger.wandb_run.finish()
    print('BENCHMARK_COMPLETE', json.dumps(result['winner']), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--samples', type=int, default=1260)
    parser.add_argument('--final-samples', type=int, default=5040)
    parser.add_argument('--already-stopped', action='store_true')
    parser.add_argument('--compiled-only', action='store_true', help='Repeat compiled grid plus eager micro-6 control')
    parser.add_argument('--confirm-micros', type=int, nargs='+', help='Long confirmation candidates, plus eager micro-6 control')
    parser.add_argument('--steady-warmup', type=int, default=0, help='Untimed pairs at the start of every pass, without restarting the loader')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Must run inside an existing allocation')
    if args.samples % 84 or args.final_samples % 84 or args.steady_warmup % 84:
        raise ValueError('Sample counts must be divisible by 84')
    if args.confirm_micros and any(m < 1 or 84 % m for m in args.confirm_micros):
        raise ValueError('Micro-batches must divide effective batch 84')
    output = working_path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    run = resolve_path(args.run)
    status = json.loads((run/'status.json').read_text())
    checkpoint = resolve_path(status.get('last_completed_checkpoint') or status['resume_from'])
    if not checkpoint.is_file() or checkpoint.stat().st_size < 1_000_000:
        raise RuntimeError('No complete recovery checkpoint')
    write(output/'before_training_status.json', status)
    (output/'before_resolved_config.yaml').write_bytes((run/'resolved_config.yaml').read_bytes())
    pid = training_process(run, allow_absent=args.already_stopped)
    stopped = False
    def interrupted(sig, frame):
        raise SystemExit(128+sig)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        if pid is not None:
            os.kill(pid, signal.SIGTERM)
        stopped = True
        for _ in range(60):
            if pid is None or not Path(f'/proc/{pid}').exists():
                break
            time.sleep(1)
        else:
            # DataLoader/service shutdown can hang after the SIGTERM handler
            # records the interruption. The recovery checkpoint was verified
            # before signalling; only this exact, user-owned run is terminated.
            print('FORCING_STOP_AFTER_CHECKPOINT', pid, flush=True)
            os.kill(pid, signal.SIGKILL)
            for _ in range(30):
                if not Path(f'/proc/{pid}').exists():
                    break
                time.sleep(1)
            else:
                raise RuntimeError('Training process still present; benchmark cancelled')
        print('TRAINING_STOPPED', pid, 'RESUME_CHECKPOINT', str(checkpoint), flush=True)
        benchmark(args, output)
    except BaseException as error:
        write(output/'failure.json', dict(error=f'{type(error).__name__}: {error}'))
        print('BENCHMARK_ERROR', repr(error), flush=True)
    finally:
        if stopped:
            if pid is not None and Path(f'/proc/{pid}').exists():
                raise RuntimeError('Original process still exists; refusing duplicate training')
            write(output/'resuming.json', dict(checkpoint=str(checkpoint), run=str(run), time=time.time()))
            print('RESUMING_TRAINING', str(checkpoint), flush=True)
            log = os.open(str(run)+'.log', os.O_WRONLY | os.O_APPEND)
            os.dup2(log, 1)
            os.dup2(log, 2)
            os.close(log)
            os.execv(sys.executable, [sys.executable, '-u', 'scripts/run_allen_pretraining.py',
                                     '--output', str(run), '--resume', str(checkpoint)])


if __name__ == '__main__':
    main()
