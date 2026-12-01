"""Bounded training-memory and input-pipeline diagnostics; no checkpoints saved."""

import csv
import json
import os
from pathlib import Path
import subprocess
import time
import threading
from collections import Counter

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.datasets.constrastive_wrapper import ContrastiveDatasetWrapper
from src.trainers.gradient_accumulation import GradientAccumulator
from src.utils import instantiate, move_to_device
from src.utils.run_resources import check_free_storage, require_idle_gpu


def write_rows(path, rows):
    if rows:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with Path(path).open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def check_other_processes():
    raw = subprocess.check_output([
        'nvidia-smi', '-i', '0', '--query-compute-apps=pid',
        '--format=csv,noheader,nounits'], text=True)
    others = [line.strip() for line in raw.splitlines()
              if line.strip() and line.strip() != str(os.getpid())]
    if others:
        raise RuntimeError(f'Another GPU process appeared; stopping diagnostic: {others}')


def loss_forward(trainer, batch):
    with torch.autocast('cuda', dtype=trainer.precision.dtype):
        z = trainer.model(**batch['model_inputs'])
        kwargs = {}
        if trainer.rate_separation:
            kwargs['firing_rate_hz'] = batch['model_inputs']['bins'].float().sum(1) / trainer.cfg.views.duration
        loss, logs = trainer.ssl_loss(
            x=z, seqlen=batch['unit_seqlen'], unit_ids=batch['unit_ids'],
            probe_ids=batch['probe_ids'], prefix='train/', **kwargs)
    if not torch.isfinite(loss):
        raise RuntimeError('Nonfinite diagnostic loss')
    return loss, logs


def memory_gib():
    return torch.cuda.memory_allocated() / 2**30


def profile_candidate(output, config, size, pipeline_only=False):
    output = Path(output)
    require_idle_gpu('0')
    check_free_storage(output, 2)
    torch.set_num_threads(1)
    with initialize_config_dir(config_dir=str(Path.cwd() / 'configs'), version_base='1.2'):
        cfg = compose(config_name=config)
    # Diagnostic sizes are explicit; the source training configuration is untouched.
    cfg.batch_size = size * 27
    cfg.micro_batch_size = size
    cfg.ckpt.enable = False
    cfg.ckpt.load_from = None
    cfg.ckpt.resume = False
    cfg.ckpt.dir = str(output / f'diagnostic_{size}' / 'checkpoints')
    cfg.wandb.mode = 'disabled'
    cfg.wandb.dir = str(output / f'diagnostic_{size}')
    cfg.save_embs.enable = False
    OmegaConf.update(cfg, 'disable_pbar', True, force_add=True)
    trainer = instantiate(cfg.trainer, cfg=cfg)
    base = trainer.train_dataset.dataset
    records = []
    for rid, (dataset, session, desc) in base._recordings.items():
        counts = Counter(row['probe_uid'] for row in desc['rows'])
        records.append(dict(recording_id=rid, dataset=dataset, session=session,
                            neurons=len(desc['rows']), probes=len(counts),
                            largest_probe=max(counts.values())))
    write_rows(output / 'inventory.csv', records)
    results = []
    selected = []
    for dataset in sorted({row['dataset'] for row in records}):
        rows = sorted((row for row in records if row['dataset'] == dataset), key=lambda row: row['neurons'])
        selected.extend([('median_recording', rows[len(rows)//2]), ('largest_recording', rows[-1])])
        largest_probe = max(rows, key=lambda row: row['largest_probe'])
        if largest_probe['recording_id'] not in {rows[-1]['recording_id'], rows[len(rows)//2]['recording_id']}:
            selected.append(('largest_probe_recording', largest_probe))
    for selection, record in ([] if pipeline_only else selected):
        check_other_processes()
        dataset, session, desc = base._recordings[record['recording_id']]
        start, end = max(desc['intervals'], key=lambda pair: pair[1]-pair[0])
        duration = cfg.views.duration
        start += (end-start-duration) / 2
        before = time.perf_counter()
        data = base.registry.window(dataset, session, start, start+duration, desc)
        read_seconds = time.perf_counter()-before
        before = time.perf_counter()
        item = dict(model_inputs=trainer.model.tokenize(data), unit_seqlen=len(data.units),
                    unit_ids=data.units.id.tolist(), probe_ids=data.units.probe_id.tolist())
        tokenize_seconds = time.perf_counter()-before
        # Same real window repeated: a shape/memory stress test, not a learning evaluation.
        cpu = ContrastiveDatasetWrapper.collate([(item, item)] * size, two_view=True)
        row = dict(micro_batch_size=size, selection=selection, **record,
                   read_seconds=read_seconds, tokenize_seconds=tokenize_seconds,
                   neuron_views=int(cpu['model_inputs']['bins'].shape[0]),
                   bins_per_neuron=int(cpu['model_inputs']['bins'].shape[1]),
                   tokens_per_neuron=trainer.model.num_latents,
                   dropout='disabled_for_population_stress')
        batch = loss = None
        try:
            torch.cuda.empty_cache()
            # Warm up kernels and allocate Adam state before timed measurements.
            for repeat in range(4):
                trainer.optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                baseline = memory_gib()
                began = time.perf_counter()
                batch = move_to_device(cpu, trainer.device)
                torch.cuda.synchronize()
                transfer_end = time.perf_counter()
                loss, _ = loss_forward(trainer, batch)
                torch.cuda.synchronize()
                forward_end = time.perf_counter()
                forward_memory = memory_gib()
                loss.backward()
                torch.cuda.synchronize()
                backward_end = time.perf_counter()
                backward_memory = memory_gib()
                trainer.optimizer.step()
                torch.cuda.synchronize()
                ended = time.perf_counter()
                if repeat == 1:
                    timings = []
                if repeat >= 1:
                    timings.append([transfer_end-began, forward_end-transfer_end,
                                    backward_end-forward_end, ended-backward_end])
                row.update(baseline_gib=baseline, after_forward_gib=forward_memory,
                           after_backward_gib=backward_memory,
                           peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                           peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
                del batch, loss
                batch = loss = None
            mean = np.mean(timings, axis=0)
            row.update(status='passed', transfer_seconds=mean[0], forward_seconds=mean[1],
                       backward_seconds=mean[2], optimizer_seconds=mean[3],
                       step_seconds=mean.sum(), pairs_per_second=size/mean.sum())
        except torch.OutOfMemoryError:
            row.update(status='out_of_memory', peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
        finally:
            del batch, loss, cpu, item, data
            trainer.optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
        results.append(row)
        write_rows(output / f'stress_{size}.csv', results)
        print('CASE ' + json.dumps(row), flush=True)
        if row['status'] == 'out_of_memory':
            # A fresh subprocess handles the next size; avoid relying on post-OOM state.
            return

    check_other_processes()
    loader = iter(trainer.train_loader)
    accumulator = GradientAccumulator(trainer.optimizer, weighted=True)
    pipeline = []
    torch.cuda.reset_peak_memory_stats()
    # Compare the same 810 measured window pairs at sizes 1 and 3, after 81 warm-up
    # pairs, retaining the production effective batch of 81 where divisible.
    accumulation = 81 // size if 81 % size == 0 else 27
    telemetry = []
    stop = threading.Event()
    def monitor():
        while not stop.is_set():
            raw = subprocess.check_output([
                'nvidia-smi', '-i', '0',
                '--query-gpu=utilization.gpu,memory.used,power.draw',
                '--format=csv,noheader,nounits'], text=True)
            utilization, memory, power = map(float, raw.strip().split(','))
            telemetry.append(dict(monotonic_seconds=time.perf_counter(), utilization_percent=utilization,
                                  memory_mib=memory, power_w=power))
            stop.wait(1)
    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()
    for step in range(11 * accumulation):
        if step % 9 == 0:
            check_other_processes()
        torch.cuda.synchronize()
        began = time.perf_counter()
        cpu = next(loader)
        ready = time.perf_counter()
        units = 0 if cpu is None else int(cpu['model_inputs']['bins'].shape[0])
        pairs = 0 if cpu is None else len(cpu['unit_seqlen']) // 2
        batch = loss = None
        # Match the trainer: tokenizer-rejected windows can leave an empty batch.
        if cpu is not None:
            batch = move_to_device(cpu, trainer.device)
            loss, logs = loss_forward(trainer, batch)
            accumulator.backward(loss, logs)
        if (step+1) % accumulation == 0:
            accumulator.step()
        torch.cuda.synchronize()
        ended = time.perf_counter()
        pipeline.append(dict(step=step, measured=step>=accumulation, micro_batch_size=size,
                             monotonic_seconds=began,
                             loader_wait_seconds=ready-began, compute_seconds=ended-ready,
                             total_seconds=ended-began, neuron_views=units,
                             usable_pairs=pairs,
                             peak_gib=torch.cuda.max_memory_allocated()/2**30))
        del cpu, batch, loss
    stop.set()
    monitor_thread.join(timeout=5)
    write_rows(output / f'pipeline_{size}.csv', pipeline)
    write_rows(output / f'telemetry_{size}.csv', telemetry)
    print(f'COMPLETE micro_batch_size={size}', flush=True)
    trainer.logger.wandb_run.finish()
