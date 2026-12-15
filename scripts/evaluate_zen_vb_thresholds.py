"""Evaluate frozen ZEN VB reward checkpoints with a validation-selected threshold.

Each decoder gets one cutoff. Both the default and tuned decisions use exactly
the same dropout-disabled EMA scores. Recording means give each session equal
weight regardless of trial count. No fitting or checkpoint reselection occurs.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))


def prepare(rows, probabilities):
    p = np.asarray(probabilities, dtype=np.float64)
    y = np.array([r['label'] for r in rows])
    if (p.shape != (len(rows),) or not rows or not np.all(np.isfinite(p))
            or np.any((p < 0) | (p > 1)) or not np.isin(y, [0, 1]).all()):
        raise ValueError('Invalid probabilities or reward labels')
    sessions, idx = np.unique([r['recording_id'] for r in rows], return_inverse=True)
    y = y.astype(int)
    counts = np.bincount(2 * idx + y, minlength=2 * len(sessions)).reshape(-1, 2)
    if not counts.all():
        raise ValueError('Every recording must have both classes')
    return p, y, sessions, idx, counts


def fit_threshold(validation, probabilities):
    """Maximize mean recording BAcc for strict p > cutoff, never splitting ties."""
    p, y, sessions, idx, counts = prepare(validation, probabilities)
    levels, group = np.unique(p, return_inverse=True)
    # Start with all positive. Crossing a probability flips that entire group.
    delta = (1 - 2 * y) / (2 * len(sessions) * counts[idx, y])
    values = 0.5 + np.r_[0., np.cumsum(np.bincount(group, weights=delta))]
    # Test every distinct attainable classification plus the exact default.
    candidates = np.r_[0., (levels[1:] + levels[:-1]) / 2, 0.5, 1.]
    scores = values[np.searchsorted(levels, candidates, side='right')]
    tied = np.flatnonzero(scores >= scores.max() - 1e-12)
    best = min(tied, key=lambda i: (abs(candidates[i] - .5), candidates[i]))
    return float(candidates[best])


def evaluate(rows, probabilities, threshold):
    p, y, sessions, idx, counts = prepare(rows, probabilities)
    results = []
    for i, session in enumerate(sessions):
        here = idx == i
        stats = {'recording_id': str(session), 'trials': int(here.sum()),
                 'rewarded': int(counts[i, 1])}
        for name, cutoff in [('default', .5), ('tuned', threshold)]:
            predicted = p[here] > cutoff
            sensitivity = predicted[y[here] == 1].mean()
            specificity = (~predicted[y[here] == 0]).mean()
            stats.update({name + '_tpr': float(sensitivity), name + '_tnr': float(specificity),
                          name + '_bacc': float((sensitivity + specificity) / 2)})
        results.append(stats)
    return results


def cache_key(cfg, encoder):
    """Reuse trial inputs only for exactly the same tokenizer and neuron index."""
    from omegaconf import OmegaConf
    from src.artifacts.store import digest

    settings = OmegaConf.to_container(cfg, resolve=True)
    return digest(dict(unit_index=encoder.id_to_idx_map, context=encoder.ctx_duration,
                       options={k: settings.get(k) for k in (
                           'dataset', 'data_root', 'eval_transform', 'unit_encoder_window_gap',
                           'decoder', 'ccf', 'batch_size')}))


def make_cache(cfg, protocol, model, encoder, workers):
    from hydra.utils import instantiate
    from src.decoding.behavior_wrapper import ZenBehaviorDatasetWrapper
    from src.decoding.ccf import connect_ccf
    from src.decoding.loss_landscape import cache_batches
    from src.samplers.trial_sampler import TrialSampler

    datasets = []
    for split, regime in [('val', 'pretrain'), ('test', 'eval')]:
        ds = ZenBehaviorDatasetWrapper(instantiate(
            cfg.dataset, root=cfg.data_root, regime=regime, recording_ids=None, split=split,
            transform=instantiate(cfg.eval_transform)), allow_none_sample=True)
        ds.connect_unit_encoder(encoder, cfg.unit_encoder_window_gap)
        ds.unit_enc_tokenizer = encoder.tokenizer
        ds.connect_decoder(model)
        datasets.append(ds)
    ccf = connect_ccf(model, datasets, cfg.ccf, cfg.artifact_root) if cfg.get('ccf') else None
    data = {}
    for ds in datasets:
        split = ds.split
        indices = list(TrialSampler(ds.get_sampling_intervals()))
        batches, rows, checksum = cache_batches(ds, indices, cfg.batch_size, workers)
        records = protocol['recordings'][split]
        if set(r['recording_id'] for r in rows) != set(records) or len(records) != 15:
            raise ValueError(f'Unexpected {split} recording set')
        for rid, rec in records.items():
            labels = [r['label'] for r in rows if r['recording_id'] == rid]
            if (len(labels), sum(labels)) != (rec['windows'], rec['rewarded']):
                raise ValueError(f'Trial coverage differs for {split} {rid}')
        print(f'Cached {split}: {len(rows)} trials', flush=True)
        data[split] = batches, rows, checksum
    return data, ccf


def predict(model, encoder, batches):
    import torch
    from src.utils.util import move_to_device

    if any(m.training for m in model.modules()) or encoder.training:
        raise ValueError('Evaluation requires disabled dropout')
    scores = []
    with torch.no_grad():
        for batch in batches:
            x, y = move_to_device(batch, torch.device('cuda'))
            with torch.autocast('cuda', dtype=torch.bfloat16):
                features = encoder(**x['encoder_input'])
                logits = model(features, **x['decoder_input'], query_ts=y['ts'], query_seqlen=y['seqlen'])
            # Keep the original ZEN sigmoid precision, including ties near 0.5.
            if not torch.isfinite(logits).all():
                raise ValueError('Nonfinite decoder output')
            scores.append(torch.sigmoid(logits).float().flatten().cpu().numpy())
    return np.concatenate(scores)


def evaluate_one(store, cid, caches, folder, workers):
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from src.artifacts.lifecycle import atomic_json
    from src.decoding.loss_landscape import write_csv
    from src.decoding.protocol import decoder_protocol

    recipe = store.read('checkpoints', cid, verify=False)['recipe']
    train = recipe['training']
    cfg = OmegaConf.create(train['config'])
    if (train['checkpoint_role'] != 'best' or train['family'] != 'ZEN'
            or cfg.task != 'reward' or cfg.dataset.reward_protocol != 'change_aligned'
            or cfg.dataset.context_window != .8 or cfg.seed != 42 or cfg.batch_size != 128
            or not cfg.model_ema.enable or cfg.unit_encoder_train.enable or cfg.precision != 'bf16'
            or cfg.unit_encoder.dataset_id != 'allen_visual_behavior'
            or cfg.unit_encoder.missing_policy != 'error' or Path(cfg.artifact_root).resolve() != store.root):
        raise ValueError('Expected a selected seed-42 change-aligned VB reward checkpoint')
    print(f"Loading {train['run_id']} {cid}", flush=True)
    checkpoint = torch.load(store.checkpoint_path(cid), map_location='cpu', weights_only=False)
    protocol = decoder_protocol(cfg)
    if (checkpoint['run_id'] != train['run_id'] or checkpoint['epoch'] + 1 != train['completed_epochs']
            or checkpoint['decoder_protocol'] != protocol
            or checkpoint['train_step'] != train['train_step']):
        raise ValueError('Checkpoint identity, epoch or recording protocol differs')
    encoder = instantiate(cfg.unit_encoder).eval()
    if any(checkpoint['embedding_provenance'].get(k) != v for k, v in encoder.provenance.items()):
        raise ValueError('Saved and restored embedding sources differ')
    model = instantiate(cfg.decoder, encoder=encoder, ctx_duration=cfg.dataset.context_window, dim_out=1)
    model.load_state_dict(checkpoint['ema_decoder_state_dict'], strict=True)
    model.eval()
    has_ccf = bool(cfg.get('ccf'))
    if has_ccf != bool(getattr(model, 'requires_ccf', False)):
        raise ValueError('Anatomical decoder and input disagree')
    key = cache_key(cfg, encoder)
    if key not in caches:
        caches[key] = make_cache(cfg, protocol, model, encoder, workers)
    data, coords = caches[key]
    saved = checkpoint.get('ccf_provenance')
    if saved is not None:
        saved = dict(saved, coverage={s: saved['coverage'][s] for s in ('val', 'test')})
    if coords != saved:
        raise ValueError('Restored CCF metadata differs from saved decoder')
    del checkpoint
    model, encoder = model.cuda(), encoder.cuda()
    summary = dict(run_id=train['run_id'], checkpoint=cid, decoder_epoch=train['completed_epochs'],
                   ccf=has_ccf, collection_id=cfg.unit_encoder.get('collection_id'),
                   embedding_sha256=encoder.provenance.get('sha256'), input_layout=key)
    scores, per_session, trials = {}, [], []
    for split in ('val', 'test'):
        batches, rows, fingerprint = data[split]
        probabilities = predict(model, encoder, batches)
        if split == 'val':
            summary['threshold'] = fit_threshold(rows, probabilities)
        stats = evaluate(rows, probabilities, summary['threshold'])
        summary[split + '_input_sha256'] = fingerprint
        for name in ('default', 'tuned'):
            scores[split + '_' + name] = float(np.mean([s[name + '_bacc'] for s in stats]))
        per_session.extend(dict(split=split, **s) for s in stats)
        trials.extend(dict(split=split, **r, probability=float(p)) for r, p in zip(rows, probabilities))
    if scores['val_tuned'] < scores['val_default'] - 1e-12:
        raise RuntimeError('Threshold selection degraded validation performance')
    summary.update(scores)
    folder.mkdir()
    write_csv(folder / 'predictions.csv', trials)
    write_csv(folder / 'recordings.csv', per_session)
    atomic_json(folder / 'summary.json', summary)
    print(f"{train['run_id']} threshold={summary['threshold']:.5f} "
          f"test {scores['test_default']:.5f} -> {scores['test_tuned']:.5f}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local', action='store_true', required=True, help='Authorized workstation GPU')
    parser.add_argument('--artifact-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--checkpoints', nargs='+', required=True)
    args = parser.parse_args()
    if len(set(args.checkpoints)) != len(args.checkpoints) or args.workers < 0:
        parser.error('Expected unique checkpoint IDs and nonnegative worker count')
    os.environ['WANDB_MODE'] = 'disabled'
    from src.artifacts.lifecycle import atomic_json, working_path
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp
    from src.decoding.loss_landscape import write_csv
    from src.utils.util import seed_everything
    import torch

    store = ArtifactStore(args.artifact_root)
    output = working_path(args.output, root=store.root)
    output.mkdir(exist_ok=True, parents=True)
    results = output / 'evaluation'
    results.mkdir()
    seed_everything(42)
    method = dict(operation='zen_vb_validation_threshold', checkpoints=args.checkpoints,
                  rule='sigmoid > threshold, validation mean of recording balanced accuracies',
                  tie_break='default or nearest midpoint to 0.5 then lower threshold',
                  inference='EMA, dropout off, bf16 autocast, native sigmoid', workers=args.workers,
                  gpu=torch.cuda.get_device_name(), implementation=implementation_stamp(),
                  script_sha256=file_digest(Path(__file__)))
    atomic_json(results / 'method.json', method)
    state = dict(status='running', completed=0, total=len(args.checkpoints))
    cache, rows = {}, []
    previous_tempdir = tempfile.tempdir
    try:
        # Avoid the Linux socket path length limit for DataLoader workers.
        with tempfile.TemporaryDirectory(dir='/tmp', prefix='zen-') as scratch:
            tempfile.tempdir = scratch
            for cid in args.checkpoints:
                state['current'] = cid
                atomic_json(output / 'status.json', state)
                rows.append(evaluate_one(store, cid, cache, results / cid, args.workers))
                state['completed'] = len(rows)
                write_csv(results / 'scores.csv', rows)
            tempfile.tempdir = previous_tempdir
        parents = [dict(kind='checkpoints', id=c) for c in args.checkpoints]
        with store.build('analyses', method, 'ZEN VB validation threshold evaluation', parents) as (stage, aid):
            if stage is not None:
                shutil.copytree(results, stage, dirs_exist_ok=True)
        store.read('analyses', aid)
        state.update(status='complete', analysis_id=aid)
    except BaseException as exc:
        state.update(status='failed', error=str(exc))
        raise
    finally:
        tempfile.tempdir = previous_tempdir
        atomic_json(output / 'status.json', state)


if __name__ == '__main__':
    main()
