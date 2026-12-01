"""Per-dataset animal-held-out rate decoding across all extracted checkpoints."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path

from scripts.plot_visual_region_decoding_epochs import write_csv

DATASETS = ('allen_visual_behavior', 'allen_visual_coding', 'ibl_brain_wide_bench_2026')
TARGETS = ('raw_hz', 'log1p_hz')


def rate_probe(x, rates, groups):
    import numpy as np
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import GroupKFold
    x, rates, groups = np.asarray(x, dtype=np.float64), np.asarray(rates), np.asarray(groups)
    if (x.ndim != 2 or len(x) != len(rates) or len(groups) != len(rates)
            or not np.isfinite(x).all() or not np.isfinite(rates).all() or np.any(rates < 0)
            or np.std(rates) == 0 or len(set(groups)) < 5):
        raise ValueError('Need finite embeddings, varying nonnegative rates and at least five animals')
    targets = np.column_stack([rates, np.log1p(rates)])
    predicted = np.full_like(targets, np.nan)
    fold_ids = np.full(len(rates), -1, dtype=int)
    weights, intercepts = [], []
    for fold, (train, test) in enumerate(GroupKFold(5).split(x, groups=groups)):
        if set(groups[train]) & set(groups[test]):
            raise ValueError('Animal leakage')
        model = LinearRegression().fit(x[train], targets[train])
        predicted[test] = model.predict(x[test])
        fold_ids[test] = fold
        weights.append(model.coef_)
        intercepts.append(model.intercept_)
    if not np.isfinite(predicted).all() or np.any(fold_ids < 0):
        raise ValueError('Incomplete out-of-fold predictions')
    return dict(targets=targets, predictions=predicted, folds=fold_ids,
                coefficients=np.stack(weights), intercepts=np.stack(intercepts))


def evaluate(task):
    import h5py
    import numpy as np
    from sklearn.metrics import mean_absolute_error, r2_score
    from src.artifacts.store import ArtifactStore, digest, file_digest, write_json
    store_root, entry, output = task
    store, output = ArtifactStore(store_root), Path(output)
    output.mkdir()
    folder = store.path('collections', entry['collection_id'])
    manifest = store.read('collections', entry['collection_id'], verify=False)
    if manifest['recipe'] != entry['recipe']:
        raise ValueError('Collection recipe differs from extraction plan')
    if file_digest(folder / 'index.json') != manifest['files']['index.json']:
        raise ValueError('Invalid collection index')
    index = json.loads((folder / 'index.json').read_text())
    if [(r['dataset_id'], r['session_id']) for r in index['sessions']] != [
            (r['dataset_id'], r['session_id']) for r in entry['recipe']['selection']]:
        raise ValueError('Session selection mismatch')
    variant, epoch = entry['label'].rsplit('-E', 1)
    epoch = int(epoch)
    metrics, fold_metrics, cohort, provenance, pooling = [], [], [], [], []
    for dataset in DATASETS:
        rows, blocks = [], []
        for session in index['sessions']:
            if session['dataset_id'] != dataset:
                continue
            shard = session['shard']
            hashes = {}
            for filename in ('units.json', 'windows.json'):
                relative = f'{shard}/{filename}'
                hashes[filename] = file_digest(folder / relative)
                if hashes[filename] != manifest['files'][relative]:
                    raise ValueError('Metadata checksum mismatch')
            units = json.loads((folder / shard / 'units.json').read_text())
            windows = json.loads((folder / shard / 'windows.json').read_text())
            with h5py.File(folder / shard / 'embeddings.h5', 'r') as source:
                values = source['unit_mean'][:]
                counts = source['observation_count'][:]
            if (values.shape != (len(units), index['dimension']) or len(units) != session['units']
                    or len(windows) != session['windows'] or counts.shape != (len(units),)
                    or not np.all(counts == len(windows)) or not np.isfinite(values).all()
                    or any(r['dataset_id'] != dataset or r['session_id'] != session['session_id'] for r in units)):
                raise ValueError('Invalid session means or pooling')
            rows.extend(units)
            blocks.append(values)
            provenance.append(dict(shard=shard, metadata_sha256=hashes,
                unit_mean_sha256=hashlib.sha256(values.tobytes()).hexdigest(),
                observation_count_sha256=hashlib.sha256(counts.tobytes()).hexdigest(),
                published_hdf5_sha256=manifest['files'][f'{shard}/embeddings.h5']))
            pooling.append(dict(dataset=dataset, session=session['session_id'], windows_sha256=hashes['windows.json']))
        if not rows or len({r['unit_uid'] for r in rows}) != len(rows):
            raise ValueError('Missing or duplicated neurons')
        x = np.concatenate(blocks)
        del blocks
        rates = np.array([r['firing_rate_hz'] for r in rows], dtype=np.float64)
        groups = np.array([r['subject_uid'] for r in rows])
        features = [('full', x)]
        if variant == 'NuCLR-RD':
            layout = entry['recipe']['embedding_layout']
            if layout['rate_coordinate'] != 0 or layout['content_coordinates'] != list(range(1, x.shape[1])):
                raise ValueError('Unexpected RD embedding layout')
            features.extend([('content_only', x[:, 1:]), ('rate_coordinate_only', x[:, :1])])
        arrays = dict(unit_uid=np.array([r['unit_uid'] for r in rows]), animal=groups, rates=rates)
        reference_folds = None
        for representation, values in features:
            print(f'FIT {entry["label"]} {dataset} {representation}: {len(rows):,} neurons', flush=True)
            fit = rate_probe(values, rates, groups)
            if reference_folds is None:
                reference_folds = fit['folds']
                cohort.extend(dict(unit_uid=r['unit_uid'], dataset=dataset, animal=r['subject_uid'],
                                   session=r['session_uid'], rate=r['firing_rate_hz'], fold=int(fold))
                              for r, fold in zip(rows, reference_folds))
            elif not np.array_equal(reference_folds, fit['folds']):
                raise ValueError('Representation fold mismatch')
            for key, value in fit.items():
                arrays[f'{representation}_{key}'] = value
            for column, target in enumerate(TARGETS):
                y, predicted = fit['targets'][:, column], fit['predictions'][:, column]
                key = dict(variant=variant, epoch=epoch, dataset=dataset, representation=representation, target=target)
                record = dict(**key, neurons=len(rows), animals=len(set(groups)), zero_rate_neurons=int(sum(rates == 0)),
                    dimensions=values.shape[1], r2=float(r2_score(y, predicted)), mae=float(mean_absolute_error(y, predicted)))
                metrics.append(record)
                for fold in range(5):
                    test = fit['folds'] == fold
                    fold_metrics.append(dict(**key, fold=fold, neurons=int(sum(test)),
                        r2=float(r2_score(y[test], predicted[test])), mae=float(mean_absolute_error(y[test], predicted[test]))))
                print(json.dumps(record), flush=True)
        if variant == 'NuCLR-RD':
            arrays['direct_rate_coordinate'] = x[:, 0]
            metrics.append(dict(variant=variant, epoch=epoch, dataset=dataset, representation='direct_rate_coordinate',
                target='raw_hz', neurons=len(rows), animals=len(set(groups)), zero_rate_neurons=int(sum(rates == 0)),
                dimensions=1, r2=float(r2_score(rates, x[:, 0])), mae=float(mean_absolute_error(rates, x[:, 0]))))
        np.savez_compressed(output / f'{dataset}_probes.npz', **arrays)
    write_csv(output / 'cohort.csv', cohort)
    write_csv(output / 'metrics.csv', metrics)
    write_csv(output / 'fold_metrics.csv', fold_metrics)
    write_json(output / 'consumed_payloads.json', provenance)
    result = dict(label=entry['label'], cohort_identity=digest(cohort), pooling_identity=digest(pooling),
                  consumed_payloads_sha256=digest(provenance), metrics=metrics)
    write_json(output / 'index.json', result)
    return result


def plot(folder, metrics, target, zoom=False):
    import math
    import matplotlib.pyplot as plt
    names = ['Allen Visual Behavior', 'Allen Visual Coding', 'IBL']
    styles = [('NuCLR', 'full', 'NuCLR', '#2769b3', 'o', '-'),
              ('NuCLR-RD', 'full', 'NuCLR-RD: full', '#d45a38', 's', '-'),
              ('NuCLR-RD', 'content_only', 'NuCLR-RD: content only', '#238a74', '^', '--')]
    plotted = [r['r2'] for r in metrics if r['target'] == target and r['representation'] in ('full', 'content_only')]
    bottom = math.floor((min(plotted) - .005) * 100) / 100 if zoom else min(-.05, min(plotted) - .05)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.3), sharey=True, layout='constrained')
    for ax, dataset, name in zip(axes, DATASETS, names):
        for variant, space, label, color, marker, line in styles:
            selected = sorted([r for r in metrics if r['variant'] == variant and r['dataset'] == dataset
                               and r['representation'] == space and r['target'] == target], key=lambda r: r['epoch'])
            ax.plot([r['epoch'] for r in selected], [r['r2'] for r in selected],
                    color=color, marker=marker, linestyle=line, linewidth=2, label=label)
        record = selected[0]
        ax.set(title=f"{name}\n{record['neurons']:,} neurons · {record['animals']} animals", xlabel='Epoch',
               xticks=[5, 10, 15, 20, 25, 30], xlim=(4, 31), ylim=(bottom, 1.002 if zoom else 1.03))
        if not zoom:
            ax.axhline(0, color='#888888', linewidth=.8)
        ax.ticklabel_format(axis='y', style='plain', useOffset=False)
        ax.grid(axis='y', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Animal-held-out firing-rate R²' + (' (zoomed axis)' if zoom else ''))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=3, frameon=False)
    scale = 'Firing rate in Hz' if target == 'raw_hz' else 'ln(1 + firing rate / Hz)'
    fig.suptitle(f'Firing-rate information recoverable from embeddings\n{scale} · five-fold linear regression within each dataset', fontsize=14)
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(folder / f'rate_encoding_{target}{"_zoom" if zoom else ""}.{extension}', dpi=200, facecolor='white', bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--extraction', type=Path, required=True)
    parser.add_argument('--store', type=Path, default=Path('artifacts'))
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Use an existing CPU Slurm allocation')
    if not 1 <= args.workers <= int(os.environ['SLURM_CPUS_PER_TASK']):
        raise ValueError('Invalid CPU worker count')
    import matplotlib
    matplotlib.use('Agg')
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    root = args.extraction.resolve(strict=True)
    entries = json.loads((root / 'plan.json').read_text())['collections']
    completed = json.loads((root / 'completed.json').read_text())['collections']
    if {r['collection_id'] for r in completed} != {r['collection_id'] for r in entries}:
        raise ValueError('Extraction is incomplete')
    recipe = dict(operation='per_dataset_rate_encoding_trajectories_v1',
        plan_sha256=file_digest(root / 'plan.json'), script_sha256=file_digest(__file__), implementation=implementation_stamp(),
        selection='all_recorded_neurons_all_regions_including_zero_rate; same_neurons_and_windows_across_checkpoints',
        targets=list(TARGETS), pooling='per_neuron_mean_over_extracted_windows; rate_spike_count_over_same_total_window_duration',
        probe='OLS_with_intercept_multioutput_raw_Hz_and_log1p_Hz; no_hyperparameters_no_clipping',
        validation='five_GroupKFold_animal_folds_within_dataset; identical_units_rates_and_folds_verified_across_checkpoints',
        metric='pooled_out_of_fold_R2_and_MAE; equal_weight_per_neuron',
        spaces=['full', 'RD_content_only', 'RD_rate_coordinate_only', 'RD_direct_rate_coordinate_without_probe'],
        verification='published_metadata_checksums; consumed_unit_mean/counts_hashed; window_level_HDF5_payload_not_reread',
        caveat='Linear recoverability of time-averaged rates, not temporal rate tracking or total information. '
               'Animals held out from probes were included in encoder pretraining. Single-seed point estimates.')
    store = ArtifactStore(args.store)
    for entry in entries:
        checkpoint = store.read('checkpoints', entry['checkpoint_id'])
        if checkpoint['recipe']['training']['completed_epochs'] != int(entry['label'].rsplit('-E', 1)[1]):
            raise ValueError('Epoch metadata mismatch')
    with store.build('analyses', recipe, 'Firing-rate decoding across epochs by dataset',
                     [dict(kind='collections', id=e['collection_id']) for e in entries]) as (stage, aid):
        if stage is not None:
            tasks = [(str(store.root), entry, str(stage / entry['label'])) for entry in entries]
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
                results = list(pool.map(evaluate, tasks))
            for key in ('cohort_identity', 'pooling_identity'):
                if len({r[key] for r in results}) != 1:
                    raise ValueError(f'Mismatched {key}')
            metrics = [row for result in results for row in result['metrics']]
            write_csv(stage / 'metrics.csv', metrics)
            write_json(stage / 'provenance.json', results)
            for target in TARGETS:
                plot(stage, metrics, target)
                plot(stage, metrics, target, zoom=True)
            write_json(stage / 'index.json', dict(primary_plot='rate_encoding_raw_hz.png',
                secondary_plot='rate_encoding_log1p_hz.png', metrics='metrics.csv', caveat=recipe['caveat'],
                details='Per-checkpoint folders contain cohorts, fold metrics, weights and OOF predictions for every dataset.'))
    result = dict(analysis_id=aid, directory=str(store.path('analyses', aid)))
    write_json(root / 'rate_encoding_analysis.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
