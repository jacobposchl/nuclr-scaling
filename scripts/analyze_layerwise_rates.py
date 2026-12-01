"""Animal-held-out rate probes across layers of final NuCLR and NuCLR-RD encoders."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path

from scripts.plot_rate_encoding_epochs import DATASETS, TARGETS, rate_probe
from scripts.plot_visual_region_decoding_epochs import write_csv

LAYERS = ['input_projection', 'temporal_1', 'temporal_2'] + [
    f'spatiotemporal_{i}_{stage}' for i in range(1, 5) for stage in ('spatial', 'temporal')
] + ['output']
TICKS = ['Input', 'T1', 'T2'] + [f'ST{i}:{stage}' for i in range(1, 5) for stage in ('S', 'T')] + ['Output']


def evaluate(task):
    import numpy as np
    from sklearn.metrics import mean_absolute_error, r2_score
    from src.artifacts.store import ArtifactStore, digest, file_digest, write_json
    root, source_id, entry, dataset, destination = task
    store, destination = ArtifactStore(root), Path(destination)
    destination.mkdir()
    folder = store.path('collections', entry['collection_id'])
    manifest = store.read('collections', entry['collection_id'], verify=False)
    if file_digest(folder / 'index.json') != manifest['files']['index.json']:
        raise ValueError('Corrupt layer collection index')
    index = json.loads((folder / 'index.json').read_text())
    if set(index['layers']) != set(LAYERS):
        raise ValueError('Unexpected encoder stages')
    rows, blocks = [], {name: [] for name in LAYERS}
    for session in index['sessions']:
        if session['dataset_id'] != dataset:
            continue
        shard = session['shard']
        for name in ('units.json', 'windows.json', 'layer_means.npz'):
            relative = f'{shard}/{name}'
            if file_digest(folder / relative) != manifest['files'][relative]:
                raise ValueError('Layer collection checksum mismatch')
        units = json.loads((folder / shard / 'units.json').read_text())
        if len(units) != session['units'] or any(r['dataset_id'] != dataset for r in units):
            raise ValueError('Invalid layer cohort')
        rows.extend(units)
        with np.load(folder / shard / 'layer_means.npz') as saved:
            for name in LAYERS:
                values = saved[name]
                if values.shape != (len(units), index['layers'][name]):
                    raise ValueError('Invalid layer dimensions')
                blocks[name].append(values)
    uids = np.array([r['unit_uid'] for r in rows])
    groups = np.array([r['subject_uid'] for r in rows])
    rates = np.array([r['firing_rate_hz'] for r in rows])
    if len(set(uids)) != len(rows):
        raise ValueError('Duplicate neurons')
    variant, epoch = entry['label'].rsplit('-E', 1)
    space = 'full' if variant == 'NuCLR' else 'content_only'
    with np.load(store.path('analyses', source_id) / entry['label'] / f'{dataset}_probes.npz') as prior:
        for name, value in [('unit_uid', uids), ('animal', groups), ('rates', rates)]:
            np.testing.assert_array_equal(value, prior[name])
        prior_folds = prior[f'{space}_folds']
        prior_predictions = prior[f'{space}_predictions']
    np.savez_compressed(destination / 'cohort.npz', unit_uid=uids, animal=groups, rates=rates, folds=prior_folds)
    metrics, fold_metrics = [], []
    for number, name in enumerate(LAYERS):
        values = np.concatenate(blocks.pop(name))
        print(f'FIT {entry["label"]} {dataset} {name}', flush=True)
        fit = rate_probe(values, rates, groups)
        np.testing.assert_array_equal(fit['folds'], prior_folds)
        if name == 'output':
            np.testing.assert_allclose(fit['predictions'], prior_predictions, rtol=1e-7, atol=1e-7)
        np.savez_compressed(destination / f'{name}_probe.npz', **fit)
        for column, target in enumerate(TARGETS):
            y, predicted = fit['targets'][:, column], fit['predictions'][:, column]
            key = dict(variant=variant, epoch=int(epoch), dataset=dataset, layer=name, layer_index=number,
                       target=target, dimensions=values.shape[1])
            record = dict(**key, neurons=len(rows), animals=len(set(groups)), zero_rate_neurons=int(sum(rates == 0)),
                          r2=float(r2_score(y, predicted)), mae=float(mean_absolute_error(y, predicted)))
            metrics.append(record)
            for fold in range(5):
                test = fit['folds'] == fold
                fold_metrics.append(dict(**key, fold=fold, neurons=int(sum(test)),
                    r2=float(r2_score(y[test], predicted[test])), mae=float(mean_absolute_error(y[test], predicted[test]))))
            print(json.dumps(record), flush=True)
    write_csv(destination / 'metrics.csv', metrics)
    write_csv(destination / 'fold_metrics.csv', fold_metrics)
    result = dict(label=entry['label'], dataset=dataset, metrics=metrics,
        cohort_identity=digest([dict(uid=str(uid), animal=str(group), rate=float(rate), fold=int(fold))
                               for uid, group, rate, fold in zip(uids, groups, rates, prior_folds)]))
    write_json(destination / 'index.json', result)
    return result


def plot(folder, metrics, target):
    import math
    import matplotlib.pyplot as plt
    names = ['Allen Visual Behavior', 'Allen Visual Coding', 'IBL']
    selected = [r for r in metrics if r['target'] == target]
    low = math.floor((min(r['r2'] for r in selected) - .003) * 100) / 100
    high = min(1.002, math.ceil((max(r['r2'] for r in selected) + .002) * 100) / 100)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), layout='constrained')
    for col, (dataset, name) in enumerate(zip(DATASETS, names)):
        for row in range(2):
            ax = axes[row, col]
            for variant, color, marker in [('NuCLR', '#2769b3', 'o'), ('NuCLR-RD', '#d45a38', 's')]:
                points = sorted([r for r in selected if r['dataset'] == dataset and r['variant'] == variant],
                                key=lambda r: r['layer_index'])
                ax.plot([r['layer_index'] for r in points], [r['r2'] for r in points],
                        color=color, marker=marker, linewidth=2, markersize=4,
                        label=f"{variant} · E{points[0]['epoch']}")
            ax.set(xticks=range(len(LAYERS)), xticklabels=TICKS, xlim=(-.3, len(LAYERS)-.7),
                   ylim=(min(-.02, low), 1.02) if row == 0 else (low, high))
            ax.tick_params(axis='x', labelrotation=55)
            ax.ticklabel_format(axis='y', style='plain', useOffset=False)
            ax.axvline(2, color='#777777', linestyle=':', linewidth=1, zorder=0)
            ax.grid(axis='y', alpha=.2)
            ax.spines[['top', 'right']].set_visible(False)
            if col == 0:
                ax.set_ylabel('Held-out firing-rate R²' + (' (zoomed)' if row else ''))
            if row == 0:
                ax.set_title(f"{name}\n{points[0]['neurons']:,} neurons · {points[0]['animals']} animals")
            else:
                ax.set_xlabel('Encoder stage')
    axes[0, 0].legend(loc='lower left', frameon=False, fontsize=11)
    target_label = 'Firing rate in Hz' if target == 'raw_hz' else 'ln(1 + firing rate / Hz)'
    fig.suptitle(f'Linearly recoverable rate across encoder layers\n{target_label} · five animal folds · same neurons and windows', fontsize=15)
    fig.supxlabel('S = spatial stage; T = temporal stage. Dotted line: RD rate-head branch. RD output uses content only.\n'
                  'Each representation is averaged across temporal latents and all windows per neuron. Bottom row enlarges the same curves.', fontsize=10)
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(folder / f'layerwise_rate_{target}.{extension}', dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--extraction', type=Path, required=True)
    parser.add_argument('--source', required=True)
    parser.add_argument('--store', type=Path, default=Path('artifacts'))
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Use an existing allocation')
    if not 1 <= args.workers <= int(os.environ['SLURM_CPUS_PER_TASK']):
        raise ValueError('Invalid worker count')
    import matplotlib
    matplotlib.use('Agg')
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    store = ArtifactStore(args.store)
    source = store.read('analyses', args.source)
    if source['recipe']['operation'] != 'per_dataset_rate_encoding_trajectories_v1':
        raise ValueError('Expected original rate probe analysis')
    entries = json.loads((args.extraction / 'completed.json').read_text())['collections']
    plan = json.loads((args.extraction / 'plan.json').read_text())['collections']
    if entries != [dict(label=e['label'], collection_id=e['collection_id']) for e in plan]:
        raise ValueError('Incomplete layer extraction')
    for entry in plan:
        manifest = store.read('collections', entry['collection_id'], verify=False)
        if manifest['recipe'] != entry['recipe']:
            raise ValueError('Changed layer recipe')
    recipe = dict(operation='layerwise_final_rate_probes_v1', source_analysis=args.source,
        collections=entries, layers=LAYERS, targets=list(TARGETS), script_sha256=file_digest(__file__),
        probe_script_sha256=file_digest(Path(__file__).with_name('plot_rate_encoding_epochs.py')),
        implementation=implementation_stamp(),
        probe='OLS_intercept_five_GroupKFold_animal_folds; pooled_OOF_R2_and_MAE_equal_neuron_weight',
        pooling='mean_time_latents_then_mean_all_reference_windows_per_neuron',
        verification='layer_payload_checksums; original_units_rates_and_folds_exact; final_OOF_predictions_match',
        RD='256_hidden_dimensions; 255_content_output; dedicated_rate_coordinate_excluded',
        caveat='Linear recoverability of average rate, not mutual information or window-level rate invariance. '
               'Animals held out from probes were included in encoder pretraining. Final epochs differ (30 versus 29).')
    with store.build('analyses', recipe, 'Layerwise firing-rate decoding at final checkpoints',
                     [dict(kind='analyses', id=args.source)] + [dict(kind='collections', id=e['collection_id']) for e in entries]) as (stage, aid):
        if stage is not None:
            tasks = [(str(store.root), args.source, entry, dataset, str(stage / f'{entry["label"]}_{dataset}'))
                     for entry in entries for dataset in DATASETS]
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
                results = list(pool.map(evaluate, tasks))
            for dataset in DATASETS:
                if len({r['cohort_identity'] for r in results if r['dataset'] == dataset}) != 1:
                    raise ValueError('Variant cohort mismatch')
            metrics = [row for result in results for row in result['metrics']]
            write_csv(stage / 'metrics.csv', metrics)
            write_json(stage / 'results.json', results)
            for target in TARGETS:
                plot(stage, metrics, target)
            write_json(stage / 'index.json', dict(primary_plot='layerwise_rate_raw_hz.png',
                       secondary_plot='layerwise_rate_log1p_hz.png', caveat=recipe['caveat']))
    result = dict(analysis_id=aid, directory=str(store.path('analyses', aid)))
    write_json(args.extraction / 'rate_analysis.json', result)
    print('ANALYSIS_COMPLETE ' + json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
