"""Rate trajectories and final-checkpoint variance after sequential rate removal."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path

from scripts.plot_rate_encoding_epochs import DATASETS
from scripts.plot_visual_region_decoding_epochs import write_csv


def sequential_removal(x, rates, threshold=.01):
    """Fit orthogonal OLS directions on training animals; stop on training R² only."""
    import numpy as np
    from scipy.linalg import null_space
    x, rates = np.asarray(x, dtype=np.float64), np.asarray(rates, dtype=np.float64)
    if not 0 <= threshold < 1 or not np.isfinite(x).all() or not np.isfinite(rates).all():
        raise ValueError('Invalid threshold or data')
    mean, rate_mean = x.mean(axis=0), rates.mean()
    centered = x - mean
    left, singular, right = np.linalg.svd(centered, full_matrices=False)
    design, target = singular[:, None] * right, left.T @ (rates - rate_mean)
    total = np.sum((rates - rate_mean)**2)
    if total <= 0:
        raise ValueError('Constant rate target')
    del centered, left
    basis = np.eye(x.shape[1])
    directions, coefficients, scores = [], [], []
    for step in range(x.shape[1] + 1):
        reduced = design @ basis
        coefficient = np.linalg.lstsq(reduced, target, rcond=np.finfo(float).eps * max(x.shape))[0]
        score = float(np.sum((reduced @ coefficient)**2) / total)
        coefficients.append(basis @ coefficient)
        scores.append(score)
        if score <= threshold:
            break
        norm = np.linalg.norm(coefficient)
        if norm == 0:
            raise ValueError('Undefined direction before stopping threshold')
        direction = coefficient / norm
        directions.append(basis @ direction)
        basis = basis @ null_space(direction[None, :])
    directions = np.asarray(directions).reshape(-1, x.shape[1])
    np.testing.assert_allclose(directions @ directions.T, np.eye(len(directions)), atol=1e-10)
    np.testing.assert_allclose(directions @ basis, 0, atol=1e-10)
    return dict(mean=mean, rate_mean=np.array(rate_mean), directions=directions,
                coefficients=np.stack(coefficients), training_r2=np.array(scores), remaining_basis=basis)


def evaluate(task):
    import h5py
    import numpy as np
    from sklearn.metrics import r2_score
    from src.artifacts.store import ArtifactStore, digest, file_digest, write_json
    store_root, source_id, entry, dataset, output, threshold = task
    store, output = ArtifactStore(store_root), Path(output)
    output.mkdir()
    reference = store.path('analyses', source_id) / entry['label']
    collection = store.path('collections', entry['collection_id'])
    payloads = {p['shard']: p for p in json.loads((reference / 'consumed_payloads.json').read_text())}
    variant, epoch = entry['label'].rsplit('-E', 1)
    space = 'content_only' if variant == 'NuCLR-RD' else 'full'
    with np.load(reference / f'{dataset}_probes.npz') as saved:
        uids, groups, rates = saved['unit_uid'], saved['animal'], saved['rates']
        folds = saved[f'{space}_folds']
        prior_predictions = saved[f'{space}_predictions'][:, 0]
    rows, blocks = [], []
    for number, selection in enumerate(entry['recipe']['selection']):
        if selection['dataset_id'] != dataset:
            continue
        shard = f'session-{number:05d}'
        expected = payloads[shard]
        if file_digest(collection / shard / 'units.json') != expected['metadata_sha256']['units.json']:
            raise ValueError('Changed unit metadata')
        rows.extend(json.loads((collection / shard / 'units.json').read_text()))
        with h5py.File(collection / shard / 'embeddings.h5', 'r') as handle:
            values = handle['unit_mean'][:]
        if hashlib.sha256(values.tobytes()).hexdigest() != expected['unit_mean_sha256']:
            raise ValueError('Changed embeddings')
        blocks.append(values[:, 1:] if space == 'content_only' else values)
    np.testing.assert_array_equal(uids, [r['unit_uid'] for r in rows])
    np.testing.assert_array_equal(groups, [r['subject_uid'] for r in rows])
    np.testing.assert_array_equal(rates, [r['firing_rate_hz'] for r in rows])
    x = np.concatenate(blocks).astype(np.float64)
    del blocks
    final_predictions = np.empty_like(rates)
    models, fold_metrics, traces, final_variance, total_variance, removed_counts = {}, [], [], [], [], []
    for fold in range(5):
        train, test = folds != fold, folds == fold
        if set(groups[train]) & set(groups[test]) or not np.any(test):
            raise ValueError('Invalid animal folds')
        print(f'FIT {entry["label"]} {dataset} fold {fold + 1}/5', flush=True)
        model = sequential_removal(x[train], rates[train], threshold)
        count = len(model['directions'])
        predicted = (x[test] - model['mean']) @ model['coefficients'].T + model['rate_mean']
        np.testing.assert_allclose(predicted[:, 0], prior_predictions[test], atol=1e-7, rtol=1e-7)
        final_predictions[test] = predicted[:, -1]
        centered = x[test] - x[test].mean(axis=0)
        total = float(np.sum(centered**2))
        energy = np.sum((centered @ model['directions'].T)**2, axis=0)
        retained = np.r_[total, total - np.cumsum(energy)]
        if retained.min() < -1e-9 * total:
            raise ValueError('Invalid variance accounting')
        retained = np.maximum(retained, 0)
        squared_errors = np.sum((predicted - rates[test, None])**2, axis=0)
        traces.append(dict(sse=squared_errors, retained=retained))
        total_variance.append(total)
        final_variance.append(float(retained[-1]))
        removed_counts.append(count)
        record = dict(fold=fold, directions_removed=count, remaining_dimensions=x.shape[1] - count,
            stopping_training_r2=float(model['training_r2'][-1]), held_out_r2=float(r2_score(rates[test], predicted[:, -1])),
            retained_variance_fraction=float(retained[-1] / total), original_variance_sum=total,
            remaining_variance_sum=float(retained[-1]))
        fold_metrics.append(record)
        models.update({f'fold_{fold}_{key}': value for key, value in model.items()})
        print(json.dumps(dict(variant=variant, dataset=dataset, **record)), flush=True)
    total_rate_variance = float(np.sum((rates - rates.mean())**2))
    curves = []
    for step in range(max(removed_counts) + 1):
        # Each fold stops independently using training data; stopped folds remain unchanged.
        sse = sum(t['sse'][min(step, len(t['sse']) - 1)] for t in traces)
        retained = sum(t['retained'][min(step, len(t['retained']) - 1)] for t in traces)
        curves.append(dict(direction_budget=step,
                           directions_removed=float(np.mean([min(step, count) for count in removed_counts])),
                           held_out_r2=float(1 - sse / total_rate_variance),
                           retained_variance_fraction=float(retained / sum(total_variance))))
    record = dict(variant=variant, epoch=int(epoch), dataset=dataset, representation=space,
        neurons=len(rates), animals=len(set(groups)), original_dimensions=x.shape[1],
        directions_removed_min=min(removed_counts), directions_removed_max=max(removed_counts),
        directions_removed_mean=float(np.mean(removed_counts)),
        retained_variance_fraction=float(sum(final_variance) / sum(total_variance)),
        original_rate_r2=float(r2_score(rates, prior_predictions)), residual_rate_r2=float(r2_score(rates, final_predictions)),
        stopping_training_r2_max=max(r['stopping_training_r2'] for r in fold_metrics))
    np.savez_compressed(output / 'removal_models.npz', **models)
    np.savez_compressed(output / 'predictions.npz', unit_uid=uids, animal=groups, folds=folds,
                        rates=rates, original=prior_predictions, after_removal=final_predictions)
    write_csv(output / 'fold_metrics.csv', fold_metrics)
    write_csv(output / 'removal_curve.csv', curves)
    write_json(output / 'index.json', record)
    identity = digest([dict(uid=str(uid), animal=str(group), rate=float(rate), fold=int(fold))
                       for uid, group, rate, fold in zip(uids, groups, rates, folds)])
    return dict(record=record, curves=curves, cohort_identity=identity)


def plot_summary(folder, metrics, results, target):
    import math
    import matplotlib.pyplot as plt
    names = ['Allen Visual Behavior', 'Allen Visual Coding', 'IBL']
    styles = [('NuCLR', 'full', '#2769b3', 'o'), ('NuCLR-RD', 'content_only', '#d45a38', 's')]
    selected_scores = [r['r2'] for r in metrics if r['target'] == target and
                       (r['variant'], r['representation']) in [(v, s) for v, s, _, _ in styles]]
    bottom = math.floor((min(selected_scores) - .003) * 100) / 100
    top = min(1.002, math.ceil((max(selected_scores) + .002) * 100) / 100)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), layout='constrained')
    for col, (dataset, name) in enumerate(zip(DATASETS, names)):
        ax = axes[0, col]
        for variant, space, color, marker in styles:
            selected = sorted([r for r in metrics if r['dataset'] == dataset and r['variant'] == variant
                               and r['representation'] == space and r['target'] == target], key=lambda r: r['epoch'])
            ax.plot([r['epoch'] for r in selected], [r['r2'] for r in selected], color=color, marker=marker,
                    label=variant, linewidth=2)
        ax.set(title=name, xlabel='Epoch', ylim=(bottom, top), xticks=[5, 10, 15, 20, 25, 30], xlim=(4, 31))
        ax.ticklabel_format(axis='y', style='plain', useOffset=False)
        if col == 0:
            ax.set_ylabel('Firing-rate R² (zoomed axis)')
        ax.legend(frameon=False, loc='best')
        ax = axes[1, col]
        for variant, _, color, marker in styles:
            result = next(r for r in results if r['record']['dataset'] == dataset
                          and r['record']['variant'] == variant)
            record, curve = result['record'], result['curves']
            removed = [r['directions_removed'] for r in curve]
            retained = [100*r['retained_variance_fraction'] for r in curve]
            ax.plot(removed, retained, color=color, linewidth=2.2,
                    label=f"{variant} · E{record['epoch']}")
            ax.plot(removed[-1], retained[-1], color=color, marker=marker, markersize=6)
            ax.annotate(f'{retained[-1]:.1f}%', (removed[-1], retained[-1]),
                        xytext=(0, 10), textcoords='offset points', ha='center', color=color, fontsize=10)
        limit = math.ceil(max(r['record']['directions_removed_max'] for r in results) / 20) * 20
        ax.set(ylim=(0, 105), yticks=[0, 25, 50, 75, 100], xlim=(0, limit),
               xlabel='Directions removed', title='Last checkpoint · sequential rate removal')
        if col == 0:
            ax.set_ylabel('Original latent variance retained (%)')
        ax.legend(frameon=False, loc='lower left')
        for ax in axes[:, col]:
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='y', alpha=.2)
            ax.set_axisbelow(True)
    scale = 'raw firing rate' if target == 'raw_hz' else 'ln(1 + firing rate / Hz)'
    fig.suptitle(f'Rate encoding across epochs and latent variance preserved\nTop: {scale} decoding · Bottom: remove raw-Hz directions until training R² ≤ 0.01', fontsize=14)
    fig.supxlabel('NuCLR-RD excludes its dedicated rate coordinate. Removal counts are fold averages; each curve ends at its stopping threshold.', fontsize=10)
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(folder / f'rate_encoding_and_removal_{target}.{extension}', dpi=200, facecolor='white', bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--extraction', type=Path, required=True)
    parser.add_argument('--store', type=Path, default=Path('artifacts'))
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Use an existing CPU allocation')
    if not 1 <= args.workers <= int(os.environ['SLURM_CPUS_PER_TASK']):
        raise ValueError('Invalid worker count')
    import matplotlib
    matplotlib.use('Agg')
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    store = ArtifactStore(args.store)
    source = store.read('analyses', args.source)
    if source['recipe']['operation'] != 'per_dataset_rate_encoding_trajectories_v1':
        raise ValueError('Expected saved firing-rate trajectories')
    if file_digest(args.extraction / 'plan.json') != source['recipe']['plan_sha256']:
        raise ValueError('Extraction plan changed')
    entries = json.loads((args.extraction / 'plan.json').read_text())['collections']
    final = [next(e for e in entries if e['label'] == label) for label in ('NuCLR-E30', 'NuCLR-RD-E29')]
    with (store.path('analyses', args.source) / 'metrics.csv').open() as stream:
        metrics = list(csv.DictReader(stream))
    for row in metrics:
        row['epoch'], row['r2'] = int(row['epoch']), float(row['r2'])
    recipe = dict(operation='rate_encoding_and_final_sequential_removal_v1', source_analysis=args.source,
        script_sha256=file_digest(__file__), implementation=implementation_stamp(),
        spaces='NuCLR_full_256; NuCLR_RD_content_255_only', checkpoints=[e['label'] for e in final],
        target='raw_hz', removal='sequential_orthogonal_OLS_decoder_directions_fit_on_training_animals_only',
        stopping='first_training_R2_at_most_0.01; independent_per_fold; no_heldout_tuning',
        variance='sum_of_within_test_fold_centered_squared_norms_retained_divided_by_original_sum',
        validation='same_five_animal_folds_as_source; verify_original_OOF_predictions',
        caveat='Variance retention is geometric, not task performance; residual nonlinear rate information may remain. '
               'Animals were held out from probes only, not pretraining.')
    with store.build('analyses', recipe, 'Rate encoding and variance after sequential rate removal',
                     [dict(kind='analyses', id=args.source)]) as (stage, aid):
        if stage is not None:
            tasks = [(str(store.root), args.source, entry, dataset, str(stage / f'{entry["label"]}_{dataset}'), .01)
                     for entry in final for dataset in DATASETS]
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
                results = list(pool.map(evaluate, tasks))
            for dataset in DATASETS:
                if len({r['cohort_identity'] for r in results if r['record']['dataset'] == dataset}) != 1:
                    raise ValueError('Variants use different neurons, rates or folds')
            write_csv(stage / 'removal_metrics.csv', [r['record'] for r in results])
            write_json(stage / 'results.json', results)
            for target in ('raw_hz', 'log1p_hz'):
                plot_summary(stage, metrics, results, target)
            write_json(stage / 'index.json', dict(primary_plot='rate_encoding_and_removal_raw_hz.png',
                secondary_plot='rate_encoding_and_removal_log1p_hz.png', metrics='removal_metrics.csv', caveat=recipe['caveat']))
    result = dict(analysis_id=aid, directory=str(store.path('analyses', aid)))
    write_json(args.extraction / 'rate_removal_summary.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
