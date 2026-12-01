"""Compare single-dataset 10M, scaled 10M, and scaled 42M NuCLR at E10."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

from scripts.compare_e10_single_scaled import WORKS, dataset_recipe, load_entry
from scripts.compare_e10_visual_regions import DATASETS, REGIONS, evaluate
from scripts.plot_visual_region_decoding_epochs import write_csv

MODELS = ('NuCLR 10M single', 'NuCLR 10M scaled', 'NuCLR 42M scaled')
PREVIOUS = 'a440698cef8edb06f0bf7c25cef4be339f228c295a96176fc24e9ae16ac0d536'


def comparable_recipe(recipe, dataset):
    """Match data/inference settings while retaining separate source provenance.

    Source-tree hashes include unrelated analysis and training modules. They are
    recorded for every collection, not treated as an inference-setting equality.
    Numerical package versions must still match. evaluate() separately checks
    exact neuron metadata, window metadata, averaging counts and payload shapes.
    """
    scoped = dataset_recipe(recipe, dataset)
    implementation = scoped.pop('implementation')
    scoped['packages'] = implementation['packages']
    return scoped


def build_entries(store, root):
    result = {}
    for dataset, (single, _, short) in WORKS.items():
        entries = [
            load_entry(root, single, f'NuCLR-{short}-only-E10', MODELS[0]),
            load_entry(root, 'nuclr-and-rd-all-checkpoints', 'NuCLR-E10', MODELS[1]),
            load_entry(root, 'nuclr-42m-e10-all-datasets', 'NuCLR-42M-E10', MODELS[2]),
        ]
        reference = comparable_recipe(entries[0]['recipe'], dataset)
        for entry in entries:
            training = store.read('checkpoints', entry['checkpoint_id'])['recipe']['training']
            if training['completed_epochs'] != 10 or training['family'] != 'NuCLR':
                raise ValueError('All checkpoints must be non-RD NuCLR at exactly E10')
            if 'embedding_layout' in entry['recipe']:
                raise ValueError('Unexpected RD embedding layout')
            if comparable_recipe(entry['recipe'], dataset) != reference:
                raise ValueError(f'Incompatible data or inference settings: {dataset}, {entry["model"]}')
        result[dataset] = entries
    return result


def check_previous(store, results, stage):
    """Require identical cohorts, predictions and metrics for both 10M controls."""
    import numpy as np
    store.read('analyses', PREVIOUS)
    folder = store.path('analyses', PREVIOUS)
    previous = json.loads((folder / 'results.json').read_text())
    for result in results:
        old = next(r for r in previous if r['dataset'] == result['dataset'])
        if any(result[k] != old[k] for k in ('cohort_identity', 'pooling_identity')):
            raise ValueError('Comparison cohort or window averaging changed')
        for metric, dimension in zip(result['metrics'], (256, 256, 512)):
            if metric['dimensions'] != dimension:
                raise ValueError('Unexpected embedding dimension')
        with np.load(folder / result['dataset'] / 'predictions.npz', allow_pickle=False) as prior, \
                np.load(stage / result['dataset'] / 'predictions.npz', allow_pickle=False) as current:
            for key in ('unit_uid', 'labels', 'animal', 'folds', 'regions',
                        'model_0_predictions', 'model_1_predictions'):
                np.testing.assert_array_equal(current[key], prior[key])
        for current, prior in zip(MODELS[:2], ('NuCLR single', 'NuCLR scaled')):
            new_metric = next(r for r in result['metrics'] if r['model'] == current)
            old_metric = next(r for r in old['metrics'] if r['model'] == prior)
            for key in ('balanced_accuracy', 'macro_f1', 'bootstrap_low', 'bootstrap_high'):
                if abs(new_metric[key] - old_metric[key]) > 1e-12:
                    raise ValueError(f'Previous probe result changed: {result["dataset"]}, {current}, {key}')


def plot(folder, results):
    import matplotlib.pyplot as plt
    import numpy as np
    colors = ['#a3b3c4', '#3476b5', '#d07830']
    names = ['Allen Visual Behavior', 'Allen Visual Coding', 'IBL']
    ticks = ['10M\nsingle dataset', '10M\nVB + VC + IBL', '42M\nVB + VC + IBL']
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.4), sharey=True)
    fig.subplots_adjust(left=.06, right=.99, bottom=.26, top=.77, wspace=.12)
    for ax, dataset, title in zip(axes, DATASETS, names):
        rows = next(r['metrics'] for r in results if r['dataset'] == dataset)
        rows = [next(r for r in rows if r['model'] == model) for model in MODELS]
        scores = np.array([r['balanced_accuracy'] for r in rows]) * 100
        ax.bar(range(3), scores, color=colors, width=.65)
        for i, row in enumerate(rows):
            low, high = 100 * row['bootstrap_low'], 100 * row['bootstrap_high']
            ax.vlines(i, low, high, color='#333333', linewidth=1.3)
            ax.hlines([low, high], i-.07, i+.07, color='#333333', linewidth=1.3)
            ax.text(i, max(high, scores[i])+1.7, f'{scores[i]:.1f}%', ha='center', fontsize=11)
        ax.axhline(100/6, color='#777777', linestyle='--', linewidth=1)
        ax.set(title=f"{title}\n{rows[0]['neurons']:,} neurons · {rows[0]['animals']} animals",
               xticks=range(3), xticklabels=ticks, ylim=(0, 103))
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Animal-held-out balanced accuracy (%)')
    fig.suptitle('NuCLR at epoch 10: visual-region decoding\n'
                 'Single-dataset 10M vs. scaled 10M vs. scaled 42M', fontsize=17, y=.97)
    fig.text(.5, .065,
             'Single dataset: trained on the evaluated dataset only. All probes use the same neurons and five animal folds.\n'
             'VISal · VISam · VISl · VISp · VISpm · VISrl | Dashed line: 16.7% chance | Whiskers: 95% animal-bootstrap intervals\n'
             'Full embeddings: 256 dimensions for 10M, 512 for 42M. E10 does not equate single/scaled training updates or LR schedules.\n'
             'Animal holdout applies to the probe, not encoder pretraining. IBL VISal: only 86 neurons from 3 animals.',
             ha='center', fontsize=9, linespacing=1.5)
    for suffix in ('png', 'pdf', 'svg'):
        fig.savefig(folder / f'e10_model_size_comparison.{suffix}', dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.7), layout='constrained')
    for ax, dataset, title in zip(axes, DATASETS, names):
        rows = next(r['recalls'] for r in results if r['dataset'] == dataset)
        matrix = np.array([[next(r['recall'] for r in rows if r['model'] == model and r['region'] == region)
                            for region in REGIONS] for model in MODELS]) * 100
        im = ax.imshow(matrix, vmin=0, vmax=100, cmap='Blues', aspect='auto')
        ax.set(title=title, xticks=range(6), xticklabels=REGIONS,
               yticks=range(3), yticklabels=['10M single', '10M scaled', '42M scaled'])
        for i in range(3):
            for j in range(6):
                ax.text(j, i, f'{matrix[i,j]:.0f}', ha='center', va='center',
                        color='white' if matrix[i,j] > 55 else 'black', fontsize=10)
    fig.colorbar(im, ax=axes, label='Held-out recall (%)', shrink=.8)
    fig.suptitle('NuCLR E10 decoding by visual area · identical neurons and animal folds')
    for suffix in ('png', 'pdf', 'svg'):
        fig.savefig(folder / f'e10_model_size_region_recall.{suffix}', dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--extractions', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--atlas', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Use an existing allocation, never the login node')
    if not 1 <= args.workers <= int(os.environ['SLURM_CPUS_PER_TASK']):
        raise ValueError('Invalid worker count')
    import matplotlib
    matplotlib.use('Agg')
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    start = time.monotonic()
    store = ArtifactStore(args.store)
    entries = build_entries(store, args.extractions)
    args.work.mkdir(parents=True, exist_ok=True)
    recipe = dict(operation='single_10m_scaled_10m_scaled_42m_six_visual_regions_e10_v1',
        models={dataset: [dict(model=e['model'], collection_id=e['collection_id'],
                              checkpoint_id=e['checkpoint_id'], extraction_implementation=e['recipe']['implementation'])
                          for e in models] for dataset, models in entries.items()},
        regions=list(REGIONS), selection='identical_positive_rate_neurons_and_all_reference_windows_per_dataset',
        probe='LDA_lsqr_auto_shrinkage_equal_priors_full_native_embeddings_no_tuning',
        dimensions=dict(zip(MODELS, [256, 256, 512])),
        validation='five_StratifiedGroupKFold_animal_folds_seed42; identical_across_models_within_dataset',
        uncertainty='2000_paired_animal_bootstrap_draws_fixed_OOF_predictions; present_classes_per_draw',
        previous_evaluation=PREVIOUS,
        scripts={name: file_digest(Path('scripts') / name) for name in (
            'compare_e10_model_sizes.py', 'compare_e10_single_scaled.py', 'compare_e10_visual_regions.py',
            'plot_visual_region_decoding_epochs.py')},
        implementation=implementation_stamp(),
        atlas_files={name: file_digest(args.atlas / name) for name in ('allen_structure_tree.csv', 'beryl.npy')},
        caveat='Full native embeddings differ in dimension (256 vs 512); encoder size is not isolated from probe capacity. '
               'Epochs match, not single/scaled training updates or LR schedules (single: ten epochs; scaled: thirty). '
               'Animal holdout applies to probe fitting, not encoder pretraining. '
               'IBL VISal has three animals; all training folds contain all six classes, some test folds do not. '
               'Bootstrap excludes encoder seed and probe refit uncertainty. '
               'Extraction source-tree hashes differ and are retained; data, inference settings and numeric packages match.')
    parents = [dict(kind='collections', id=cid) for cid in sorted({e['collection_id'] for es in entries.values() for e in es})]
    parents.append(dict(kind='analyses', id=PREVIOUS))
    with store.build('analyses', recipe, 'E10 NuCLR: single 10M, scaled 10M and scaled 42M', parents) as (stage, aid):
        if stage is not None:
            tasks = [(str(store.root), entries[d], d, str(args.atlas.resolve()), str(stage / d)) for d in DATASETS]
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
                results = list(pool.map(evaluate, tasks))
            check_previous(store, results, stage)
            for name in ('metrics', 'recalls', 'differences'):
                write_csv(stage / f'{name}.csv', [row for result in results for row in result[name]])
            write_json(stage / 'results.json', results)
            plot(stage, results)
            write_json(stage / 'index.json', dict(primary_plot='e10_model_size_comparison.png',
                region_plot='e10_model_size_region_recall.png', previous_predictions_and_metrics_reproduced=True,
                caveat=recipe['caveat']))
    result = dict(analysis_id=aid, directory=str(store.path('analyses', aid)), elapsed_seconds=time.monotonic()-start)
    write_json(args.work / 'completed.json', result)
    print('COMPARISON_COMPLETE ' + json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
