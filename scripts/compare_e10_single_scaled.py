"""Compare single-dataset and scaled NuCLR/NuCLR-RD on the same six visual areas."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
from src.artifacts.lifecycle import resolve_path

from scripts.compare_e10_visual_regions import DATASETS, REGIONS, evaluate
from scripts.plot_visual_region_decoding_epochs import write_csv

MODELS = ('NuCLR single', 'NuCLR scaled', 'NuCLR-RD single', 'NuCLR-RD scaled')
PREVIOUS = '94b048306c2f971792969dcac2c7e932aff6312ab99b1e772865e29fbb46f882'
WORKS = {
    'allen_visual_behavior': ('nuclr-vb-only-e10-all-datasets', 'single-e10-vb-rd', 'VB'),
    'allen_visual_coding': ('single-e10-vc-both', 'single-e10-vc-both', 'VC'),
    'ibl_brain_wide_bench_2026': ('single-e10-ibl-both', 'single-e10-ibl-both', 'IBL'),
}


def dataset_recipe(recipe, dataset):
    """Compare the evaluated dataset, permitting other datasets in a collection."""
    scoped = {key: recipe[key] for key in (
        'window', 'population', 'representation', 'normalization', 'device', 'dtype',
        'batch_windows', 'max_batch_units', 'implementation')}
    scoped['selection'] = [s for s in recipe['selection'] if s['dataset_id'] == dataset]
    scoped['sources'] = [s for s in recipe['sources'] if s['dataset_id'] == dataset]
    if not scoped['selection'] or len(scoped['sources']) != 1:
        raise ValueError(f'Missing or ambiguous dataset: {dataset}')
    return scoped


def load_entry(root, work, label, model):
    directory = resolve_path(root / work)
    plan = json.loads((directory / 'plan.json').read_text())['collections']
    completed = json.loads((directory / 'completed.json').read_text())['collections']
    matches = [e for e in plan if e['label'] == label]
    if len(matches) != 1 or not any(e['collection_id'] == matches[0]['collection_id'] for e in completed):
        raise ValueError(f'Missing completed extraction: {label}')
    return dict(matches[0], model=model)


def build_entries(store, root):
    result = {}
    for dataset, (single, rd, short) in WORKS.items():
        entries = [
            load_entry(root, single, f'NuCLR-{short}-only-E10', MODELS[0]),
            load_entry(root, 'nuclr-and-rd-all-checkpoints', 'NuCLR-E10', MODELS[1]),
            load_entry(root, rd, f'NuCLR-RD-{short}-only-E10', MODELS[2]),
            load_entry(root, 'nuclr-and-rd-all-checkpoints', 'NuCLR-RD-E10', MODELS[3]),
        ]
        reference = dataset_recipe(entries[0]['recipe'], dataset)
        for entry in entries:
            checkpoint = store.read('checkpoints', entry['checkpoint_id'])['recipe']['training']
            if checkpoint['completed_epochs'] != 10:
                raise ValueError('All checkpoints must have completed exactly ten epochs')
            is_rd = entry['model'].startswith('NuCLR-RD')
            if (checkpoint['family'] == 'NuCLR-RD') != is_rd:
                raise ValueError('Wrong checkpoint family')
            if ('embedding_layout' in entry['recipe']) != is_rd:
                raise ValueError('Missing or unexpected rate/content layout')
            if dataset_recipe(entry['recipe'], dataset) != reference:
                raise ValueError(f'Incompatible evaluated data or inference settings: {dataset}, {entry["model"]}')
        result[dataset] = entries
    return result


def check_previous(store, results):
    """Ensure changing the single-dataset model has not changed the evaluation."""
    store.read('analyses', PREVIOUS)
    previous = json.loads((store.path('analyses', PREVIOUS) / 'results.json').read_text())
    for result in results:
        old = next(r for r in previous if r['dataset'] == result['dataset'])
        if any(result[k] != old[k] for k in ('cohort_identity', 'pooling_identity')):
            raise ValueError('Comparison cohort or window averaging changed')
        pairs = [(MODELS[1], 'NuCLR VB+VC+IBL'), (MODELS[3], 'NuCLR-RD VB+VC+IBL')]
        if result['dataset'] == DATASETS[0]:
            pairs.append((MODELS[0], 'NuCLR VB-only'))
        for current, prior in pairs:
            new_metric = next(r for r in result['metrics'] if r['model'] == current)
            old_metric = next(r for r in old['metrics'] if r['model'] == prior)
            for key in ('balanced_accuracy', 'macro_f1', 'bootstrap_low', 'bootstrap_high'):
                if abs(new_metric[key] - old_metric[key]) > 1e-12:
                    raise ValueError(f'Previous probe result changed: {result["dataset"]}, {current}, {key}')


def plot(folder, results):
    import matplotlib.pyplot as plt
    import numpy as np
    colors = ['#8fb9d5', '#24649a', '#efa78d', '#b84731']
    names = ['Allen Visual Behavior', 'Allen Visual Coding', 'IBL']
    ticks = ['NuCLR\nsingle', 'NuCLR\nscaled', 'NuCLR-RD\nsingle', 'NuCLR-RD\nscaled']
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6), sharey=True)
    fig.subplots_adjust(left=.055, right=.99, bottom=.25, top=.79, wspace=.12)
    for ax, dataset, title in zip(axes, DATASETS, names):
        rows = next(r['metrics'] for r in results if r['dataset'] == dataset)
        rows = [next(r for r in rows if r['model'] == model) for model in MODELS]
        scores = np.array([r['balanced_accuracy'] for r in rows])*100
        ax.bar(range(4), scores, color=colors, width=.7)
        for i, row in enumerate(rows):
            low, high = 100*row['bootstrap_low'], 100*row['bootstrap_high']
            ax.vlines(i, low, high, color='#333333', linewidth=1.3)
            ax.hlines([low, high], i-.07, i+.07, color='#333333', linewidth=1.3)
            ax.text(i, max(high, scores[i])+1.7, f'{scores[i]:.1f}%', ha='center', fontsize=10)
        ax.axhline(100/6, color='#777777', linestyle='--', linewidth=1)
        ax.set(title=f"{title}\n{rows[0]['neurons']:,} neurons · {rows[0]['animals']} animals",
               xticks=range(4), xticklabels=ticks, ylim=(0, 104))
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Animal-held-out balanced accuracy (%)')
    fig.suptitle('E10 visual-region decoding: single-dataset versus scaled pretraining\n'
                 'NuCLR and NuCLR-RD · identical neurons and five animal folds within each dataset', fontsize=14)
    fig.text(.5, .045, 'Single: trained on the evaluated dataset only. Scaled: trained on VB + VC + IBL. RD: content coordinates only.\n'
             'VISal · VISam · VISl · VISp · VISpm · VISrl | Dashed line: 16.7% chance | Whiskers: 95% animal-bootstrap intervals\n'
             'E10 does not match training updates or learning-rate schedules. IBL VISal has only 86 neurons from 3 animals.',
             ha='center', fontsize=9)
    for suffix in ('png', 'pdf', 'svg'):
        fig.savefig(folder / f'e10_single_scaled_comparison.{suffix}', dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), layout='constrained')
    for ax, dataset, title in zip(axes, DATASETS, names):
        rows = next(r['recalls'] for r in results if r['dataset'] == dataset)
        matrix = np.array([[next(r['recall'] for r in rows if r['model'] == model and r['region'] == region)
                            for region in REGIONS] for model in MODELS])*100
        im = ax.imshow(matrix, vmin=0, vmax=100, cmap='Blues', aspect='auto')
        ax.set(title=title, xticks=range(6), xticklabels=REGIONS, yticks=range(4), yticklabels=ticks)
        for i in range(4):
            for j in range(6):
                ax.text(j, i, f'{matrix[i,j]:.0f}', ha='center', va='center',
                        color='white' if matrix[i,j] > 55 else 'black', fontsize=10)
    fig.colorbar(im, ax=axes, label='Held-out recall (%)', shrink=.8)
    fig.suptitle('E10 decoding by visual area · single-dataset and scaled models · RD content only')
    for suffix in ('png', 'pdf', 'svg'):
        fig.savefig(folder / f'e10_single_scaled_region_recall.{suffix}', dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--extractions', type=Path, default=Path('artifacts/.working/extraction'))
    parser.add_argument('--work', type=Path, default=Path('artifacts/.working/analysis/e10-single-scaled-four-models'))
    parser.add_argument('--atlas', type=Path, default=Path('artifacts/.working/cache/ibl_atlas_regions'))
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Use an existing compute allocation')
    if not 1 <= args.workers <= int(os.environ['SLURM_CPUS_PER_TASK']):
        raise ValueError('Invalid worker count')
    import matplotlib
    matplotlib.use('Agg')
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    store = ArtifactStore('artifacts')
    entries = build_entries(store, args.extractions)
    args.work.mkdir(parents=True, exist_ok=True)
    recipe = dict(operation='single_vs_scaled_four_models_six_visual_regions_e10_v1',
        models={dataset: [dict(model=e['model'], collection_id=e['collection_id'], checkpoint_id=e['checkpoint_id'])
                          for e in models] for dataset, models in entries.items()},
        regions=list(REGIONS), selection='identical_positive_rate_neurons_and_all_reference_windows_per_dataset',
        probe='LDA_lsqr_auto_shrinkage_equal_priors_no_tuning',
        validation='five_StratifiedGroupKFold_animal_folds_seed42; identical_across_models_within_dataset',
        uncertainty='2000_paired_animal_bootstrap_draws_fixed_OOF_predictions; present_classes_per_draw',
        RD='content_coordinates_only_for_both_single_and_scaled', previous_evaluation=PREVIOUS,
        scripts={name: file_digest(Path('scripts') / name) for name in (
            'compare_e10_single_scaled.py', 'compare_e10_visual_regions.py', 'plot_visual_region_decoding_epochs.py')},
        implementation=implementation_stamp(),
        atlas_files={name: file_digest(args.atlas / name) for name in ('allen_structure_tree.csv', 'beryl.npy')},
        caveat='Epochs match, not updates/data exposure or LR schedules (single: ten epochs; scaled: thirty). '
               'Animal holdout applies to probe fitting, not encoder pretraining. '
               'IBL VISal has three animals; all training folds contain all six classes, some test folds do not. '
               'Bootstrap excludes encoder seed and probe refit uncertainty.')
    parents = [dict(kind='collections', id=cid) for cid in sorted({e['collection_id'] for es in entries.values() for e in es})]
    parents.append(dict(kind='analyses', id=PREVIOUS))
    with store.build('analyses', recipe, 'E10 single-dataset versus scaled NuCLR and NuCLR-RD', parents) as (stage, aid):
        if stage is not None:
            tasks = [(str(store.root), entries[d], d, str(args.atlas.resolve()), str(stage / d)) for d in DATASETS]
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
                results = list(pool.map(evaluate, tasks))
            check_previous(store, results)
            for name in ('metrics', 'recalls', 'differences'):
                write_csv(stage / f'{name}.csv', [row for result in results for row in result[name]])
            write_json(stage / 'results.json', results)
            plot(stage, results)
            write_json(stage / 'index.json', dict(primary_plot='e10_single_scaled_comparison.png',
                region_plot='e10_single_scaled_region_recall.png', previous_results_reproduced=True, caveat=recipe['caveat']))
    result = dict(analysis_id=aid, directory=str(store.path('analyses', aid)))
    write_json(args.work / 'completed.json', result)
    print('COMPARISON_COMPLETE ' + json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
