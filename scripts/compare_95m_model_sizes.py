"""Matched six-visual-area decoding for original and probe-balanced NuCLR sizes."""
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

from scripts.compare_e10_single_scaled import load_entry
from scripts.compare_e10_model_sizes import comparable_recipe
from scripts.compare_e10_visual_regions import DATASETS, REGIONS, evaluate
from scripts.plot_visual_region_decoding_epochs import write_csv

ORIGINAL = 'e5eb22fb785edd4459a22c30ff62081af4d3c5971286fa8c7b08c6cb1168f039'
BALANCED = '14a293154b3bd9efda9c5ba3313d2fff7df5722067a06bac252d03d2b19373f5'
VARIANTS = ('10M original', '42M original', '10M balanced', '95M balanced', '95M standard')
COLORS = ('#3476b5', '#d07830', '#249c83', '#8a43a6', '#c43c47')


def data_recipe(recipe, dataset):
    """Batch limits may differ; evaluated data, precision and packages must match.

    Numerical kernel policy is retained separately in provenance. The 95M
    collections use validated fused bf16 kernels; earlier collections use eager
    bf16. Neither kernel policy nor feature dimension is a matching criterion.
    """
    result = comparable_recipe(recipe, dataset)
    for key in ('batch_windows', 'max_batch_units'):
        result.pop(key)
    # Registries cache the same stimulus exclusions in different directories.
    # Keep source fingerprints and all other spec fields; evaluate() additionally
    # requires identical per-session window hashes and exact neuron metadata.
    result['sources'] = copy.deepcopy(result['sources'])
    for source in result['sources']:
        source.get('spec', {}).pop('stimulus_epochs_cache', None)
    return result


def build_entries(store, root, epochs, include_standard_95m=False):
    specs = (
        ('10M original', 256, 'NuCLR', lambda e: ('nuclr-and-rd-all-checkpoints', f'NuCLR-E{e}')),
        ('42M original', 512, 'NuCLR', lambda e: ('nuclr-42m-e10-all-datasets' if e == 10 else 'nuclr-42m-retained-epochs', f'NuCLR-42M-E{e}')),
        ('10M balanced', 256, 'NuCLR-probe-balanced', lambda e: ('nuclr-probe-balanced-e5-e10-e20-e30', f'NuCLR-probe-balanced-E{e}')),
        ('95M balanced', 768, 'NuCLR-95M-probe-balanced', lambda e: ('nuclr-95m-probe-balanced-e5-e10-e15-fused-means' if e <= 15 else 'nuclr-95m-probe-balanced-e20-e25-e30-fused-means', f'NuCLR-95M-probe-balanced-E{e}')),
    )
    if include_standard_95m:
        if not set(epochs) <= {5, 10, 20}:
            raise ValueError('95M standard comparison currently has epochs 5, 10 and 20')
        specs += (('95M standard', 768, 'NuCLR-95M-standard',
                   lambda e: ('nuclr-95m-standard-e5-e10-e20-fused-means', f'NuCLR-95M-standard-E{e}')),)
    entries = []
    for variant, dimension, family, locate in specs:
        for epoch in epochs:
            if variant == '10M balanced' and epoch not in (5, 10, 20, 30):
                continue
            work, label = locate(epoch)
            entry = dict(load_entry(root, work, label, f'{variant} E{epoch}'),
                         epoch=epoch, variant=variant, dimension=dimension)
            training = store.read('checkpoints', entry['checkpoint_id'])['recipe']['training']
            if training['completed_epochs'] != epoch or training['family'] != family:
                raise ValueError(f'Unexpected checkpoint identity: {label}, {training}')
            if 'embedding_layout' in entry['recipe']:
                raise ValueError('Expected ordinary NuCLR embeddings')
            index = json.loads((store.path('collections', entry['collection_id'])/'index.json').read_text())
            if index['dimension'] != dimension:
                raise ValueError('Unexpected embedding dimension')
            for dataset in DATASETS:
                if entries and data_recipe(entry['recipe'], dataset) != data_recipe(entries[0]['recipe'], dataset):
                    raise ValueError(f'Data, pooling or numerical packages differ: {label}, {dataset}')
            entries.append(entry)
    return entries


def check_previous(store, folder, entries, dataset):
    """Reproduce every existing control prediction on identical animal folds."""
    import numpy as np
    original = store.path('analyses', ORIGINAL)/f'region-{dataset}'/'predictions.npz'
    with np.load(folder/'predictions.npz', allow_pickle=False) as current, \
            np.load(original, allow_pickle=False) as prior:
        for key in ('unit_uid', 'labels', 'animal', 'folds', 'regions'):
            np.testing.assert_array_equal(current[key], prior[key])
        for i, entry in enumerate(entries):
            if entry['variant'] in VARIANTS[:2]:
                j = list(prior['model_names']).index(entry['label'])
                expected = prior[f'model_{j}_predictions']
                np.testing.assert_array_equal(current[f'model_{i}_predictions'], expected)
            elif entry['variant'] == '10M balanced':
                path = store.path('analyses', BALANCED)/dataset/f"epoch_{entry['epoch']}"/'predictions.npz'
                with np.load(path, allow_pickle=False) as balanced:
                    for key in ('unit_uid', 'labels', 'animal', 'folds', 'regions'):
                        np.testing.assert_array_equal(current[key], balanced[key])
                    np.testing.assert_array_equal(current[f'model_{i}_predictions'], balanced['embedding_predictions'])


def evaluate_one(task):
    from src.artifacts.store import ArtifactStore
    result = evaluate(task)
    check_previous(ArtifactStore(task[0]), Path(task[4]), task[1], task[2])
    return result


def render(folder, results, entries, epochs):
    import matplotlib.pyplot as plt
    import numpy as np
    names = ('Allen Visual Behavior', 'Allen Visual Coding', 'IBL')
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.6), sharey=True)
    fig.subplots_adjust(left=.065, right=.99, bottom=.28, top=.80, wspace=.12)
    lookup = {e['model']: e for e in entries}
    variants = [v for v in VARIANTS if any(e['variant'] == v for e in entries)]
    for ax, dataset, title in zip(axes, DATASETS, names):
        rows = next(r['metrics'] for r in results if r['dataset'] == dataset)
        for i, variant in enumerate(variants):
            color = COLORS[VARIANTS.index(variant)]
            values = sorted((r for r in rows if lookup[r['model']]['variant'] == variant), key=lambda r: r['epoch'])
            if not values:
                continue
            x = [i] if len(epochs) == 1 else [r['epoch'] for r in values]
            y = np.array([r['balanced_accuracy'] for r in values])*100
            if len(epochs) == 1:
                ax.bar(x, y, color=color, width=.65)
            else:
                ax.plot(x, y, 'o-', color=color, label=variant, linewidth=2)
            for position, score, row in zip(x, y, values):
                ax.vlines(position, row['bootstrap_low']*100, row['bootstrap_high']*100,
                          color='#333333' if len(epochs) == 1 else color, linewidth=1.2)
                if len(epochs) == 1:
                    ax.text(position, row['bootstrap_high']*100+1.8, f'{score:.1f}%', ha='center', fontsize=10)
        ax.axhline(100/6, color='#777777', linestyle='--', linewidth=1)
        ax.set(title=f"{title}\n{rows[0]['neurons']:,} neurons · {rows[0]['animals']} animals", ylim=(0, 103))
        if len(epochs) == 1:
            ax.set(xticks=range(len(variants)), xticklabels=[v.replace(' ', '\n', 1) for v in variants])
        else:
            ax.set(xticks=epochs, xlabel='Pretraining epoch')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.18)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('Held-out-animal balanced accuracy (%)')
    if len(epochs) > 1:
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .91), ncol=len(variants), frameon=False)
    title = f'NuCLR epoch {epochs[0]}' if len(epochs) == 1 else 'NuCLR across pretraining'
    fig.suptitle(title + ': six-region decoding by model size and sampling', fontsize=17, y=.98)
    sampling_note = ('95M standard shares original sampling with the 10M/42M originals; balanced variants are separate sampling references.'
                     if '95M standard' in variants else
                     '10M balanced is the closest sampling control for 95M; original models use different pretraining sampling.')
    fig.text(.5, .085,
        'Same neurons, six visual areas and five animal folds within each dataset. Chance: 16.7%. Bars: 95% animal-bootstrap intervals.\n'
        + sampling_note + '\n'
        +
        'Native feature widths vary by model size. Epochs do not match training compute or isolate decoder capacity.\n'
        'Animal holdout applies to decoder fitting; encoders saw these animals. IBL VISal has three animals.',
        ha='center', fontsize=9, linespacing=1.55)
    for suffix in ('png', 'pdf', 'svg'):
        fig.savefig(folder/f'region_decoding_sizes.{suffix}', dpi=200, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--extractions', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--atlas', type=Path, required=True)
    parser.add_argument('--epochs', type=int, nargs='+', default=[10])
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--include-standard-95m', action='store_true')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Use an existing allocation, never the login node')
    if not 1 <= args.workers <= int(os.environ['SLURM_CPUS_PER_TASK']):
        raise ValueError('Invalid worker count')
    if len(set(args.epochs)) != len(args.epochs) or not set(args.epochs) <= {5, 10, 15, 20, 25, 30}:
        raise ValueError('Choose unique retained epochs')
    import matplotlib
    matplotlib.use('Agg')
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    store = ArtifactStore(args.store)
    args.work.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    def status(state, **extra):
        write_json(args.work/'status.json', dict(state=state, elapsed_seconds=time.monotonic()-start, **extra))
    status('validating')
    store.read('analyses', ORIGINAL)
    store.read('analyses', BALANCED)
    entries = build_entries(store, args.extractions, sorted(args.epochs), args.include_standard_95m)
    stamp = implementation_stamp()
    recipe = dict(operation='nuclr_95m_size_sampling_six_visual_regions_v1', epochs=sorted(args.epochs),
        models=[{k: e[k] for k in ('model', 'variant', 'epoch', 'dimension', 'collection_id', 'checkpoint_id', 'recipe')} for e in entries],
        regions=REGIONS, probe='LDA_lsqr_auto_shrinkage_equal_priors_native_features_no_tuning',
        validation='five_animal_stratified_folds_seed42_within_dataset_identical_across_models',
        uncertainty='2000_paired_animal_bootstrap_draws_fixed_out_of_fold_predictions',
        previous_analyses=[ORIGINAL, BALANCED], implementation=stamp,
        scripts={name: file_digest(Path(__file__).with_name(name)) for name in
                 ('compare_95m_model_sizes.py', 'compare_e10_visual_regions.py', 'compare_e10_model_sizes.py', 'compare_e10_single_scaled.py')},
        atlas={name: file_digest(args.atlas/name) for name in ('allen_structure_tree.csv', 'beryl.npy')},
        caveats='Original versus balanced changes sampling; native feature widths change probe capacity. '
                'Epochs do not match compute. Probe-held-out animals were seen in pretraining. '
                '95M fused bf16 inference differs slightly from earlier eager bf16; all numerical policies recorded. '
                'IBL VISal has three animals. Intervals exclude encoder-seed and probe-refit uncertainty.')
    parents = [dict(kind='collections', id=e['collection_id']) for e in entries]
    parents += [dict(kind='analyses', id=a) for a in (ORIGINAL, BALANCED)]
    with store.build('analyses', recipe, 'NuCLR 95M versus smaller sizes: matched six-region decoding', parents) as (stage, aid):
        if stage is not None:
            status('decoding')
            tasks = [(str(store.root), entries, d, str(args.atlas), str(stage/d)) for d in DATASETS]
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
                results = list(pool.map(evaluate_one, tasks))
            for key in ('metrics', 'recalls', 'differences'):
                write_csv(stage/f'{key}.csv', [r for result in results for r in result[key]])
            write_json(stage/'results.json', results)
            render(stage, results, entries, sorted(args.epochs))
            write_json(stage/'index.json', dict(epochs=sorted(args.epochs), plots=['region_decoding_sizes.png'],
                       previous_control_predictions_reproduced=True, caveats=recipe['caveats']))
            if implementation_stamp() != stamp:
                raise RuntimeError('Analysis source changed during execution')
    result = dict(analysis_id=aid, directory=str(store.path('analyses', aid)), elapsed_seconds=time.monotonic()-start)
    write_json(args.work/'completed.json', result)
    status('complete', **{k:v for k,v in result.items() if k != 'elapsed_seconds'})
    print('DECODING_COMPLETE', json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
