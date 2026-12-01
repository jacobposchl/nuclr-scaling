"""Matched decoding trajectories for retained 42M and 10M NuCLR checkpoints."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

from scripts.compare_e10_model_sizes import comparable_recipe
from scripts.compare_e10_single_scaled import load_entry
from scripts.compare_e10_visual_regions import DATASETS, REGIONS, evaluate as evaluate_regions, read_dataset
from scripts.compare_e10_cell_types import TYPES, CONTROL, bootstrap_scores, select_cohort
from scripts.plot_visual_region_decoding_epochs import write_csv

EPOCHS = (5, 10, 15, 20, 25, 30)
REGION_REFERENCE = '617e9f5ff9ca4190c7e52d36ea8c3dcb352bedb525d35d87b57838bcbfd44c54'
CELL_REFERENCE = '3406d4a48a3282ee33be06742271ca41420077ded529f74c024df1b03281be1e'
OLD_MODELS = ('NuCLR 10M scaled', 'NuCLR 42M scaled')
VARIANTS = ('NuCLR 10M', 'NuCLR 42M')
COLORS = dict(zip(VARIANTS, ['#3476b5', '#d07830']))


def validate_checkpoint_set(entries, epochs=EPOCHS):
    expected = {(variant, epoch) for variant in VARIANTS for epoch in epochs}
    found = [(e['variant'], e['epoch']) for e in entries]
    if len(found) != len(set(found)) or set(found) != expected:
        raise ValueError('Need exactly one completed checkpoint per model and requested epoch')


def load_entries(store, extraction_root, epochs=EPOCHS):
    entries = []
    for variant in VARIANTS:
        for epoch in epochs:
            if variant == VARIANTS[0]:
                work, label = 'nuclr-and-rd-all-checkpoints', f'NuCLR-E{epoch}'
            else:
                work = 'nuclr-42m-e10-all-datasets' if epoch == 10 else 'nuclr-42m-retained-epochs'
                label = f'NuCLR-42M-E{epoch}'
            entry = dict(load_entry(extraction_root, work, label, label), variant=variant, epoch=epoch)
            training = store.read('checkpoints', entry['checkpoint_id'])['recipe']['training']
            if training['completed_epochs'] != epoch or training['family'] != 'NuCLR' or 'embedding_layout' in entry['recipe']:
                raise ValueError(f'Wrong checkpoint epoch or family: {label}')
            for dataset in DATASETS:
                if entries and comparable_recipe(entry['recipe'], dataset) != comparable_recipe(entries[0]['recipe'], dataset):
                    raise ValueError(f'Incompatible input or inference settings: {label}, {dataset}')
            entries.append(entry)
    validate_checkpoint_set(entries, epochs)
    return entries


def check_e10(store, folder, entries, dataset, kind):
    """Require identical held-out labels, neurons, folds and predictions at E10."""
    import numpy as np
    reference = REGION_REFERENCE if kind == 'region' else CELL_REFERENCE
    with np.load(store.path('analyses', reference) / dataset / 'predictions.npz', allow_pickle=False) as old, \
            np.load(folder / 'predictions.npz', allow_pickle=False) as new:
        for key in ('unit_uid', 'labels', 'animal', 'folds'):
            np.testing.assert_array_equal(new[key], old[key])
        for entry in entries:
            if entry['epoch'] != 10:
                continue
            old_name = OLD_MODELS[VARIANTS.index(entry['variant'])]
            old_index = list(old['model_names']).index(old_name)
            new_index = list(new['model_names']).index(entry['label'])
            np.testing.assert_array_equal(new[f'model_{new_index}_predictions'], old[f'model_{old_index}_predictions'])


def evaluate_cell_epochs(task):
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score
    from src.artifacts.brain_region_decoding import beryl_gray_mapping, region_probe
    from src.artifacts.store import ArtifactStore, digest, write_json
    root, entries, dataset, atlas, labels_path, output = task
    store, output = ArtifactStore(root), Path(output)
    output.mkdir()
    mapping = beryl_gray_mapping(atlas)
    reference, pooling_reference = None, None
    predictions, provenance, arrays, fold_records = {}, [], {}, []
    for entry in entries:
        rows, x, pooling, payloads = read_dataset(store, entry, dataset)
        dimension = 512 if entry['variant'] == VARIANTS[1] else 256
        if x.shape[1] != dimension:
            raise ValueError('Unexpected embedding dimension')
        if reference is None:
            reference, pooling_reference = rows, pooling
            selected, cohort, y, groups, folds, assignments = select_cohort(rows, mapping, labels_path)
            rates = np.array([[rows[i]['firing_rate_hz']] for i in selected])
            arrays.update(unit_uid=np.array([r['unit_uid'] for r in cohort]), labels=y, animal=groups, folds=assignments)
        elif rows != reference or pooling != pooling_reference:
            raise ValueError('Cell-type models differ in neurons or averaging windows')
        predicted, fold_ids, stats = region_probe(x[selected].astype(np.float64), y, folds)
        np.testing.assert_array_equal(assignments, fold_ids)
        predictions[entry['label']] = predicted
        fold_records.extend(dict(model=entry['label'], epoch=entry['epoch'], dataset=dataset, **r) for r in stats)
        provenance.append(dict(model=entry['label'], collection_id=entry['collection_id'], consumed_payloads=payloads))
        print(f"CELL FIT {entry['label']} {dataset}: {len(y)} neurons", flush=True)
        del x
    predictions[CONTROL], _, stats = region_probe(rates, y, folds)
    fold_records.extend(dict(model=CONTROL, epoch=None, dataset=dataset, **r) for r in stats)
    intervals, differences = bootstrap_scores(y, groups, predictions)
    by_name = {e['label']: e for e in entries}
    metrics = []
    for i, (label, predicted) in enumerate(predictions.items()):
        low, high = intervals[label]
        recall = recall_score(y, predicted, labels=TYPES, average=None)
        entry = by_name.get(label)
        metric = dict(model=label, epoch=entry['epoch'] if entry else None, dataset=dataset,
            dimensions=(512 if entry['variant'] == VARIANTS[1] else 256) if entry else 1,
            neurons=len(y), animals=len(set(groups)), balanced_accuracy=float(balanced_accuracy_score(y, predicted)),
            macro_f1=float(f1_score(y, predicted, average='macro')), sst_recall=float(recall[0]), vip_recall=float(recall[1]),
            bootstrap_low=low, bootstrap_high=high, chance=.5)
        metrics.append(metric)
        arrays[f'model_{i}_predictions'] = predicted
        arrays[f'model_{i}_confusion_counts'] = confusion_matrix(y, predicted, labels=TYPES)
        print(json.dumps(metric), flush=True)
    scores = {r['model']: r['balanced_accuracy'] for r in metrics}
    for row in differences:
        row.update(dataset=dataset, balanced_accuracy_difference=scores[row['candidate']]-scores[row['baseline']])
    arrays['model_names'] = np.array(list(predictions))
    arrays['cell_types'] = np.array(TYPES)
    np.savez_compressed(output / 'predictions.npz', **arrays)
    coverage = [dict(dataset=dataset, cell_type=label, neurons=int(sum(y == label)),
                     animals=len(set(groups[y == label]))) for label in TYPES]
    for filename, values in [('metrics.csv', metrics), ('cohort.csv', cohort), ('coverage.csv', coverage),
                             ('differences.csv', differences), ('fold_metrics.csv', fold_records)]:
        write_csv(output / filename, values)
    write_json(output / 'consumed_payloads.json', provenance)
    return dict(dataset=dataset, metrics=metrics, coverage=coverage, differences=differences,
                cohort_identity=digest(cohort), pooling_identity=digest(pooling_reference))


def evaluate_one(task):
    from src.artifacts.store import ArtifactStore
    kind, root, entries, dataset, atlas, labels_path, output = task
    if kind == 'region':
        result = evaluate_regions((root, entries, dataset, atlas, output))
    else:
        result = evaluate_cell_epochs((root, entries, dataset, atlas, labels_path, output))
    check_e10(ArtifactStore(root), Path(output), entries, dataset, kind)
    return dict(result, task=kind)


def plot(folder, results, entries, store, epochs):
    import matplotlib.pyplot as plt
    for kind, datasets, title, filename in [
            ('region', DATASETS, 'Six visual-region decoding', 'visual_region_decoding_epochs'),
            ('cell', DATASETS[:2], 'SST versus VIP decoding', 'cell_type_decoding_epochs')]:
        prior_id = REGION_REFERENCE if kind == 'region' else CELL_REFERENCE
        prior = json.loads((store.path('analyses', prior_id) / 'results.json').read_text())
        fig, axes = plt.subplots(1, len(datasets), figsize=(5.2*len(datasets), 6.6), sharey=True)
        fig.subplots_adjust(left=.065, right=.985, top=.71, bottom=.23, wspace=.12)
        for ax, dataset, name in zip(axes, datasets, ['Allen Visual Behavior', 'Allen Visual Coding', 'IBL']):
            result = next(r for r in results if r['task'] == kind and r['dataset'] == dataset)
            for variant in VARIANTS:
                labels = {e['label'] for e in entries if e['variant'] == variant}
                records = sorted([r for r in result['metrics'] if r['model'] in labels], key=lambda r: r['epoch'])
                x = [r['epoch'] for r in records]
                y = [100*r['balanced_accuracy'] for r in records]
                ax.plot(x, y, color=COLORS[variant], marker='o', label=variant, linewidth=2)
                ax.fill_between(x, [100*r['bootstrap_low'] for r in records], [100*r['bootstrap_high'] for r in records],
                                color=COLORS[variant], alpha=.12)
            old = next(r for r in prior if r['dataset'] == dataset)
            single = next(r for r in old['metrics'] if r['model'] == 'NuCLR 10M single')
            ax.scatter([10], [100*single['balanced_accuracy']], color='#555555', marker='X', s=65,
                       label='10M single dataset (E10)', zorder=5)
            chance = 100*result['metrics'][0]['chance']
            ax.axhline(chance, color='#888888', linestyle='--', linewidth=1, label='Chance')
            if kind == 'cell':
                rate = next(r for r in result['metrics'] if r['model'] == CONTROL)
                ax.axhline(100*rate['balanced_accuracy'], color='#785b86', linestyle=':', label='Firing rate only')
                counts = ' · '.join(f"{r['neurons']} {r['cell_type']} ({r['animals']} animals)" for r in result['coverage'])
            else:
                first = result['metrics'][0]
                counts = f"{first['neurons']:,} neurons · {first['animals']} animals"
            ax.set(title=f'{name}\n{counts}', xlabel='Epoch', xticks=EPOCHS, xlim=(4, 31), ylim=(0, 102))
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='y', alpha=.2)
        axes[0].set_ylabel('Animal-held-out balanced accuracy (%)')
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .87), ncols=len(labels), frameon=False, fontsize=9)
        fig.suptitle(f'{title} across pretraining\n42M versus 10M NuCLR · both trained on VB + VC + IBL', fontsize=15, y=.98)
        caution = ('IBL VISal: only 86 neurons from 3 animals; intervals average over classes present in each bootstrap draw.'
                   if kind == 'region' else 'Few labeled animals/neurons; regional composition is not matched between cell types. IBL labels unavailable.')
        fig.text(.5, .06, 'Same neurons and five animal folds at every epoch. Shading: pointwise 95% animal-bootstrap intervals.\n'
                 'Full embeddings: 256 dimensions for 10M, 512 for 42M. Animal holdout applies to probes, not encoder pretraining.\n'
                 + caution, ha='center', fontsize=9, linespacing=1.5)
        for suffix in ('png', 'pdf', 'svg'):
            fig.savefig(folder / f'{filename}.{suffix}', dpi=220, facecolor='white', bbox_inches='tight')
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ('store', 'extractions', 'work', 'atlas', 'coding-labels'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--preflight-e10', action='store_true', help='Validate full analysis on the already available E10 pair')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Run inside an existing compute allocation')
    if int(os.environ['SLURM_CPUS_PER_TASK']) < 3:
        raise ValueError('Need at least three allocated CPUs')
    import matplotlib
    matplotlib.use('Agg')
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    start = time.monotonic()
    store = ArtifactStore(args.store)
    for aid in (REGION_REFERENCE, CELL_REFERENCE):
        store.read('analyses', aid)
    labels_hash = file_digest(args.coding_labels)
    if labels_hash != store.read('analyses', CELL_REFERENCE, verify=False)['recipe']['coding_labels_sha256']:
        raise ValueError('Cell-type annotations changed')
    epochs = (10,) if args.preflight_e10 else EPOCHS
    entries = load_entries(store, args.extractions, epochs)
    source = implementation_stamp()
    recipe = dict(operation='nuclr_42m_vs_10m_decoding_epochs_v1', epochs=epochs,
        collections=[dict(label=e['label'], variant=e['variant'], epoch=e['epoch'], id=e['collection_id']) for e in entries],
        regions=REGIONS, probe='LDA_lsqr_auto_shrinkage_uniform_priors_no_tuning',
        validation='same_positive_rate_neurons_and_all_windows; five_animal_folds_fixed_from_E10_evaluation',
        uncertainty='2000_paired_animal_bootstrap_fixed_OOF_predictions; cell_types_stratified_by_genotype; pointwise_intervals',
        references=dict(region=REGION_REFERENCE, cell=CELL_REFERENCE), coding_labels_sha256=labels_hash,
        atlas_files={name: file_digest(args.atlas/name) for name in ('allen_structure_tree.csv', 'beryl.npy')},
        implementation=source, scripts={name: file_digest(Path(__file__).with_name(name)) for name in (
            'analyze_42m_epochs.py', 'compare_e10_model_sizes.py', 'compare_e10_single_scaled.py',
            'compare_e10_visual_regions.py', 'compare_e10_cell_types.py', 'plot_cell_type_probe_epochs.py')},
        caveats='Probe-held-out animals seen by encoder; single/scaled E10 schedules and steps differ; 256 vs 512 dimensions; '
                'single seed; no refit or encoder uncertainty; rare IBL VISal and VB VIP; cell-type regions/rates unmatched.')
    parents = [dict(kind='collections', id=e['collection_id']) for e in entries]
    parents += [dict(kind='analyses', id=aid) for aid in (REGION_REFERENCE, CELL_REFERENCE)]
    with store.build('analyses', recipe, 'NuCLR 42M and 10M: region and cell-type decoding trajectories', parents) as (stage, aid):
        if stage is not None:
            tasks = [(kind, str(store.root), entries, d, str(args.atlas.resolve()), str(args.coding_labels.resolve()),
                      str(stage/f'{kind}-{d}')) for kind, datasets in [('region', DATASETS), ('cell', DATASETS[:2])] for d in datasets]
            with ProcessPoolExecutor(max_workers=3, mp_context=mp.get_context('spawn')) as pool:
                results = list(pool.map(evaluate_one, tasks))
            for name in ('metrics', 'differences'):
                records = [dict(task=r['task'], **row) for r in results for row in r[name]]
                fields = list(dict.fromkeys(key for row in records for key in row))
                write_csv(stage/f'{name}.csv', [{key: row.get(key) for key in fields} for row in records])
            write_json(stage/'results.json', results)
            plot(stage, results, entries, store, epochs)
            write_json(stage/'index.json', dict(plots=['visual_region_decoding_epochs.png', 'cell_type_decoding_epochs.png'],
                                               epochs=epochs, e10_predictions_reproduced=True, caveats=recipe['caveats']))
            if file_digest(args.coding_labels) != labels_hash or implementation_stamp() != source:
                raise ValueError('Analysis inputs changed during fitting')
    args.work.mkdir(parents=True, exist_ok=True)
    result = dict(analysis_id=aid, directory=str(store.path('analyses', aid)), elapsed_seconds=time.monotonic()-start)
    write_json(args.work / ('preflight.json' if args.preflight_e10 else 'decoding_completed.json'), result)
    print('DECODING_COMPLETE '+json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
