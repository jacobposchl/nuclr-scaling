"""Matched SST/VIP probes for single 10M, scaled 10M and scaled 42M NuCLR."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import combinations
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

from scripts.compare_e10_model_sizes import MODELS, build_entries
from scripts.compare_e10_visual_regions import REGIONS, read_dataset
from scripts.plot_cell_type_probe_epochs import cell_type_folds
from scripts.plot_variant_centroid_distances import DATASETS
from scripts.plot_visual_region_decoding_epochs import write_csv

PREVIOUS = '16e32f606b253a9c16b966b8970e8b88d9d4441efd7ea1b8cd593353384fdceb'
TYPES = ('Sst', 'Vip')
CONTROL = 'Firing rate only'


def select_cohort(rows, mapping, labels_path):
    import numpy as np
    from src.artifacts.embedding_overview import add_coding_labels
    annotated = add_coding_labels(rows, labels_path)
    with Path(labels_path).open() as stream:
        lookup = {(r['session_id'], r['unit_id']): r for r in csv.DictReader(stream)}
    selected, cohort = [], []
    for i, row in enumerate(annotated):
        area = mapping[row['brain_region']]
        if area not in REGIONS or row['firing_rate_hz'] <= 0 or row['cell_type'] not in TYPES:
            continue
        if row['dataset_id'] == DATASETS[0]:
            positive, genotype = row.get('optotagging_cre_positive'), row.get('optotagged_cell_type')
        elif row['dataset_id'] == DATASETS[1]:
            annotation = lookup[row['session_id'], row['unit_id'].split('/')[-1]]
            positive, genotype = annotation['optotagging_cre_positive'], annotation['optotagging_genotype']
        else:
            raise ValueError('No verified cell-type labels for this dataset')
        if positive != 'True' or genotype != row['cell_type']:
            raise ValueError('Cell-type label lacks matching positive optotagging evidence')
        selected.append(i)
        cohort.append(dict(unit_uid=row['unit_uid'], dataset=row['dataset_id'], animal=row['subject_uid'],
                           area=area, cell_type=row['cell_type']))
    y = np.array([r['cell_type'] for r in cohort])
    groups = np.array([r['animal'] for r in cohort])
    folds = cell_type_folds(y, groups)
    assignments = np.full(len(y), -1, dtype=int)
    for fold, (_, test) in enumerate(folds):
        assignments[test] = fold
    if np.any(assignments < 0):
        raise ValueError('Incomplete animal holdout')
    for row, fold in zip(cohort, assignments):
        row['fold'] = int(fold)
    return np.array(selected), cohort, y, groups, folds, assignments


def bootstrap_scores(labels, groups, predictions, repeats=2000):
    """Resample animals within each type, jointly across models, retaining both classes."""
    import numpy as np
    subjects, indices = np.unique(groups, return_inverse=True)
    subject_types = []
    for subject in subjects:
        values = np.unique(labels[groups == subject])
        if len(values) != 1:
            raise ValueError('Expected one verified genotype per animal')
        subject_types.append(values[0])
    subject_types = np.array(subject_types)
    if set(subject_types) != set(TYPES):
        raise ValueError('Both cell types are required')
    rng = np.random.default_rng(42)
    totals = np.bincount(indices, minlength=len(subjects))
    draws = {model: np.zeros(repeats) for model in predictions}
    for label in TYPES:
        selected = np.flatnonzero(subject_types == label)
        weights = rng.multinomial(len(selected), np.full(len(selected), 1/len(selected)), repeats)
        denominator = weights @ totals[selected]
        for model, predicted in predictions.items():
            correct = np.bincount(indices, weights=(predicted == labels).astype(float), minlength=len(subjects))
            draws[model] += .5 * (weights @ correct[selected]) / denominator
    intervals = {model: list(map(float, np.quantile(values, [.025, .975]))) for model, values in draws.items()}
    differences = []
    for baseline, candidate in combinations(predictions, 2):
        low, high = np.quantile(draws[candidate] - draws[baseline], [.025, .975])
        differences.append(dict(baseline=baseline, candidate=candidate, bootstrap_low=float(low), bootstrap_high=float(high)))
    return intervals, differences


def evaluate(task):
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score
    from src.artifacts.brain_region_decoding import beryl_gray_mapping, region_probe
    from src.artifacts.store import ArtifactStore, digest, write_json
    root, entries, dataset, atlas, labels_path, output = task
    store, output = ArtifactStore(root), Path(output)
    output.mkdir()
    mapping = beryl_gray_mapping(atlas)
    reference, pooling_reference = None, None
    metrics, fold_metrics, predictions, provenance, arrays = [], [], {}, [], {}
    dimensions = [dict(zip((*MODELS, 'NuCLR 95M scaled'), (256, 256, 512, 768)))[entry['model']] for entry in entries]
    for entry, dimension in zip(entries, dimensions):
        rows, x, pooling, payloads = read_dataset(store, entry, dataset)
        if x.shape[1] != dimension:
            raise ValueError('Unexpected embedding dimension')
        if reference is None:
            reference, pooling_reference = rows, pooling
            selected, cohort, y, groups, folds, assignments = select_cohort(rows, mapping, labels_path)
            rates = np.array([[rows[i]['firing_rate_hz']] for i in selected])
            arrays.update(unit_uid=np.array([r['unit_uid'] for r in cohort]), labels=y, animal=groups, folds=assignments)
        elif rows != reference or pooling != pooling_reference:
            raise ValueError('Models differ in neuron metadata or averaging windows')
        predicted, fold_ids, stats = region_probe(x[selected].astype(np.float64), y, folds)
        np.testing.assert_array_equal(fold_ids, assignments)
        predictions[entry['model']] = predicted
        fold_metrics.extend(dict(model=entry['model'], dataset=dataset, **r) for r in stats)
        provenance.append(dict(model=entry['model'], collection_id=entry['collection_id'], consumed_payloads=payloads))
        del x
    predicted, _, stats = region_probe(rates, y, folds)
    predictions[CONTROL] = predicted
    fold_metrics.extend(dict(model=CONTROL, dataset=dataset, **r) for r in stats)
    intervals, differences = bootstrap_scores(y, groups, predictions)
    for i, (model, predicted) in enumerate(predictions.items()):
        recall = recall_score(y, predicted, labels=TYPES, average=None)
        low, high = intervals[model]
        metrics.append(dict(dataset=dataset, model=model, epoch=10, dimensions=[*dimensions, 1][i],
            neurons=len(y), animals=len(set(groups)), balanced_accuracy=float(balanced_accuracy_score(y, predicted)),
            macro_f1=float(f1_score(y, predicted, average='macro')), sst_recall=float(recall[0]), vip_recall=float(recall[1]),
            bootstrap_low=low, bootstrap_high=high, chance=.5))
        arrays[f'model_{i}_predictions'] = predicted
        arrays[f'model_{i}_confusion_counts'] = confusion_matrix(y, predicted, labels=TYPES)
        print(json.dumps(metrics[-1]), flush=True)
    scores = {r['model']: r['balanced_accuracy'] for r in metrics}
    for row in differences:
        row.update(dataset=dataset, balanced_accuracy_difference=scores[row['candidate']] - scores[row['baseline']])
    coverage = [dict(dataset=dataset, cell_type=label, neurons=int(sum(y == label)),
                     animals=len(set(groups[y == label]))) for label in TYPES]
    region_coverage = [dict(dataset=dataset, region=region, cell_type=label,
                           neurons=sum(r['area'] == region and r['cell_type'] == label for r in cohort),
                           animals=len({r['animal'] for r in cohort if r['area'] == region and r['cell_type'] == label}))
                       for region in REGIONS for label in TYPES]
    # The scaled 10M model is a reproducibility control for the earlier cell-type analysis.
    previous = store.path('analyses', PREVIOUS) / 'NuCLR-E10'
    with (previous / 'cohort.csv').open() as stream:
        old_cohort = [dict(r, fold=int(r['fold'])) for r in csv.DictReader(stream) if r['dataset'] == dataset]
    if cohort != old_cohort:
        raise ValueError('Cell-type cohort or folds changed from the previous analysis')
    with (previous / 'predictions.csv').open() as stream:
        old_predictions = [r['predicted'] for r in csv.DictReader(stream) if r['dataset'] == dataset and r['representation'] == 'full']
    np.testing.assert_array_equal(predictions[MODELS[1]], old_predictions)
    if len(entries) == 4:
        prior = store.path('analyses', '3406d4a48a3282ee33be06742271ca41420077ded529f74c024df1b03281be1e') / dataset
        with np.load(prior/'predictions.npz', allow_pickle=False) as previous_predictions:
            for key in ('unit_uid', 'labels', 'animal', 'folds'):
                np.testing.assert_array_equal(arrays[key], previous_predictions[key])
            for model in (*MODELS, CONTROL):
                j = list(previous_predictions['model_names']).index(model)
                np.testing.assert_array_equal(predictions[model], previous_predictions[f'model_{j}_predictions'])
    arrays['model_names'] = np.array(list(predictions))
    arrays['cell_types'] = np.array(TYPES)
    np.savez_compressed(output / 'predictions.npz', **arrays)
    for filename, values in [('metrics.csv', metrics), ('fold_metrics.csv', fold_metrics), ('cohort.csv', cohort),
                             ('coverage.csv', coverage), ('region_coverage.csv', region_coverage), ('differences.csv', differences)]:
        write_csv(output / filename, values)
    write_json(output / 'consumed_payloads.json', provenance)
    result = dict(dataset=dataset, metrics=metrics, differences=differences, coverage=coverage,
                  cohort_identity=digest(cohort), pooling_identity=digest(pooling_reference),
                  previous_cohort_and_scaled_10m_predictions_reproduced=True)
    write_json(output / 'index.json', result)
    return result


def plot(folder, results):
    import matplotlib.pyplot as plt
    colors = ['#a3b3c4', '#3476b5', '#d07830', '#c43c47']
    models = [r['model'] for r in results[0]['metrics'] if r['model'] != CONTROL]
    ticks = ['10M\nsingle dataset', '10M\nscaled', '42M wide\nscaled', '95M wide\nscaled'][:len(models)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.6), sharey=True)
    fig.subplots_adjust(left=.075, right=.98, bottom=.27, top=.75, wspace=.15)
    for ax, result, title in zip(axes, results, ['Allen Visual Behavior', 'Allen Visual Coding']):
        records = {r['model']: r for r in result['metrics']}
        scores = [100*records[m]['balanced_accuracy'] for m in models]
        ax.bar(range(len(models)), scores, color=colors[:len(models)], width=.65)
        for i, model in enumerate(models):
            low, high = [100*records[model][k] for k in ('bootstrap_low', 'bootstrap_high')]
            ax.vlines(i, low, high, color='#333333', linewidth=1.3)
            ax.hlines([low, high], i-.07, i+.07, color='#333333', linewidth=1.3)
            ax.text(i, max(high, scores[i])+1.8, f'{scores[i]:.1f}%', ha='center', fontsize=11)
        control = 100*records[CONTROL]['balanced_accuracy']
        ax.axhline(50, linestyle='--', color='#777777', label='Chance: 50%')
        ax.axhline(control, linestyle=':', color='#785b86', label=f'Firing rate only: {control:.1f}%')
        counts = ' · '.join(f"{r['neurons']} {r['cell_type']} / {r['animals']} animals" for r in result['coverage'])
        ax.set(title=f'{title}\n{counts}', ylim=(0, 106), xticks=range(len(models)), xticklabels=ticks)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc='lower right', fontsize=9)
    axes[0].set_ylabel('Animal-held-out balanced accuracy (%)')
    fig.suptitle('NuCLR at epoch 10: SST versus VIP decoding\nSingle dataset vs. scaled model sizes',
                 fontsize=16, y=.97)
    fig.text(.5, .065,
             'Positive optotagging labels within the six shared visual regions; unlabeled neurons excluded. IBL labels unavailable.\n'
             'Same neurons and five animal-stratified folds per dataset. Whiskers: 95% bootstrap intervals, animals resampled within type.\n'
             'Exploratory: few labeled neurons/animals; region and firing-rate distributions are not matched between cell types.\n'
             'Scaled: VB + VC + IBL. Standard sampling. Native embedding widths differ; animal holdout applies to probes, not encoder pretraining.',
             ha='center', fontsize=8.7, linespacing=1.5)
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(folder / f'e10_cell_type_comparison.{extension}', dpi=220, facecolor='white', bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ('store', 'extractions', 'work', 'atlas', 'coding-labels'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--include-standard-95m', action='store_true')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Use an existing allocation, never the login node')
    if int(os.environ['SLURM_CPUS_PER_TASK']) < 2:
        raise ValueError('Two parallel dataset probes require two allocated CPUs')
    import matplotlib
    matplotlib.use('Agg')
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    start = time.monotonic()
    store = ArtifactStore(args.store)
    prior = store.read('analyses', PREVIOUS)
    labels_hash = file_digest(args.coding_labels)
    if labels_hash != prior['recipe']['coding_labels_sha256']:
        raise ValueError('Changed cell-type annotations')
    if args.include_standard_95m:
        from scripts.nuclr_four_variant_entries import build_entries as four_entries
        entries = four_entries(store, args.extractions, DATASETS)
        store.read('analyses', '3406d4a48a3282ee33be06742271ca41420077ded529f74c024df1b03281be1e')
    else:
        entries = {d: es for d, es in build_entries(store, args.extractions).items() if d in DATASETS}
    recipe = dict(operation=('e10_four_standard_nuclr_sst_vip_v1' if args.include_standard_95m else
                            'e10_single10m_scaled10m_scaled42m_sst_vip_v1'),
        models={d: [dict(model=e['model'], collection_id=e['collection_id'], checkpoint_id=e['checkpoint_id'],
                         extraction_implementation=e['recipe']['implementation']) for e in es] for d, es in entries.items()},
        regions=list(REGIONS), selection='positive_rate_Sst_or_Vip_with_matching_positive_optotagging_evidence',
        labels=prior['recipe']['labels'], coding_labels_sha256=labels_hash,
        coding_labels_source=prior['recipe']['coding_labels_source'], previous_evaluation=PREVIOUS,
        probe='LDA_lsqr_auto_shrinkage_equal_priors_full_native_embeddings; raw_firing_rate_control; no_tuning',
        validation='five_animal_stratified_folds_seed42_with_both_types_in_every_train_and_test_fold',
        uncertainty='2000_paired_bootstrap_draws_animals_stratified_by_type_seed42_fixed_OOF_predictions',
        implementation=implementation_stamp(),
        scripts={name: file_digest(Path('scripts') / name) for name in ('compare_e10_cell_types.py',
            'compare_e10_model_sizes.py', 'compare_e10_single_scaled.py', 'compare_e10_visual_regions.py',
            'plot_cell_type_probe_epochs.py', 'plot_visual_region_decoding_epochs.py', 'nuclr_four_variant_entries.py')},
        atlas_files={name: file_digest(args.atlas / name) for name in ('allen_structure_tree.csv', 'beryl.npy')},
        limitations=['IBL has no comparable verified labels in the current collection; no negative class inferred from unlabeled neurons.',
                     'Exploratory: VB has only 35 VIP neurons; VC has only five VIP and six SST animals.',
                     'Different label-selection criteria across datasets; region and firing-rate composition are not controlled.',
                     'Animals held out from probe fitting were included in encoder pretraining; no encoder seed or refit uncertainty.',
                     'Native embedding dimensions differ (256/512/768); single/scaled E10 updates and LR schedules differ.',
                     '95M uses validated fused BF16 inference; earlier controls use eager BF16.'])
    parents = [dict(kind='collections', id=cid) for cid in sorted({e['collection_id'] for es in entries.values() for e in es})]
    parents.append(dict(kind='analyses', id=PREVIOUS))
    if args.include_standard_95m:
        parents.append(dict(kind='analyses', id='3406d4a48a3282ee33be06742271ca41420077ded529f74c024df1b03281be1e'))
    with store.build('analyses', recipe, 'E10 NuCLR cell types: single dataset versus scaled model sizes', parents) as (stage, aid):
        if stage is not None:
            tasks = [(str(store.root), entries[d], d, str(args.atlas.resolve()), str(args.coding_labels.resolve()), str(stage/d))
                     for d in DATASETS]
            with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
                results = list(pool.map(evaluate, tasks))
            if file_digest(args.coding_labels) != labels_hash:
                raise ValueError('Annotations changed while fitting')
            for key in ('metrics', 'differences', 'coverage'):
                write_csv(stage / f'{key}.csv', [row for result in results for row in result[key]])
            write_json(stage / 'results.json', results)
            plot(stage, results)
            write_json(stage / 'index.json', dict(primary_plot='e10_cell_type_comparison.png', limitations=recipe['limitations'],
                                                previous_cohort_and_scaled_10m_predictions_reproduced=True))
    args.work.mkdir(parents=True, exist_ok=True)
    result = dict(analysis_id=aid, directory=str(store.path('analyses', aid)), elapsed_seconds=time.monotonic()-start)
    write_json(args.work / 'completed.json', result)
    print('COMPARISON_COMPLETE '+json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
