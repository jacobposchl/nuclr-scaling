"""Separate all-region decoding tasks for VB, VC and IBL across NuCLR sizes/epochs."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

from scripts.compare_95m_model_sizes import data_recipe
from scripts.compare_e10_single_scaled import load_entry
from scripts.compare_e10_visual_regions import accuracy_interval, read_dataset
from scripts.plot_visual_region_decoding_epochs import write_csv

EPOCHS = (5, 10, 20)
DATASETS = ('allen_visual_behavior', 'allen_visual_coding', 'ibl_brain_wide_bench_2026')
MODELS = ('10M scaled', '42M wide', '95M wide')
PREVIOUS_IBL = 'a2e0bf24e7dfb3fac87a136bf8f7958859bafc647ee8f1c9f7653e733bed7449'
PREVIOUS_MODEL_INDICES = {'10M scaled': 1, '42M wide': 2, '95M wide': 3}


def build_entries(store, root):
    entries = []
    for model, dimension, family in zip(MODELS, (256, 512, 768), ('NuCLR', 'NuCLR', 'NuCLR-95M-standard')):
        for epoch in EPOCHS:
            if model == MODELS[0]:
                work, label = 'nuclr-and-rd-all-checkpoints', f'NuCLR-E{epoch}'
            elif model == MODELS[1]:
                work = 'nuclr-42m-e10-all-datasets' if epoch == 10 else 'nuclr-42m-retained-epochs'
                label = f'NuCLR-42M-E{epoch}'
            else:
                work, label = 'nuclr-95m-standard-e5-e10-e20-fused-means', f'NuCLR-95M-standard-E{epoch}'
            entry = dict(load_entry(root, work, label, model), epoch=epoch, dimension=dimension,
                         key=f'{model} E{epoch}')
            training = store.read('checkpoints', entry['checkpoint_id'], verify=False)['recipe']['training']
            if training['completed_epochs'] != epoch or training['family'] != family:
                raise ValueError('Wrong checkpoint epoch or training variant')
            if 'embedding_layout' in entry['recipe']:
                raise ValueError('Expected ordinary NuCLR, not rate-separated embeddings')
            index = json.loads((store.path('collections', entry['collection_id']) / 'index.json').read_text())
            if index['dimension'] != dimension:
                raise ValueError('Wrong embedding dimension')
            for dataset in DATASETS:
                if entries and data_recipe(entry['recipe'], dataset) != data_recipe(entries[0]['recipe'], dataset):
                    raise ValueError(f'Incompatible input data or pooling: {entry["key"]}, {dataset}')
            entries.append(entry)
    return entries


def select_cohort(rows, mapping, dataset):
    import numpy as np
    from src.artifacts.brain_region_decoding import animal_folds, region_cohorts
    if {r['dataset_id'] for r in rows} != {dataset}:
        raise ValueError('Each decoder must use exactly one dataset')
    cohorts, coverage = region_cohorts(rows, mapping, min_neurons=50, min_animals=5)
    selected = cohorts[dataset]
    labels = np.array([mapping[rows[i]['brain_region']] for i in selected])
    groups = np.array([rows[i]['subject_uid'] for i in selected])
    folds = animal_folds(labels, groups)
    assignments = np.full(len(selected), -1, dtype=int)
    for fold, (_, test) in enumerate(folds):
        assignments[test] = fold
    assert (assignments >= 0).all()
    cohort = [dict(unit_uid=rows[i]['unit_uid'], dataset=dataset, animal=str(groups[j]),
                   region=str(labels[j]), fold=int(assignments[j]), firing_rate_hz=rows[i]['firing_rate_hz'])
              for j, i in enumerate(selected)]
    return selected, labels, groups, folds, assignments, cohort, coverage


def check_previous_ibl(store, entry, arrays):
    """The three E10 IBL probes must reproduce the prior all-region analysis exactly."""
    import numpy as np
    index = PREVIOUS_MODEL_INDICES[entry['model']]
    path = store.path('analyses', PREVIOUS_IBL) / f'model_{index}' / 'predictions.npz'
    with np.load(path, allow_pickle=False) as previous:
        for key in ('unit_uid', 'labels', 'animal', 'folds', 'regions', 'predictions', 'confusion_counts'):
            np.testing.assert_array_equal(arrays[key], previous[key], err_msg=f'IBL E10 differs: {entry["model"]}, {key}')


def evaluate_one(task):
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score
    from src.artifacts.brain_region_decoding import beryl_gray_mapping, region_probe
    from src.artifacts.store import ArtifactStore, digest, write_json
    root, entry, dataset, atlas, reference_path, output_path = task
    started = time.monotonic()
    store, output = ArtifactStore(root), Path(output_path)
    output.mkdir()
    reference = json.loads(Path(reference_path).read_text())
    rows, x, pooling, payloads = read_dataset(store, entry, dataset)
    if digest(rows) != reference['rows_identity'] or digest(pooling) != reference['pooling_identity']:
        raise ValueError('Models differ in exact neuron metadata or averaging windows')
    if x.shape[1] != entry['dimension']:
        raise ValueError('Unexpected embedding width')
    selected, labels, groups, folds, assignments, cohort, _ = select_cohort(rows, beryl_gray_mapping(atlas), dataset)
    if digest(cohort) != reference['cohort_identity']:
        raise ValueError('Models differ in selected neurons, labels or animal folds')
    print(f'FIT {dataset} {entry["key"]}: {len(labels)} neurons, {len(set(labels))} regions', flush=True)
    predictions, actual_folds, fold_stats = region_probe(x[selected].astype(np.float64), labels, folds)
    del x
    np.testing.assert_array_equal(actual_folds, assignments)
    low, high = accuracy_interval(labels, groups, predictions)
    regions = np.unique(labels)
    key = dict(model=entry['model'], epoch=entry['epoch'], dataset=dataset)
    metric = dict(**key, dimensions=entry['dimension'], neurons=len(labels), animals=len(set(groups)),
                  regions=len(regions), balanced_accuracy=float(balanced_accuracy_score(labels, predictions)),
                  macro_f1=float(f1_score(labels, predictions, average='macro')),
                  bootstrap_low=float(low), bootstrap_high=float(high), chance=1 / len(regions),
                  elapsed_seconds=time.monotonic() - started)
    recalls = [dict(**key, region=str(region), recall=float(score), neurons=int(sum(labels == region)),
                    animals=len(set(groups[labels == region])))
               for region, score in zip(regions, recall_score(labels, predictions, labels=regions, average=None, zero_division=0))]
    arrays = dict(unit_uid=np.array([r['unit_uid'] for r in cohort]), labels=labels, animal=groups,
                  folds=assignments, regions=regions, predictions=predictions,
                  confusion_counts=confusion_matrix(labels, predictions, labels=regions))
    prior_checked = dataset == DATASETS[2] and entry['epoch'] == 10
    if prior_checked:
        check_previous_ibl(store, entry, arrays)
    np.savez_compressed(output / 'predictions.npz', **arrays)
    write_json(output / 'consumed_payloads.json', dict(collection_id=entry['collection_id'], consumed_payloads=payloads))
    write_csv(output / 'fold_metrics.csv', [dict(**key, **r) for r in fold_stats])
    result = dict(metric=metric, recalls=recalls, cohort_identity=digest(cohort), pooling_identity=digest(pooling),
                  previous_ibl_predictions_reproduced=prior_checked)
    write_json(output / 'index.json', result)
    print('MODEL_COMPLETE', json.dumps(metric), flush=True)
    return result


def paired_comparisons(stage, entries, dataset, results):
    import numpy as np
    from src.artifacts.brain_region_decoding import paired_animal_bootstrap
    arrays = {}
    reference = None
    for index, entry in enumerate(entries):
        with np.load(stage / dataset / f'model_{index}' / 'predictions.npz', allow_pickle=False) as data:
            current = {k: data[k].copy() for k in ('unit_uid', 'labels', 'animal', 'folds', 'regions')}
            if reference is None:
                reference = current
            else:
                for key in current:
                    np.testing.assert_array_equal(current[key], reference[key])
            arrays[(entry['model'], entry['epoch'])] = data['predictions'].copy()
    scores = {(r['metric']['model'], r['metric']['epoch']): r['metric']['balanced_accuracy']
              for r in results if r['metric']['dataset'] == dataset}
    pairs = [('model_size_at_fixed_epoch', (a, epoch), (b, epoch))
             for epoch in EPOCHS for a, b in combinations(MODELS, 2)]
    pairs += [('epoch_within_model', (model, a), (model, b))
              for model in MODELS for a, b in combinations(EPOCHS, 2)]
    differences = []
    for comparison, baseline, candidate in pairs:
        low, high = paired_animal_bootstrap(reference['labels'], reference['animal'], arrays[baseline], arrays[candidate])
        differences.append(dict(dataset=dataset, comparison=comparison, baseline_model=baseline[0],
            baseline_epoch=baseline[1], candidate_model=candidate[0], candidate_epoch=candidate[1],
            balanced_accuracy_difference=scores[candidate] - scores[baseline],
            bootstrap_low=float(low), bootstrap_high=float(high)))
    return differences


def render(folder, results, selections, zoom=False):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    colors = ('#237c91', '#d47b27', '#8454ad')
    markers = ('o', 's', '^')
    names = ('Allen Visual Behavior (VB)', 'Allen Visual Coding (VC)', 'IBL')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': '#283446',
        'axes.labelcolor': '#283446', 'axes.edgecolor': '#b7c1ce', 'xtick.color': '#526174',
        'ytick.color': '#526174', 'svg.fonttype': 'none', 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 6.7), sharey=not zoom)
    fig.subplots_adjust(left=.072, right=.985, bottom=.245, top=.72, wspace=.24 if zoom else .13)
    zoom_limits = dict(zip(DATASETS, ((50, 64), (48, 68), (15, 27))))
    for ax, dataset, title in zip(axes, DATASETS, names):
        rows = [r['metric'] for r in results if r['metric']['dataset'] == dataset]
        for model, color, marker in zip(MODELS, colors, markers):
            selected = sorted((r for r in rows if r['model'] == model), key=lambda r: r['epoch'])
            assert [r['epoch'] for r in selected] == list(EPOCHS)
            ax.fill_between(EPOCHS, [100*r['bootstrap_low'] for r in selected],
                            [100*r['bootstrap_high'] for r in selected], color=color, alpha=.11, linewidth=0)
            ax.plot(EPOCHS, [100*r['balanced_accuracy'] for r in selected], color=color, marker=marker,
                    markersize=7, linewidth=2.4, markeredgecolor='white', markeredgewidth=.7, label=model)
        info = selections[dataset]
        chance = 100 / info['regions']
        if zoom:
            lower, upper = zoom_limits[dataset]
            assert all(lower <= 100*r['bootstrap_low'] <= 100*r['bootstrap_high'] <= upper for r in rows)
            ax.set(ylim=(lower, upper), yticks=list(range(lower, upper+1, 2 if dataset != DATASETS[1] else 4)))
        else:
            ax.axhline(chance, color='#87909a', linestyle=(0, (4, 4)), linewidth=1.1)
            ax.text(21.1, chance+2, f'Chance: {chance:.2f}%', ha='right', fontsize=9, color='#727e8c')
            ax.set(ylim=(0, 100), yticks=[0, 20, 40, 60, 80, 100])
        ax.set(xlim=(3.5, 21.5), xticks=EPOCHS, xlabel='Pretraining epoch')
        ax.set_title(f"{title} · {info['regions']} regions", fontsize=13, fontweight='bold', pad=31)
        subtitle = f"{info['selected_neurons']:,} neurons · {info['animals']} animals"
        if zoom:
            subtitle += f' · chance {chance:.2f}%'
        ax.text(.5, 1.035, subtitle,
                transform=ax.transAxes, ha='center', fontsize=10.5, color='#637083')
        ax.grid(axis='y', color='#e5eaf0', linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    axes[0].set_ylabel('Brain-region decoding · balanced accuracy', labelpad=12)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='center', bbox_to_anchor=(.525, .845), ncol=3,
               frameon=False, fontsize=12, columnspacing=3.2, handlelength=2.8)
    fig.text(.072, .955, 'Brain-region decoding across pretraining', fontsize=23, fontweight='bold')
    fig.text(.072, .904, 'All supported regions in each dataset · separate decoders and region sets · standard pretraining sampling',
             fontsize=12.5, color='#637083')
    fig.text(.072, .151, ('Panel y-axes differ; all confidence bands are shown. ' if zoom else '') +
             'Beryl regions: ≥50 active neurons / ≥5 animals.', fontsize=11.5, fontweight='bold')
    fig.text(.072, .111, 'Same neurons, labels and five animal folds across models and epochs within each panel. '
             'Shading: 95% animal-bootstrap intervals.', fontsize=10, color='#637083')
    fig.text(.072, .075, 'Compare model sizes within each panel: datasets have different classification tasks. '
             'Decoder-held-out animals were included in encoder pretraining.', fontsize=10, color='#637083')
    fig.text(.072, .039, 'Linear decoder: shrinkage LDA. Embedding widths: 256 / 512 / 768. '
             'Matching epochs does not match training compute.', fontsize=10, color='#637083')
    for suffix in ('png', 'svg', 'pdf'):
        stem = 'all_regions_epochs_5_10_20_zoomed' if zoom else 'all_regions_epochs_5_10_20'
        fig.savefig(folder / f'{stem}.{suffix}', dpi=200, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ('store', 'extractions', 'work', 'atlas'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--threads-per-worker', type=int, default=8)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Run decoding inside the existing user-provided allocation')
    if args.workers < 1 or args.threads_per_worker < 1 or args.workers * args.threads_per_worker > int(os.environ['SLURM_CPUS_PER_TASK']):
        raise ValueError('Worker threads exceed the CPU allocation')
    for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        if int(os.environ[variable]) != args.threads_per_worker:
            raise ValueError(f'Wrong thread limit: {variable}')
    import matplotlib
    matplotlib.use('Agg')
    from src.artifacts.brain_region_decoding import beryl_gray_mapping
    from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json
    store = ArtifactStore(args.store)
    args.work.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    def publish(state, **extra):
        value = dict(state=state, job_id=os.environ['SLURM_JOB_ID'], elapsed_seconds=time.monotonic()-started)
        value.update(extra)
        temporary = args.work / '.status.tmp'
        write_json(temporary, value)
        temporary.replace(args.work / 'status.json')
    try:
        publish('validating')
        entries = build_entries(store, args.extractions)
        store.read('analyses', PREVIOUS_IBL)
        mapping = beryl_gray_mapping(args.atlas)
        references, selections, cohorts, coverages = {}, {}, {}, {}
        for dataset in DATASETS:
            rows, _, pooling, _ = read_dataset(store, entries[0], dataset, with_embeddings=False)
            selected, labels, groups, _, _, cohort, coverage = select_cohort(rows, mapping, dataset)
            references[dataset] = dict(rows_identity=digest(rows), pooling_identity=digest(pooling), cohort_identity=digest(cohort))
            selections[dataset] = dict(source_neurons=len(rows), selected_neurons=len(selected), regions=len(set(labels)),
                animals=len(set(groups)), min_neurons=50, min_animals=5,
                excluded_nonpositive_rate=sum(r['firing_rate_hz'] <= 0 for r in rows),
                excluded_non_gray=sum(r['firing_rate_hz'] > 0 and mapping[r['brain_region']] is None for r in rows),
                excluded_low_support=sum(r['neurons'] for r in coverage if not r['included']),
                region_labels=sorted(set(map(str, labels))))
            cohorts[dataset], coverages[dataset] = cohort, coverage
            if dataset == DATASETS[2]:
                prior = json.loads((store.path('analyses', PREVIOUS_IBL) / 'reference.json').read_text())
                if references[dataset] != prior:
                    raise ValueError('IBL all-region cohort differs from the earlier analysis')
        write_json(args.work / 'selection.json', selections)
        recipe = dict(operation='all_supported_regions_three_standard_nuclr_sizes_epochs_v1', epochs=EPOCHS,
            datasets=DATASETS, models=[{k:e[k] for k in ('model','dimension','epoch','collection_id','checkpoint_id','recipe')} for e in entries],
            selection=selections, labels='Beryl gray matter, each dataset independently',
            evaluation='five_animal_stratified_folds_seed42_fixed_within_each_dataset',
            probe='LDA_lsqr_auto_shrinkage_equal_priors_native_embeddings_no_tuning',
            uncertainty='2000_paired_animal_bootstrap_draws_fixed_OOF_predictions_present_classes_per_draw',
            reference=references, previous_ibl_analysis=PREVIOUS_IBL, implementation=implementation_stamp(),
            scripts={name:file_digest(Path(__file__).with_name(name)) for name in
                     ('compare_all_regions_epochs.py','compare_95m_model_sizes.py','compare_e10_visual_regions.py','compare_e10_single_scaled.py')},
            atlas={name:file_digest(args.atlas / name) for name in ('allen_structure_tree.csv','beryl.npy')},
            caveats='Different dataset label sets and class counts; compare models within each panel. '
                    'Encoder pretraining included held-out decoder animals. Native feature widths differ; epochs do not match compute. '
                    '95M uses validated fused BF16 inference; other models use eager BF16. '
                    'Intervals exclude encoder-seed and decoder-refit uncertainty.')
        parents = [dict(kind='collections', id=e['collection_id']) for e in entries]
        parents.append(dict(kind='analyses', id=PREVIOUS_IBL))
        with store.build('analyses', recipe, 'All-region decoding across NuCLR sizes and epochs, separately for VB, VC and IBL', parents) as (stage, aid):
            if stage is not None:
                tasks = []
                for dataset in DATASETS:
                    folder = stage / dataset
                    folder.mkdir()
                    write_json(folder / 'reference.json', references[dataset])
                    write_csv(folder / 'cohort.csv', cohorts[dataset])
                    write_csv(folder / 'region_coverage.csv', coverages[dataset])
                    for i, entry in enumerate(entries):
                        tasks.append((str(store.root), entry, dataset, str(args.atlas), str(folder / 'reference.json'), str(folder / f'model_{i}')))
                publish('decoding', selection=selections, completed=0, total=len(tasks))
                results = []
                with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
                    futures = [pool.submit(evaluate_one, task) for task in tasks]
                    for future in as_completed(futures):
                        results.append(future.result())
                        publish('decoding', completed=len(results), total=len(tasks))
                results.sort(key=lambda r: (DATASETS.index(r['metric']['dataset']), MODELS.index(r['metric']['model']), r['metric']['epoch']))
                assert len(results) == 27
                assert sum(r['previous_ibl_predictions_reproduced'] for r in results) == 3
                publish('summarizing', completed=len(results), total=len(tasks))
                differences = [r for dataset in DATASETS for r in paired_comparisons(stage, entries, dataset, results)]
                write_csv(stage / 'metrics.csv', [r['metric'] for r in results])
                write_csv(stage / 'region_recall.csv', [r for result in results for r in result['recalls']])
                write_csv(stage / 'paired_differences.csv', differences)
                write_json(stage / 'selection.json', selections)
                write_json(stage / 'results.json', results)
                render(stage, results, selections)
                write_json(stage / 'index.json', dict(primary_plot='all_regions_epochs_5_10_20.png',
                    epochs=EPOCHS, models=MODELS, selection=selections, previous_ibl_predictions_reproduced=True,
                    caveats=recipe['caveats']))
        result = dict(analysis_id=aid, directory=str(store.path('analyses', aid)), elapsed_seconds=time.monotonic()-started)
        write_json(args.work / 'completed.json', result)
        publish('complete', **result)
        print('ALL_REGIONS_COMPLETE', json.dumps(result), flush=True)
    except BaseException as error:
        publish('failed', error=f'{type(error).__name__}: {error}')
        raise


if __name__ == '__main__':
    main()
