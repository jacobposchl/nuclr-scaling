"""Matched optotagged cell-type decoding across standard NuCLR sizes and epochs."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

from scripts.compare_all_regions_epochs import EPOCHS, MODELS, build_entries
from scripts.compare_e10_cell_types import CONTROL, TYPES, bootstrap_scores, select_cohort
from scripts.compare_e10_visual_regions import REGIONS, read_dataset
from scripts.plot_variant_centroid_distances import DATASETS
from scripts.plot_visual_region_decoding_epochs import write_csv

PREVIOUS = '75df7a8b8e13cbf74facd3673ed32170d9c8304717d2550461c449d087ea933f'
OLD_NAMES = dict(zip(MODELS, ('NuCLR 10M scaled', 'NuCLR 42M scaled', 'NuCLR 95M scaled')))


def get_cohort(rows, atlas, labels_path, all_vis):
    if all_vis:
        from scripts.visual_cortex_cell_types import select_cohort as select_visual
        return select_visual(rows, labels_path)
    from src.artifacts.brain_region_decoding import beryl_gray_mapping
    return select_cohort(rows, beryl_gray_mapping(atlas), labels_path)


def evaluate_one(task):
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score
    from src.artifacts.brain_region_decoding import region_probe
    from src.artifacts.store import ArtifactStore, digest, write_json
    root, entry, dataset, atlas, labels_path, reference, output_path, control, all_vis = task
    store, output = ArtifactStore(root), Path(output_path)
    output.mkdir()
    rows, x, pooling, payloads = read_dataset(store, entry, dataset, with_embeddings=not control)
    if digest(rows) != reference['rows_identity'] or digest(pooling) != reference['pooling_identity']:
        raise ValueError('Neuron metadata or averaging windows differ across checkpoints')
    selected, cohort, labels, groups, folds, assignments = get_cohort(rows, atlas, labels_path, all_vis)
    cell_types = np.unique(labels)
    if digest(cohort) != reference['cohort_identity']:
        raise ValueError('Selected neurons, labels or animal folds differ across checkpoints')
    if control:
        features = np.array([[rows[i]['firing_rate_hz']] for i in selected])
        model, epoch, dimension, key = CONTROL, 0, 1, CONTROL
    else:
        if x.shape[1] != entry['dimension']:
            raise ValueError('Unexpected embedding width')
        features = x[selected].astype(np.float64)
        model, epoch, dimension, key = (entry[k] for k in ('model', 'epoch', 'dimension', 'key'))
    del x
    predicted, fold_ids, stats = region_probe(features, labels, folds)
    np.testing.assert_array_equal(fold_ids, assignments)
    arrays = dict(unit_uid=np.array([r['unit_uid'] for r in cohort]), labels=labels, animal=groups,
                  folds=assignments, predictions=predicted,
                  confusion_counts=confusion_matrix(labels, predicted, labels=cell_types), cell_types=cell_types)
    checked = not all_vis and (control or epoch == 10)
    if checked:
        with np.load(store.path('analyses', PREVIOUS) / dataset / 'predictions.npz', allow_pickle=False) as old:
            for name in ('unit_uid', 'labels', 'animal', 'folds', 'cell_types'):
                np.testing.assert_array_equal(arrays[name], old[name])
            previous_name = CONTROL if control else OLD_NAMES[model]
            index = list(old['model_names']).index(previous_name)
            for name in ('predictions', 'confusion_counts'):
                np.testing.assert_array_equal(arrays[name], old[f'model_{index}_{name}'])
    recall = dict(zip(cell_types, map(float, recall_score(labels, predicted, labels=cell_types, average=None))))
    metric = dict(dataset=dataset, model=model, epoch=epoch, key=key, dimensions=dimension,
        neurons=len(labels), animals=len(set(groups)), balanced_accuracy=float(balanced_accuracy_score(labels, predicted)),
        macro_f1=float(f1_score(labels, predicted, average='macro')), sst_recall=recall['Sst'],
        vip_recall=recall['Vip'], pv_recall=recall.get('Pvalb'), classes=len(cell_types), chance=1/len(cell_types))
    np.savez_compressed(output / 'predictions.npz', **arrays)
    write_csv(output / 'fold_metrics.csv', [dict(dataset=dataset, model=model, epoch=epoch, **r) for r in stats])
    write_json(output / 'consumed_payloads.json', dict(collection_id=entry['collection_id'], payloads=payloads))
    result = dict(metric=metric, previous_predictions_reproduced=checked, cohort_identity=digest(cohort))
    write_json(output / 'index.json', result)
    print('FIT_COMPLETE', json.dumps(metric), flush=True)
    return result


def summarize(stage, dataset, entries, results, all_vis=False):
    import numpy as np
    from src.artifacts.store import write_json
    predictions, reference = {}, None
    for i, key in enumerate([e['key'] for e in entries] + [CONTROL]):
        folder = stage / dataset / (f'model_{i}' if i < len(entries) else 'rate_control')
        with np.load(folder / 'predictions.npz', allow_pickle=False) as data:
            current = {k:data[k].copy() for k in ('unit_uid', 'labels', 'animal', 'folds', 'cell_types')}
            if reference is None:
                reference = current
            else:
                for name in current:
                    np.testing.assert_array_equal(current[name], reference[name])
            predictions[key] = data['predictions'].copy()
    if all_vis:
        from scripts.visual_cortex_cell_types import bootstrap_scores as bootstrap
    else:
        bootstrap = bootstrap_scores
    intervals, differences = bootstrap(reference['labels'], reference['animal'], predictions)
    metrics = [r['metric'] for r in results if r['metric']['dataset'] == dataset]
    scores = {r['key']:r['balanced_accuracy'] for r in metrics}
    for row in metrics:
        row['bootstrap_low'], row['bootstrap_high'] = intervals[row['key']]
    for row in differences:
        row.update(dataset=dataset, balanced_accuracy_difference=scores[row['candidate']] - scores[row['baseline']])
    coverage = [dict(dataset=dataset, cell_type=label, neurons=int(sum(reference['labels'] == label)),
                     animals=len(set(reference['animal'][reference['labels'] == label]))) for label in reference['cell_types']]
    result = dict(dataset=dataset, metrics=metrics, differences=differences, coverage=coverage)
    for name in ('metrics', 'differences', 'coverage'):
        write_csv(stage / dataset / f'{name}.csv', result[name])
    write_json(stage / dataset / 'index.json', result)
    return result


def render(folder, results, all_vis=False):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': '#283446',
        'axes.labelcolor': '#283446', 'axes.edgecolor': '#b7c1ce', 'xtick.color': '#526174',
        'ytick.color': '#526174', 'svg.fonttype': 'none', 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 7.3), sharey=True)
    fig.subplots_adjust(left=.075, right=.98, bottom=.26, top=.71, wspace=.17)
    low = min(*(100*r['chance'] for result in results for r in result['metrics']),
              *(100*r['bootstrap_low'] for result in results for r in result['metrics']))
    high = max(50, *(100*r['bootstrap_high'] for result in results for r in result['metrics']))
    lower, upper = max(0, 5*(int(low // 5)-1)), min(100, 5*(int(high // 5)+2))
    for ax, result, title in zip(axes, results, ('Allen Visual Behavior (VB)', 'Allen Visual Coding (VC)')):
        for model, color, marker in zip(MODELS, ('#237c91', '#d47b27', '#8454ad'), ('o', 's', '^')):
            selected = sorted((r for r in result['metrics'] if r['model'] == model), key=lambda r:r['epoch'])
            assert [r['epoch'] for r in selected] == list(EPOCHS)
            ax.fill_between(EPOCHS, [100*r['bootstrap_low'] for r in selected],
                [100*r['bootstrap_high'] for r in selected], color=color, alpha=.11, linewidth=0)
            ax.plot(EPOCHS, [100*r['balanced_accuracy'] for r in selected], color=color, marker=marker,
                    markersize=7, linewidth=2.4, markeredgecolor='white', markeredgewidth=.7, label=model)
        control = next(r for r in result['metrics'] if r['model'] == CONTROL)
        chance = 100*control['chance']
        chance_label = f'{chance:.1f}'.rstrip('0').rstrip('.')
        ax.axhline(chance, color='#87909a', linestyle=(0, (4, 4)), linewidth=1.1, label=f'Chance: {chance_label}%')
        ax.axhline(100*control['balanced_accuracy'], color='#4c5966', linestyle=':', linewidth=1.6,
                   label=f"Firing rate only: {100*control['balanced_accuracy']:.1f}%")
        ax.set(xlim=(3.5, 21.5), ylim=(lower, upper), xticks=EPOCHS, xlabel='Pretraining epoch')
        if all_vis:
            title += '\n' + ' vs. '.join('PV' if r['cell_type'] == 'Pvalb' else r['cell_type'].upper() for r in result['coverage'])
        ax.set_title(title, fontsize=13.5, fontweight='bold', pad=31)
        counts = ' · '.join(f"{r['neurons']} {'PV' if r['cell_type'] == 'Pvalb' else r['cell_type'].upper()} / {r['animals']} animals" for r in result['coverage'])
        ax.text(.5, 1.035, counts, transform=ax.transAxes, ha='center', fontsize=9.8, color='#637083')
        ax.grid(axis='y', color='#e5eaf0', linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[-2:], labels[-2:], frameon=True, facecolor='white', edgecolor='none',
                  framealpha=.95, loc='lower right', fontsize=9)
    axes[0].set_ylabel('Cell-type decoding · balanced accuracy', labelpad=12)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[:3], labels[:3], loc='center', bbox_to_anchor=(.525, .845), ncol=3,
               frameon=False, fontsize=12, columnspacing=3.2, handlelength=2.8)
    fig.text(.075, .955, 'Cell-type decoding across pretraining', fontsize=23, fontweight='bold')
    subtitle = ('Verified cell types · all raw region names starting with VIS · standard pretraining sampling' if all_vis else
                'Verified optotagged SST vs. VIP · six shared visual regions · standard pretraining sampling')
    fig.text(.075, .904, subtitle,
             fontsize=12, color='#637083')
    caption = ('Different tasks: VB has 2 classes; VC has 3. Compare models within each panel.' if all_vis else
               'Exploratory: VB has only 35 VIP neurons; VC has only 11 labeled animals.')
    fig.text(.075, .165, caption, fontsize=11.5, fontweight='bold')
    fig.text(.075, .126, 'Same neurons and five animal folds across all models and epochs within each panel. '
             'Shading: 95% animal-bootstrap intervals.', fontsize=9.7, color='#637083')
    fig.text(.075, .090, 'Animals resampled within cell type; intervals use fixed predictions. '
             'Region and firing-rate distributions are not matched.', fontsize=9.7, color='#637083')
    fig.text(.075, .054, 'Decoder-held-out animals were included in encoder pretraining. '
             'All models pretrained on VB + VC + IBL; native widths: 256 / 512 / 768.', fontsize=9.7, color='#637083')
    footer = ('Exploratory: limited labeled animals, including only 35 VIP neurons in VB. '
              'Unlabeled / wt neurons excluded; existing verified-label subset retained.' if all_vis else
              'Linear decoder: shrinkage LDA with equal class priors. VISal · VISam · VISl · VISp · VISpm · VISrl. Chance: 50%.')
    fig.text(.075, .020, footer, fontsize=9.7, color='#637083')
    for suffix in ('png', 'pdf', 'svg'):
        stem = 'cell_types_all_vis_epochs_5_10_20' if all_vis else 'cell_types_epochs_5_10_20'
        fig.savefig(folder / f'{stem}.{suffix}', dpi=200, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ('store', 'extractions', 'work', 'atlas', 'coding-labels'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--threads-per-worker', type=int, default=8)
    parser.add_argument('--all-vis-cell-types', action='store_true',
                        help='All raw VIS-prefix regions; VB SST/VIP and VC PV/SST/VIP')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Use the existing CPU allocation, never the login node')
    if args.workers < 1 or args.threads_per_worker < 1 or args.workers*args.threads_per_worker > int(os.environ['SLURM_CPUS_PER_TASK']):
        raise ValueError('Worker threads exceed the allocation')
    for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        if int(os.environ[variable]) != args.threads_per_worker:
            raise ValueError(f'Wrong thread limit: {variable}')
    import matplotlib
    matplotlib.use('Agg')
    from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json
    started = time.monotonic()
    store = ArtifactStore(args.store)
    args.work.mkdir(parents=True, exist_ok=True)
    def publish(state, **extra):
        value = dict(state=state, job_id=os.environ['SLURM_JOB_ID'], elapsed_seconds=time.monotonic()-started)
        value.update(extra)
        write_json(args.work / '.status.tmp', value)
        (args.work / '.status.tmp').replace(args.work / 'status.json')
    try:
        publish('validating')
        previous = store.read('analyses', PREVIOUS)
        labels_hash = file_digest(args.coding_labels)
        if labels_hash != previous['recipe']['coding_labels_sha256']:
            raise ValueError('Cell-type annotations changed')
        entries = build_entries(store, args.extractions)
        references, cohorts, coverage, selections = {}, {}, {}, {}
        for dataset in DATASETS:
            rows, _, pooling, _ = read_dataset(store, entries[0], dataset, with_embeddings=False)
            _, cohort, labels, groups, _, _ = get_cohort(rows, args.atlas, args.coding_labels, args.all_vis_cell_types)
            with (store.path('analyses', PREVIOUS) / dataset / 'cohort.csv').open() as stream:
                old_cohort = [dict(r, fold=int(r['fold'])) for r in csv.DictReader(stream)]
            if args.all_vis_cell_types:
                new_by_id = {r['unit_uid']:r for r in cohort}
                for old in old_cohort:
                    if old['unit_uid'] not in new_by_id or any(old[k] != new_by_id[old['unit_uid']][k] for k in ('animal', 'cell_type')):
                        raise ValueError('Previously labeled neurons were dropped or relabeled')
            elif cohort != old_cohort:
                raise ValueError('Cohort or folds differ from previous cell-type analysis')
            classes = sorted(set(map(str, labels)))
            regions = sorted({r['area'] for r in cohort})
            selections[dataset] = dict(neurons=len(labels), animals=len(set(groups)), classes=classes,
                regions=regions, class_counts={label:int(sum(labels == label)) for label in classes},
                animals_per_class={label:len(set(groups[labels == label])) for label in classes})
            references[dataset] = dict(rows_identity=digest(rows), pooling_identity=digest(pooling), cohort_identity=digest(cohort))
            cohorts[dataset] = cohort
            coverage[dataset] = [dict(dataset=dataset, region=region, cell_type=label,
                neurons=sum(r['area'] == region and r['cell_type'] == label for r in cohort),
                animals=len({r['animal'] for r in cohort if r['area'] == region and r['cell_type'] == label}))
                for region in regions for label in classes]
        recipe = dict(operation=('three_standard_nuclr_sizes_all_vis_cell_types_epochs_v1' if args.all_vis_cell_types else
                                 'three_standard_nuclr_sizes_sst_vip_epochs_v1'), epochs=EPOCHS, datasets=DATASETS,
            models=[{k:e[k] for k in ('model', 'dimension', 'epoch', 'collection_id', 'checkpoint_id', 'recipe')} for e in entries],
            regions=('raw_brain_region_startswith_VIS' if args.all_vis_cell_types else REGIONS),
            selection=('positive_rate_PV_SST_VIP_existing_label_subset_with_matching_positive_optotagging_evidence' if args.all_vis_cell_types else
                       'positive_rate_Sst_or_Vip_with_matching_positive_optotagging_evidence'), selection_counts=selections,
            labels=previous['recipe']['labels'], coding_labels_sha256=labels_hash,
            coding_labels_source=previous['recipe']['coding_labels_source'], reference=references,
            previous_analysis=PREVIOUS, probe='LDA_lsqr_auto_shrinkage_equal_priors_native_embeddings_no_tuning; raw_rate_control',
            validation='five_animal_stratified_folds_seed42_fixed_across_all_models_and_epochs',
            uncertainty='2000_paired_bootstrap_draws_animals_stratified_by_type_seed42_fixed_OOF_predictions',
            implementation=implementation_stamp(),
            scripts={name:file_digest(Path(__file__).with_name(name)) for name in ('compare_cell_types_epochs.py',
                'compare_all_regions_epochs.py', 'compare_e10_cell_types.py', 'compare_e10_visual_regions.py',
                'plot_cell_type_probe_epochs.py', 'compare_95m_model_sizes.py', 'visual_cortex_cell_types.py')},
            atlas={name:file_digest(args.atlas / name) for name in ('allen_structure_tree.csv', 'beryl.npy')},
            limitations=(['Different tasks: VB SST/VIP, VC PV/SST/VIP; compare model sizes within dataset.',
                'Limited labeled samples, including only 35 VB VIP neurons. No cell type inferred for unlabeled/wt neurons.',
                'Existing VC LOLCAT label subset retained and verified against positive optotagging and genotype.',
                'Region and firing-rate composition are not matched across cell types.',
                'Decoder-held-out animals were included in encoder pretraining; intervals exclude encoder-seed and refit uncertainty.',
                'Native embedding widths differ (256/512/768); 95M uses validated fused BF16, others eager BF16.']
                if args.all_vis_cell_types else previous['recipe']['limitations']),
            epoch_comparison_caveat='Epoch matching does not match training compute. Control epoch 0 means epoch-independent.')
        parents = [dict(kind='collections', id=e['collection_id']) for e in entries] + [dict(kind='analyses', id=PREVIOUS)]
        with store.build('analyses', recipe, 'Cell-type decoding across NuCLR sizes and epochs for VB and VC', parents) as (stage, aid):
            if stage is not None:
                tasks = []
                for dataset in DATASETS:
                    folder = stage / dataset
                    folder.mkdir()
                    write_json(folder / 'reference.json', references[dataset])
                    write_csv(folder / 'cohort.csv', cohorts[dataset])
                    write_csv(folder / 'region_coverage.csv', coverage[dataset])
                    for i, entry in enumerate(entries + [entries[0]]):
                        control = i == len(entries)
                        output = folder / ('rate_control' if control else f'model_{i}')
                        tasks.append((str(store.root), entry, dataset, str(args.atlas), str(args.coding_labels),
                                      references[dataset], str(output), control, args.all_vis_cell_types))
                results = []
                publish('decoding', completed=0, total=len(tasks))
                with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
                    futures = [pool.submit(evaluate_one, task) for task in tasks]
                    for future in as_completed(futures):
                        results.append(future.result())
                        publish('decoding', completed=len(results), total=len(tasks))
                assert len(results) == 20
                assert sum(r['previous_predictions_reproduced'] for r in results) == (0 if args.all_vis_cell_types else 8)
                results.sort(key=lambda r:(DATASETS.index(r['metric']['dataset']),
                    (*MODELS, CONTROL).index(r['metric']['model']), r['metric']['epoch']))
                publish('summarizing', completed=len(results), total=len(tasks))
                summarized = [summarize(stage, dataset, entries, results, args.all_vis_cell_types) for dataset in DATASETS]
                if file_digest(args.coding_labels) != labels_hash:
                    raise ValueError('Annotations changed while fitting')
                for name in ('metrics', 'differences', 'coverage'):
                    write_csv(stage / f'{name}.csv', [r for result in summarized for r in result[name]])
                write_json(stage / 'results.json', summarized)
                write_json(stage / 'selection.json', selections)
                render(stage, summarized, args.all_vis_cell_types)
                plot_name = 'cell_types_all_vis_epochs_5_10_20.png' if args.all_vis_cell_types else 'cell_types_epochs_5_10_20.png'
                write_json(stage / 'index.json', dict(primary_plot=plot_name, selection=selections,
                    previous_epoch10_and_rate_control_predictions_reproduced=not args.all_vis_cell_types,
                    previous_cohort_neurons_and_labels_retained=True, epochs=EPOCHS, models=MODELS,
                    limitations=recipe['limitations']))
        result = dict(analysis_id=aid, directory=str(store.path('analyses', aid)), elapsed_seconds=time.monotonic()-started)
        write_json(args.work / 'completed.json', result)
        publish('complete', **result)
        print('CELL_TYPES_COMPLETE', json.dumps(result), flush=True)
    except BaseException as error:
        publish('failed', error=f'{type(error).__name__}: {error}')
        raise


if __name__ == '__main__':
    main()
