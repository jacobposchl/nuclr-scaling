"""Animal-held-out decoding of all supported IBL Beryl regions for four NuCLR models."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

from scripts.compare_e10_visual_regions import accuracy_interval, read_dataset
from scripts.nuclr_four_variant_entries import MODELS, build_entries
from scripts.plot_visual_region_decoding_epochs import write_csv

DATASET = 'ibl_brain_wide_bench_2026'


def select_cohort(rows, mapping):
    import numpy as np
    from src.artifacts.brain_region_decoding import animal_folds, region_cohorts
    cohorts, coverage = region_cohorts(rows, mapping, min_neurons=50, min_animals=5)
    selected = cohorts[DATASET]
    labels = np.array([mapping[rows[i]['brain_region']] for i in selected])
    groups = np.array([rows[i]['subject_uid'] for i in selected])
    folds = animal_folds(labels, groups)
    assignments = np.full(len(selected), -1, dtype=int)
    for fold, (_, test) in enumerate(folds):
        assignments[test] = fold
    assert (assignments >= 0).all()
    cohort = [dict(unit_uid=rows[i]['unit_uid'], dataset=DATASET, animal=str(groups[j]),
                   region=str(labels[j]), fold=int(assignments[j]), firing_rate_hz=rows[i]['firing_rate_hz'])
              for j, i in enumerate(selected)]
    return selected, labels, groups, folds, assignments, cohort, coverage


def evaluate_one(task):
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score
    from src.artifacts.brain_region_decoding import beryl_gray_mapping, region_probe
    from src.artifacts.store import ArtifactStore, digest, write_json
    root, entry, atlas, reference_path, output_path = task
    store, output = ArtifactStore(root), Path(output_path)
    output.mkdir()
    reference = json.loads(Path(reference_path).read_text())
    rows, x, pooling, payloads = read_dataset(store, entry, DATASET)
    if digest(rows) != reference['rows_identity'] or digest(pooling) != reference['pooling_identity']:
        raise ValueError('Models differ in exact neuron metadata or averaging windows')
    if x.shape[1] != entry['dimension']:
        raise ValueError('Unexpected embedding width')
    selected, labels, groups, folds, assignments, cohort, _ = select_cohort(rows, beryl_gray_mapping(atlas))
    if digest(cohort) != reference['cohort_identity']:
        raise ValueError('Models differ in selected neurons, classes or animal folds')
    print(f"FIT {entry['model']}: {len(labels)} neurons, {len(set(labels))} regions, {len(set(groups))} animals", flush=True)
    started = time.monotonic()
    predictions, actual_folds, fold_stats = region_probe(x[selected].astype(np.float64), labels, folds)
    np.testing.assert_array_equal(actual_folds, assignments)
    low, high = accuracy_interval(labels, groups, predictions)
    regions = np.unique(labels)
    metric = dict(model=entry['model'], dataset=DATASET, epoch=10, dimensions=x.shape[1],
                  neurons=len(labels), animals=len(set(groups)), regions=len(regions),
                  balanced_accuracy=float(balanced_accuracy_score(labels, predictions)),
                  macro_f1=float(f1_score(labels, predictions, average='macro')),
                  bootstrap_low=float(low), bootstrap_high=float(high), chance=1/len(regions),
                  fit_seconds=time.monotonic()-started)
    recalls = [dict(model=entry['model'], region=str(region), recall=float(score),
                    neurons=int(sum(labels == region)), animals=len(set(groups[labels == region])))
               for region, score in zip(regions, recall_score(labels, predictions, labels=regions, average=None, zero_division=0))]
    np.savez_compressed(output/'predictions.npz', unit_uid=np.array([r['unit_uid'] for r in cohort]),
                        labels=labels, animal=groups, folds=assignments, regions=regions, predictions=predictions,
                        confusion_counts=confusion_matrix(labels, predictions, labels=regions))
    write_json(output/'consumed_payloads.json', dict(collection_id=entry['collection_id'], consumed_payloads=payloads))
    write_csv(output/'fold_metrics.csv', fold_stats)
    result = dict(metric=metric, recalls=recalls, cohort_identity=digest(cohort), pooling_identity=digest(pooling))
    write_json(output/'index.json', result)
    print('MODEL_COMPLETE', json.dumps(metric), flush=True)
    return result


def render(folder, results):
    import matplotlib.pyplot as plt
    import numpy as np
    rows = [r['metric'] for r in results]
    colors = ['#98a5b4', '#3476b5', '#d07830', '#c43c47']
    ticks = ['10M\nIBL only', '10M\nVB + VC + IBL', '42M wide\nVB + VC + IBL', '95M wide\nVB + VC + IBL']
    fig, ax = plt.subplots(figsize=(9, 6.5))
    fig.subplots_adjust(left=.11, right=.98, bottom=.29, top=.79)
    scores = [100*r['balanced_accuracy'] for r in rows]
    ax.bar(range(4), scores, color=colors, width=.65)
    for i, row in enumerate(rows):
        low, high = row['bootstrap_low']*100, row['bootstrap_high']*100
        ax.vlines(i, low, high, color='#222222', linewidth=1.3)
        ax.hlines([low, high], i-.07, i+.07, color='#222222', linewidth=1.3)
        ax.text(i, high+1.7, f'{scores[i]:.1f}%', ha='center', fontsize=12)
    ax.axhline(rows[0]['chance']*100, color='#777777', linestyle='--', linewidth=1)
    ax.set(xticks=range(4), xticklabels=ticks, ylim=(0, 100), ylabel='Held-out-animal balanced accuracy (%)')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=.18)
    ax.set_axisbelow(True)
    fig.suptitle(f"IBL: decoding all {rows[0]['regions']} supported brain regions\n"
                 f"Epoch 10 · {rows[0]['neurons']:,} neurons · {rows[0]['animals']} animals", fontsize=16, y=.96)
    fig.text(.5, .075,
             'Beryl gray-matter regions with ≥50 active neurons from ≥5 animals. Same neurons and five animal folds for all models.\n'
             f"Dashed line: {rows[0]['chance']*100:.1f}% chance. Whiskers: 95% animal-bootstrap intervals. Standard pretraining sampling.\n"
             'Native embedding dimensions differ; matched epochs do not match compute or learning-rate schedules.\n'
             'Animal holdout applies to decoder fitting; encoders saw these animals.',
             ha='center', fontsize=8, linespacing=1.55)
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(folder/f'ibl_all_regions.{extension}', dpi=220, facecolor='white')
    plt.close(fig)
    regions = [r['region'] for r in results[0]['recalls']]
    matrix = np.array([[r['recall'] for r in result['recalls']] for result in results])*100
    fig, ax = plt.subplots(figsize=(max(12, len(regions)*.32), 4.6), layout='constrained')
    im = ax.imshow(matrix, vmin=0, vmax=100, cmap='Blues', aspect='auto')
    ax.set(xticks=range(len(regions)), xticklabels=regions, yticks=range(4),
           yticklabels=['10M IBL only', '10M scaled', '42M wide scaled', '95M wide scaled'])
    ax.tick_params(axis='x', labelrotation=90, labelsize=8)
    fig.colorbar(im, ax=ax, label='Held-out recall (%)', shrink=.8)
    ax.set_title('IBL E10 decoding by region · identical neurons and animal folds')
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(folder/f'ibl_region_recall.{extension}', dpi=200, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('store', 'extractions', 'work', 'atlas'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Use the explicitly provided CPU allocation')
    if not 1 <= args.workers <= int(os.environ['SLURM_CPUS_PER_TASK']):
        raise ValueError('Invalid worker count')
    import matplotlib
    matplotlib.use('Agg')
    import numpy as np
    from src.artifacts.brain_region_decoding import beryl_gray_mapping, paired_animal_bootstrap
    from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json
    store = ArtifactStore(args.store)
    args.work.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    def publish(state, **extra):
        value = dict(state=state, job_id=os.environ['SLURM_JOB_ID'], elapsed_seconds=time.monotonic()-started, **extra)
        temp = args.work/'.status.tmp'
        write_json(temp, value)
        temp.replace(args.work/'status.json')
    try:
        publish('validating')
        entries = build_entries(store, args.extractions, [DATASET])[DATASET]
        rows, _, pooling, _ = read_dataset(store, entries[0], DATASET, with_embeddings=False)
        mapping = beryl_gray_mapping(args.atlas)
        selected, labels, groups, _, _, cohort, coverage = select_cohort(rows, mapping)
        reference = dict(rows_identity=digest(rows), pooling_identity=digest(pooling), cohort_identity=digest(cohort))
        selection = dict(source_neurons=len(rows), selected_neurons=len(selected), regions=len(set(labels)),
                         animals=len(set(groups)), min_neurons=50, min_animals=5,
                         excluded_nonpositive_rate=sum(r['firing_rate_hz'] <= 0 for r in rows),
                         excluded_non_gray=sum(r['firing_rate_hz'] > 0 and mapping[r['brain_region']] is None for r in rows),
                         excluded_low_support=sum(r['neurons'] for r in coverage if not r['included']))
        write_json(args.work/'selection.json', selection)
        write_csv(args.work/'region_coverage.csv', coverage)
        recipe = dict(operation='ibl_all_supported_regions_four_nuclr_e10_v1', dataset=DATASET,
            models=[{k:e[k] for k in ('model','dimension','epoch','collection_id','checkpoint_id','recipe')} for e in entries],
            selection=selection, labels='Beryl gray matter', evaluation='five_animal_stratified_folds_seed42',
            probe='LDA_lsqr_auto_shrinkage_equal_priors_native_embeddings_no_tuning',
            uncertainty='2000_paired_animal_bootstrap_draws_fixed_OOF_predictions',
            reference=reference, implementation=implementation_stamp(),
            scripts={name:file_digest(Path(__file__).with_name(name)) for name in
                     ('compare_ibl_all_regions.py','nuclr_four_variant_entries.py','compare_e10_visual_regions.py')},
            atlas={name:file_digest(args.atlas/name) for name in ('allen_structure_tree.csv','beryl.npy')},
            caveats='Encoder pretraining included held-out decoder animals. Native feature widths, training compute and LR schedules differ. '
                    '95M uses validated fused BF16 inference; other models use eager BF16. No between-encoder-seed uncertainty.')
        parents = [dict(kind='collections', id=e['collection_id']) for e in entries]
        with store.build('analyses', recipe, 'IBL all-region decoding: four NuCLR variants at E10', parents) as (stage, aid):
            if stage is not None:
                write_json(stage/'reference.json', reference)
                write_json(stage/'selection.json', selection)
                write_csv(stage/'cohort.csv', cohort)
                write_csv(stage/'region_coverage.csv', coverage)
                publish('decoding', **selection)
                tasks = [(str(store.root), entry, str(args.atlas), str(stage/'reference.json'), str(stage/f'model_{i}'))
                         for i, entry in enumerate(entries)]
                with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
                    results = list(pool.map(evaluate_one, tasks))
                predictions = []
                for i in range(len(entries)):
                    with np.load(stage/f'model_{i}'/'predictions.npz', allow_pickle=False) as data:
                        predictions.append(data['predictions'].copy())
                differences = []
                for i,j in combinations(range(len(entries)),2):
                    low,high = paired_animal_bootstrap(labels,groups,predictions[i],predictions[j])
                    differences.append(dict(baseline=MODELS[i],candidate=MODELS[j],
                        balanced_accuracy_difference=results[j]['metric']['balanced_accuracy']-results[i]['metric']['balanced_accuracy'],
                        bootstrap_low=float(low),bootstrap_high=float(high)))
                write_csv(stage/'metrics.csv',[r['metric'] for r in results])
                write_csv(stage/'region_recall.csv',[r for result in results for r in result['recalls']])
                write_csv(stage/'paired_differences.csv',differences)
                write_json(stage/'results.json',results)
                render(stage,results)
                write_json(stage/'index.json',dict(primary_plot='ibl_all_regions.png',region_plot='ibl_region_recall.png',
                           selection=selection,reference=reference,caveats=recipe['caveats']))
        result = dict(analysis_id=aid,directory=str(store.path('analyses',aid)),elapsed_seconds=time.monotonic()-started)
        write_json(args.work/'completed.json',result)
        publish('complete',analysis_id=aid,directory=result['directory'])
        print('IBL_COMPARISON_COMPLETE',json.dumps(result),flush=True)
    except BaseException as error:
        publish('failed',error=f'{type(error).__name__}: {error}')
        raise


if __name__ == '__main__':
    main()
