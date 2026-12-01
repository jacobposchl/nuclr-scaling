"""Animal-held-out six-region decoding for balanced NuCLR epochs 5, 10, 20, 30."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

from scripts.compare_e10_visual_regions import DATASETS, REGIONS, accuracy_interval, read_dataset, select_cohort
from scripts.plot_visual_region_decoding_epochs import write_csv

EPOCHS = (5, 10, 20, 30)
NAMES = dict(zip(DATASETS, ('Allen Visual Behavior', 'Allen Visual Coding', 'IBL')))
COLORS = dict(zip(DATASETS, ('#3b4cc0', '#b40426', '#13866e')))


def make_cohort(rows, selected, labels, groups, fold_ids):
    return [dict(unit_uid=rows[i]['unit_uid'], dataset=rows[i]['dataset_id'],
                 animal=str(groups[j]), region=str(labels[j]), fold=int(fold_ids[j]),
                 firing_rate_hz=float(rows[i]['firing_rate_hz'])) for j, i in enumerate(selected)]


def evaluate(task):
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score
    from src.artifacts.brain_region_decoding import beryl_gray_mapping, region_probe
    from src.artifacts.store import ArtifactStore, digest, write_json

    store_root, entry, dataset, atlas, expected, output = task
    output = Path(output)
    output.mkdir(parents=True)
    rows, x, pooling, payloads = read_dataset(ArtifactStore(store_root), entry, dataset)
    if x.shape[1] != 256 or 'embedding_layout' in entry['recipe']:
        raise ValueError('Expected standard 256-dimensional NuCLR embeddings')
    if digest(rows) != expected['metadata_identity'] or digest(pooling) != expected['pooling_identity']:
        raise ValueError('Neurons, metadata or averaging windows differ across epochs')
    selected, labels, groups, folds, fold_ids, coverage = select_cohort(rows, beryl_gray_mapping(atlas))
    cohort = make_cohort(rows, selected, labels, groups, fold_ids)
    if digest(cohort) != expected['cohort_identity']:
        raise ValueError('Neuron identities, targets or animal folds changed')
    arrays = dict(unit_uid=np.array([row['unit_uid'] for row in cohort]), labels=labels,
                  animal=groups, folds=fold_ids, regions=np.array(REGIONS))
    features = [('embedding', entry['epoch'], x[selected].astype(np.float64))]
    if entry['epoch'] == 5:
        features.append(('firing_rate_only', 0, np.array([[row['firing_rate_hz']] for row in cohort])))
    metrics, fold_records, recalls = [], [], []
    for representation, epoch, values in features:
        print(f'FIT {dataset} E{epoch} {representation}: {len(labels):,} neurons, {values.shape[1]} dimensions', flush=True)
        predicted, assignments, stats = region_probe(values, labels, folds)
        np.testing.assert_array_equal(assignments, fold_ids)
        if not set(predicted).issubset(set(REGIONS)):
            raise ValueError('Invalid predicted class')
        low, high = accuracy_interval(labels, groups, predicted)
        key = dict(dataset=dataset, epoch=epoch, representation=representation)
        record = dict(**key, neurons=len(labels), animals=len(set(groups)), regions=6, dimensions=values.shape[1],
            balanced_accuracy=float(balanced_accuracy_score(labels, predicted)),
            macro_f1=float(f1_score(labels, predicted, average='macro')),
            bootstrap_low=float(low), bootstrap_high=float(high), chance=1/6)
        metrics.append(record)
        fold_records.extend(dict(**key, **row) for row in stats)
        recalls.extend(dict(**key, region=region, recall=float(value)) for region, value in zip(
            REGIONS, recall_score(labels, predicted, labels=REGIONS, average=None, zero_division=0)))
        arrays[f'{representation}_predictions'] = predicted
        arrays[f'{representation}_confusion_counts'] = confusion_matrix(labels, predicted, labels=REGIONS)
        print('SCORE ' + json.dumps(record), flush=True)
    np.savez_compressed(output / 'predictions.npz', **arrays)
    for name, records in [('metrics', metrics), ('fold_metrics', fold_records), ('region_recall', recalls),
                          ('cohort', cohort), ('region_coverage', coverage)]:
        write_csv(output / f'{name}.csv', records)
    write_json(output / 'consumed_payloads.json', payloads)
    return dict(dataset=dataset, epoch=entry['epoch'], metrics=metrics, fold_metrics=fold_records,
                recalls=recalls, cohort_identity=digest(cohort), pooling_identity=digest(pooling))


def paired_differences(stage):
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score
    from src.artifacts.brain_region_decoding import paired_animal_bootstrap

    results = []
    for dataset in DATASETS:
        with np.load(stage / dataset / 'epoch_5' / 'predictions.npz', allow_pickle=False) as saved:
            reference = {key: saved[key].copy() for key in ('unit_uid', 'labels', 'animal', 'folds')}
            rate = saved['firing_rate_only_predictions'].copy()
            first = saved['embedding_predictions'].copy()
        for epoch in EPOCHS:
            with np.load(stage / dataset / f'epoch_{epoch}' / 'predictions.npz', allow_pickle=False) as saved:
                for key, value in reference.items():
                    np.testing.assert_array_equal(saved[key], value)
                candidate = saved['embedding_predictions'].copy()
            baselines = [('firing_rate_only', rate)]
            if epoch == 30:
                baselines.append(('embedding_epoch_5', first))
            for name, baseline in baselines:
                low, high = paired_animal_bootstrap(reference['labels'], reference['animal'], baseline, candidate)
                results.append(dict(dataset=dataset, baseline=name, candidate=f'embedding_epoch_{epoch}',
                    balanced_accuracy_difference=float(balanced_accuracy_score(reference['labels'], candidate)
                                                       - balanced_accuracy_score(reference['labels'], baseline)),
                    bootstrap_low=float(low), bootstrap_high=float(high)))
    return results


def render(folder, metrics, recalls):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.lines import Line2D
    import numpy as np

    with PdfPages(folder / 'region_decoding_report.pdf') as report:
        fig, axes = plt.subplots(1, 3, figsize=(15, 6), sharey=True)
        fig.subplots_adjust(left=.065, right=.985, bottom=.25, top=.76, wspace=.13)
        for ax, dataset in zip(axes, DATASETS, strict=True):
            rows = sorted([row for row in metrics if row['dataset'] == dataset and row['representation'] == 'embedding'],
                          key=lambda row: row['epoch'])
            rate = next(row for row in metrics if row['dataset'] == dataset and row['representation'] == 'firing_rate_only')
            ax.axhspan(100*rate['bootstrap_low'], 100*rate['bootstrap_high'], color='#9ca3af', alpha=.13)
            ax.axhline(100*rate['balanced_accuracy'], color='#777777', linestyle=':', linewidth=1.8)
            ax.axhline(100/6, color='#555555', linestyle='--', linewidth=1)
            ax.plot(EPOCHS, [100*row['balanced_accuracy'] for row in rows], color=COLORS[dataset], marker='o', linewidth=2.2)
            for row in rows:
                x, y = row['epoch'], 100*row['balanced_accuracy']
                low, high = 100*row['bootstrap_low'], 100*row['bootstrap_high']
                ax.vlines(x, low, high, color=COLORS[dataset], linewidth=1.5)
                ax.hlines([low, high], x-.5, x+.5, color=COLORS[dataset], linewidth=1.5)
                ax.text(x, max(y, high)+2, f'{y:.1f}', ha='center', fontsize=10)
            ax.set(title=f'{NAMES[dataset]}\n{rate["neurons"]:,} neurons · {rate["animals"]} animals',
                   xlabel='Epoch', xticks=EPOCHS, xlim=(3, 32), ylim=(0, 100))
            ax.text(.97, .045, f'Rate only: {100*rate["balanced_accuracy"]:.1f}%',
                    ha='right', transform=ax.transAxes, fontsize=10, color='#666666')
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis='y', color='#e5e7eb')
        axes[0].set_ylabel('Animal-held-out balanced accuracy (%)')
        fig.suptitle('Visual-region decoding across pretraining', fontsize=20, y=.97)
        fig.text(.5, .90, 'Probe-balanced NuCLR · full 256-dimensional embeddings · six shared visual areas',
                 ha='center', fontsize=12, color='#444444')
        handles = [Line2D([], [], color='#333333', marker='o', label='Embeddings'),
                   Line2D([], [], color='#777777', linestyle=':', label='Firing rate only'),
                   Line2D([], [], color='#555555', linestyle='--', label='Chance (16.7%)')]
        fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .13), ncols=3, frameon=False)
        fig.text(.5, .075, 'Five animal folds per dataset, fixed across epochs. 95% animal-bootstrap intervals on fixed held-out predictions.',
                 ha='center', fontsize=9.5, color='#555555')
        fig.text(.5, .035, 'Animal holdout applies to decoder fitting; all animals were seen in encoder pretraining. IBL VISal: 86 neurons from 3 animals.',
                 ha='center', fontsize=9.5, color='#555555')
        for suffix in ('png', 'pdf'):
            fig.savefig(folder / f'region_decoding_epochs.{suffix}', dpi=220, facecolor='white')
        report.savefig(fig, dpi=220, facecolor='white')
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.7), layout='constrained')
        for ax, dataset in zip(axes, DATASETS, strict=True):
            matrix = np.array([[next(row['recall'] for row in recalls if row['dataset'] == dataset
                                   and row['representation'] == 'embedding' and row['epoch'] == epoch
                                   and row['region'] == region) for region in REGIONS] for epoch in EPOCHS])*100
            im = ax.imshow(matrix, vmin=0, vmax=100, cmap='Blues', aspect='auto')
            ax.set(title=NAMES[dataset], xticks=range(6), xticklabels=REGIONS, yticks=range(4),
                   yticklabels=[f'Epoch {epoch}' for epoch in EPOCHS])
            ax.tick_params(axis='x', labelrotation=35)
            for i in range(4):
                for j in range(6):
                    ax.text(j, i, f'{matrix[i,j]:.0f}', ha='center', va='center',
                            color='white' if matrix[i,j] > 55 else 'black', fontsize=10)
        fig.colorbar(im, ax=axes, label='Animal-held-out recall (%)', shrink=.8)
        fig.suptitle('Probe-balanced NuCLR · decoding recall by visual area', fontsize=17)
        for suffix in ('png', 'pdf'):
            fig.savefig(folder / f'region_recall_epochs.{suffix}', dpi=220, facecolor='white')
        report.savefig(fig, dpi=220, facecolor='white')
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--extraction', type=Path, required=True)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--atlas', type=Path, required=True)
    parser.add_argument('--visual-source', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Use an existing allocation, never the login node')
    if not 1 <= args.workers <= int(os.environ['SLURM_CPUS_PER_TASK']):
        raise ValueError('Invalid worker count')
    import matplotlib
    matplotlib.use('Agg')
    from src.artifacts.brain_region_decoding import beryl_gray_mapping
    from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json

    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()

    def status(state, **extra):
        value = dict(state=state, updated_at=datetime.now(timezone.utc).isoformat(),
                     job_id=os.environ['SLURM_JOB_ID'], step_id=os.environ['SLURM_STEP_ID'],
                     elapsed_seconds=time.monotonic()-start, **extra)
        write_json(args.output / 'status.tmp.json', value)
        (args.output / 'status.tmp.json').replace(args.output / 'status.json')
        print(json.dumps(value), flush=True)

    try:
        status('validating')
        store = ArtifactStore(args.store)
        entries = json.loads((args.extraction / 'plan.json').read_text())['collections']
        completed = json.loads((args.extraction / 'completed.json').read_text())['collections']
        if {entry['collection_id'] for entry in entries} != {entry['collection_id'] for entry in completed}:
            raise ValueError('Incomplete collection publication')
        entries = [dict(entry, epoch=int(entry['label'].rsplit('-E', 1)[1])) for entry in entries]
        entries.sort(key=lambda entry: entry['epoch'])
        if [entry['label'] for entry in entries] != [f'NuCLR-probe-balanced-E{epoch}' for epoch in EPOCHS]:
            raise ValueError('Unexpected checkpoint set')
        for entry in entries:
            checkpoint = store.read('checkpoints', entry['checkpoint_id'])
            if checkpoint['recipe']['training']['completed_epochs'] != entry['epoch']:
                raise ValueError('Checkpoint epoch mismatch')
        source = store.read('analyses', args.visual_source)
        if source['recipe']['operation'] != 'probe_balanced_six_visual_regions_umap_epoch_grid_v1':
            raise ValueError('Expected the six-region UMAP source')
        visual_index = json.loads((store.path('analyses', args.visual_source) / 'index.json').read_text())
        store.read('analyses', visual_index['cohort_id'])
        visual_rows = json.loads((store.path('analyses', visual_index['cohort_id']) / 'cohort.json').read_text())
        atlas_hashes = {name: file_digest(args.atlas / name) for name in ('allen_structure_tree.csv', 'beryl.npy')}
        if atlas_hashes != visual_index['selection']['atlas_files']:
            raise ValueError('Atlas mapping differs from the visual-cortex plots')
        mapping = beryl_gray_mapping(args.atlas)
        preflight = {}
        for dataset in DATASETS:
            rows, _, pooling, _ = read_dataset(store, entries[0], dataset, with_embeddings=False)
            selected, labels, groups, folds, fold_ids, coverage = select_cohort(rows, mapping)
            cohort = make_cohort(rows, selected, labels, groups, fold_ids)
            expected_uids = {row['unit_uid'] for row in visual_rows if row['dataset_id'] == dataset and row['firing_rate_hz'] > 0}
            if {row['unit_uid'] for row in cohort} != expected_uids:
                raise ValueError('Decoder cohort differs from the positive-rate visual UMAP cohort')
            preflight[dataset] = dict(neurons=len(cohort), animals=len(set(groups)), regions=coverage,
                zero_rate_excluded=sum(row['dataset_id'] == dataset and row['firing_rate_hz'] == 0 for row in visual_rows),
                every_training_fold_has_all_six_regions=True, cohort_identity=digest(cohort),
                metadata_identity=digest(rows), pooling_identity=digest(pooling))
        write_json(args.output / 'preflight.json', preflight)
        print('PREFLIGHT ' + json.dumps(preflight), flush=True)
        stamp = implementation_stamp()
        recipe = dict(operation='probe_balanced_six_visual_region_decoding_epochs_v1',
            collections=[dict(epoch=entry['epoch'], collection_id=entry['collection_id']) for entry in entries],
            visual_source=args.visual_source, regions=list(REGIONS), cohorts=preflight,
            selection='same positive-rate neurons at all epochs; six shared Beryl visual areas; layers merged',
            features='full raw 256-dimensional neuron-mean embeddings; no UMAP or PCA',
            probe='LDA_lsqr_auto_shrinkage_equal_class_priors; no hyperparameter tuning',
            control='same classifier with one measured raw firing-rate feature in Hz',
            validation='five StratifiedGroupKFold animal folds within each dataset, seed42; fixed across epochs',
            uncertainty='2000 animal-bootstrap draws on fixed OOF predictions; macro recall over present classes per draw',
            atlas_files=atlas_hashes, implementation=stamp,
            script_sha256={name: file_digest(Path(__file__).with_name(name)) for name in
                ('decode_probe_balanced_visual_regions.py', 'compare_e10_visual_regions.py',
                 'plot_visual_region_decoding_epochs.py', 'plot_variant_centroid_distances.py')},
            caveat='Animals held out from decoder fitting only; encoder pretrained on all animals. '
                   'IBL VISal has three animals; some test folds omit it, every training fold contains all six regions. '
                   'Bootstrap conditions on fitted encoders and OOF decoders, without encoder-seed uncertainty.')
        parents = [dict(kind='collections', id=entry['collection_id']) for entry in entries]
        parents.append(dict(kind='analyses', id=args.visual_source))
        with store.build('analyses', recipe, 'Balanced NuCLR: animal-held-out six-region decoding across epochs', parents) as (stage, aid):
            if stage is not None:
                status('decoding', completed_tasks=0, total_tasks=12, workers=args.workers)
                tasks = [(str(args.store), entry, dataset, str(args.atlas), preflight[dataset],
                          str(stage / dataset / f'epoch_{entry["epoch"]}')) for entry in entries for dataset in DATASETS]
                results = []
                with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
                    for future in as_completed([pool.submit(evaluate, task) for task in tasks]):
                        results.append(future.result())
                        status('decoding', completed_tasks=len(results), total_tasks=12, workers=args.workers)
                results.sort(key=lambda item: (DATASETS.index(item['dataset']), item['epoch']))
                metrics = [row for result in results for row in result['metrics']]
                recalls = [row for result in results for row in result['recalls']]
                if len(metrics) != 15 or len(recalls) != 90:
                    raise ValueError('Missing model or baseline evaluations')
                differences = paired_differences(stage)
                write_csv(stage / 'metrics.csv', metrics)
                write_csv(stage / 'fold_metrics.csv', [row for result in results for row in result['fold_metrics']])
                write_csv(stage / 'region_recall.csv', recalls)
                write_csv(stage / 'paired_differences.csv', differences)
                write_json(stage / 'preflight.json', preflight)
                write_json(stage / 'results.json', dict(metrics=metrics, paired_differences=differences))
                status('plotting', completed_tasks=12, total_tasks=12)
                render(stage, metrics, recalls)
                write_json(stage / 'index.json', dict(plots=['region_decoding_epochs.png', 'region_recall_epochs.png'],
                    report='region_decoding_report.pdf', metrics='metrics.csv', regions=list(REGIONS), epochs=list(EPOCHS),
                    neurons=sum(row['neurons'] for row in preflight.values()), caveat=recipe['caveat']))
                if implementation_stamp() != stamp:
                    raise ValueError('Source changed during analysis')
        store.read('analyses', aid)
        result = dict(analysis_id=aid, directory=str(store.path('analyses', aid)),
                      epochs=list(EPOCHS), neurons=sum(row['neurons'] for row in preflight.values()))
        write_json(args.output / 'summary.json', result)
        write_json(args.extraction / 'visual_region_decoding_analysis.json', result)
        status('complete', **result)
    except Exception as error:
        status('failed', error=str(error))
        raise


if __name__ == '__main__':
    main()
