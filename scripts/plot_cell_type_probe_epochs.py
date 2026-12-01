"""SST-versus-VIP decoding and VB/VC probe alignment across saved checkpoints."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path

from scripts.plot_variant_centroid_distances import DATASETS
from scripts.plot_visual_region_decoding_epochs import write_csv
from scripts.plot_probe_cosine_epochs import cosine_rows


def cell_type_folds(labels, groups):
    """Stratify at animal level so each test fold contains both cell types."""
    import numpy as np
    from sklearn.model_selection import StratifiedKFold
    subjects = np.unique(groups)
    subject_labels = []
    for subject in subjects:
        values = np.unique(labels[groups == subject])
        if len(values) != 1:
            raise ValueError('Expected one optotagged genotype per animal')
        subject_labels.append(values[0])
    subject_labels = np.array(subject_labels)
    if set(subject_labels) != {'Sst', 'Vip'} or min(sum(subject_labels == label) for label in ('Sst', 'Vip')) < 5:
        raise ValueError('Need at least five animals per cell type')
    folds = []
    for train, test in StratifiedKFold(5, shuffle=True, random_state=42).split(subjects, subject_labels):
        train_indices = np.flatnonzero(np.isin(groups, subjects[train]))
        test_indices = np.flatnonzero(np.isin(groups, subjects[test]))
        if set(groups[train_indices]) & set(groups[test_indices]):
            raise ValueError('Animal leakage')
        if any(set(labels[indices]) != {'Sst', 'Vip'} for indices in (train_indices, test_indices)):
            raise ValueError('A fold lacks a cell type')
        folds.append((train_indices, test_indices))
    return folds


def vip_direction(model):
    """sklearn binary LDA stores class-1 minus class-0: Vip minus Sst."""
    if list(model.classes_) != ['Sst', 'Vip'] or model.coef_.shape[0] != 1:
        raise ValueError('Expected one binary direction pointing toward VIP')
    return model.coef_[0].copy()


def evaluate(task):
    import h5py
    import numpy as np
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.metrics import balanced_accuracy_score, recall_score
    from src.artifacts.embedding_overview import add_coding_labels
    from src.artifacts.store import digest, file_digest, write_json

    root, entry, reference, labels_path, output = task
    root, reference, output = Path(root), Path(reference), Path(output)
    output.mkdir()
    prior = json.loads((reference / entry['label'] / 'provenance.json').read_text())
    with (reference / entry['label'] / 'cohort.csv').open() as stream:
        original = list(csv.DictReader(stream))
    areas = sorted(set.intersection(*[{r['area'] for r in original if r['dataset'] == d} for d in DATASETS]))
    allowed = {r['unit_uid']: r for r in original if r['area'] in areas}
    rows, values = [], []
    for payload in prior['consumed_payloads']:
        folder = root / entry['collection_id'] / payload['shard']
        if file_digest(folder / 'units.json') != payload['metadata_sha256']['units.json']:
            raise ValueError('Changed source metadata')
        metadata = json.loads((folder / 'units.json').read_text())
        with h5py.File(folder / 'embeddings.h5', 'r') as source:
            x = source['unit_mean'][:]
        if hashlib.sha256(x.tobytes()).hexdigest() != payload['unit_mean_sha256']:
            raise ValueError('Changed source embeddings')
        for i, row in enumerate(metadata):
            if row['unit_uid'] in allowed:
                rows.append(row)
                values.append(x[i])
    if len(rows) != len(allowed) or len({r['unit_uid'] for r in rows}) != len(allowed):
        raise ValueError('Missing or duplicate source units')
    rows = add_coding_labels(rows, labels_path)
    with Path(labels_path).open() as stream:
        labels_by_id = {(r['session_id'], r['unit_id']): r for r in csv.DictReader(stream)}
    for row in rows:
        if row['cell_type'] not in ('Sst', 'Vip'):
            continue
        if row['dataset_id'] == DATASETS[0]:
            if row.get('optotagging_cre_positive') != 'True' or row['optotagged_cell_type'] != row['cell_type']:
                raise ValueError('VB label lacks consistent positive optotagging annotation')
        else:
            annotation = labels_by_id[row['session_id'], row['unit_id'].split('/')[-1]]
            if annotation['optotagging_cre_positive'] != 'True' or annotation['optotagging_genotype'] != row['cell_type']:
                raise ValueError('VC label lacks consistent positive optotagging annotation')
    selected = [i for i, row in enumerate(rows) if row['cell_type'] in ('Sst', 'Vip') and row['firing_rate_hz'] > 0]
    x = np.array([values[i] for i in selected], dtype=np.float64)
    rows = [rows[i] for i in selected]
    del values
    variant, epoch = entry['label'].rsplit('-E', 1)
    epoch = int(epoch)
    spaces = ['full', 'content_only'] if variant == 'NuCLR-RD' else ['full']
    if variant == 'NuCLR-RD':
        layout = entry['recipe']['embedding_layout']
        if layout['rate_coordinate'] != 0 or layout['content_coordinates'] != list(range(1, x.shape[1])):
            raise ValueError('Unexpected RD coordinates')
    cohort, coverage, fit_metrics, predictions, arrays, fitted = [], [], [], [], {}, {}
    for dataset in DATASETS:
        indices = np.array([i for i, row in enumerate(rows) if row['dataset_id'] == dataset])
        y = np.array([rows[i]['cell_type'] for i in indices])
        groups = np.array([rows[i]['subject_uid'] for i in indices])
        folds = cell_type_folds(y, groups)
        fold_ids = np.empty(len(y), dtype=int)
        for fold, (_, test) in enumerate(folds):
            fold_ids[test] = fold
        for j, i in enumerate(indices):
            row = rows[i]
            cohort.append(dict(unit_uid=row['unit_uid'], dataset=dataset, animal=row['subject_uid'],
                               area=allowed[row['unit_uid']]['area'], cell_type=row['cell_type'], fold=int(fold_ids[j])))
        for label in ('Sst', 'Vip'):
            coverage.append(dict(dataset=dataset, cell_type=label, neurons=int(sum(y == label)),
                                 animals=len(set(groups[y == label]))))
        features = [(space, x[indices, 1:] if space == 'content_only' else x[indices]) for space in spaces]
        if variant == 'NuCLR' and epoch == 5:
            features.append(('firing_rate_only', np.array([[rows[i]['firing_rate_hz']] for i in indices])))
        for space, features_x in features:
            weights, intercepts, oof = [], [], np.empty(len(y), dtype=y.dtype)
            for train, test in folds:
                model = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto', priors=[.5, .5])
                model.fit(features_x[train], y[train])
                weights.append(vip_direction(model))
                intercepts.append(model.intercept_)
                oof[test] = model.predict(features_x[test])
            weights = np.stack(weights)
            arrays[f'{dataset}_{space}_weights'] = weights
            arrays[f'{dataset}_{space}_intercepts'] = np.stack(intercepts)
            fitted[dataset, space] = weights
            recall = recall_score(y, oof, labels=['Sst', 'Vip'], average=None)
            key = dict(variant=variant, epoch=epoch, dataset=dataset, representation=space)
            metric = dict(**key, neurons=len(y), animals=len(set(groups)),
                          balanced_accuracy=float(balanced_accuracy_score(y, oof)),
                          sst_recall=float(recall[0]), vip_recall=float(recall[1]))
            fit_metrics.append(metric)
            predictions.extend(dict(**key, unit_uid=rows[i]['unit_uid'], animal=groups[j],
                                    cell_type=y[j], fold=int(fold_ids[j]), predicted=oof[j])
                               for j, i in enumerate(indices))
            print(json.dumps(metric), flush=True)
    cosines, fold_pairs = [], []
    for space in spaces:
        vb, vc = [fitted[d, space] for d in DATASETS]
        key = dict(variant=variant, epoch=epoch, representation=space)
        cosines.append(dict(**key, cosine_similarity=float(cosine_rows(vb.mean(axis=0), vc.mean(axis=0)))))
        for left in range(5):
            for right in range(5):
                fold_pairs.append(dict(**key, vb_fold=left, vc_fold=right,
                                       cosine_similarity=float(cosine_rows(vb[left], vc[right]))))
        print(json.dumps(cosines[-1]), flush=True)
    for filename, table in [('cohort.csv', cohort), ('coverage.csv', coverage), ('fit_metrics.csv', fit_metrics),
                             ('predictions.csv', predictions), ('fold_pair_cosines.csv', fold_pairs)]:
        write_csv(output / filename, table)
    np.savez_compressed(output / 'probe_weights.npz', **arrays)
    result = dict(label=entry['label'], metrics=fit_metrics, cosines=cosines, coverage=coverage,
                  cohort_identity=digest(cohort), pooling_identity=prior['pooling_identity'], areas=areas)
    write_json(output / 'index.json', result)
    return result


def plot(folder, results, content=False):
    import matplotlib.pyplot as plt
    suffix = '_content_only' if content else ''
    title = 'NuCLR-RD content coordinates only' if content else 'Full embeddings'
    scores = [row for result in results for row in result['cosines']]
    metrics = [row for result in results for row in result['metrics']]

    def draw(ax, table, metric, factor=1):
        for variant, color, marker in [('NuCLR', '#2769b3', 'o'), ('NuCLR-RD', '#d45a38', 's')]:
            space = 'content_only' if content and variant == 'NuCLR-RD' else 'full'
            selected = sorted([r for r in table if r['variant'] == variant and r['representation'] == space],
                              key=lambda r: r['epoch'])
            ax.plot([r['epoch'] for r in selected], [factor*r[metric] for r in selected],
                    color=color, marker=marker, linewidth=2, label=variant)
        ax.set(xlabel='Epoch', xticks=[5, 10, 15, 20, 25, 30], xlim=(4, 31))
        ax.grid(axis='y', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)

    fig, ax = plt.subplots(figsize=(8.5, 5.5), layout='constrained')
    draw(ax, scores, 'cosine_similarity')
    ax.axhline(0, color='#888888', linewidth=1)
    ax.set(ylim=(-1, 1), ylabel='VB–VC probe-weight cosine similarity',
           title=f'SST → VIP decoding direction across datasets\n{title} · five animal-stratified folds')
    ax.legend(frameon=False, loc='lower right')
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(folder / f'sst_vip_probe_cosine{suffix}.{extension}', dpi=200, facecolor='white')
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True, layout='constrained')
    for ax, dataset, name in zip(axes, DATASETS, ['Allen VB', 'Allen VC']):
        table = [r for r in metrics if r['dataset'] == dataset]
        draw(ax, table, 'balanced_accuracy', 100)
        control = next(r['balanced_accuracy'] for r in table if r['representation'] == 'firing_rate_only')
        ax.axhline(50, color='#777777', linestyle='--', label='Chance')
        ax.axhline(control*100, color='#999999', linestyle=':', label='Firing rate only')
        covered = [r for r in results[0]['coverage'] if r['dataset'] == dataset]
        counts = ' / '.join(f"{r['neurons']} {r['cell_type']} ({r['animals']} animals)" for r in covered)
        ax.set(ylim=(0, 100), title=f'{name}\n{counts}')
        ax.legend(frameon=False, fontsize=9, loc='lower right')
    axes[0].set_ylabel('Animal-held-out balanced accuracy (%)')
    fig.suptitle(f'SST versus VIP decoding · {title}', fontsize=14)
    fig.supxlabel('Exploratory: few VIP neurons; different labeling criteria. Animals held out from probe fitting only.', fontsize=9)
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(folder / f'sst_vip_decoding{suffix}.{extension}', dpi=200, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--extraction', type=Path, required=True)
    parser.add_argument('--reference', required=True)
    parser.add_argument('--coding-labels', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--store', type=Path, default=Path('artifacts'))
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Use the existing CPU allocation')
    if not 1 <= args.workers <= int(os.environ['SLURM_CPUS_PER_TASK']):
        raise ValueError('Invalid CPU count')
    import matplotlib
    matplotlib.use('Agg')
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    store = ArtifactStore(args.store)
    reference = store.read('analyses', args.reference)
    if reference['recipe']['operation'] != 'visual_cortical_area_decoding_trajectories_v1':
        raise ValueError('Wrong reference analysis')
    root = args.extraction.resolve(strict=True)
    if file_digest(root / 'plan.json') != reference['recipe']['extraction_plan_sha256']:
        raise ValueError('Changed extraction plan')
    entries = json.loads((root / 'plan.json').read_text())['collections']
    recipe = dict(operation='sst_vip_probe_cosine_and_decoding_epochs_v1', reference=args.reference,
        coding_labels_sha256=file_digest(args.coding_labels),
        coding_labels_source=json.loads(args.coding_labels.with_name('source.json').read_text()),
        selection='positive_rate_Sst_or_Vip_neurons_in_six_shared_visual_areas_from_reference',
        labels='VB_stored_positive_optotagging; VC_Zen_lolcat_celltype_subset_verified_positive_opto_and_matching_genotype',
        validation='five_animal_stratified_folds_seed42; same_neurons_and_folds_across_models',
        probe='binary_LDA_lsqr_auto_shrinkage_equal_priors; no_tuning; same_raw_coordinates',
        metric='cosine_between_fold_mean_Vip_minus_Sst_weights; out_of_fold_balanced_accuracy',
        representations='full_embeddings_and_RD_content_only', implementation=implementation_stamp(),
        script_sha256=file_digest(__file__), cosine_helper_sha256=file_digest(Path(__file__).with_name('plot_probe_cosine_epochs.py')),
        limitations=['Few VB VIP neurons and VC labeled animals; single-seed exploratory point estimates.',
                    'Label selection criteria differ between datasets; regional composition is not matched within type.',
                    'Animals held out from probe fitting were seen during encoder pretraining.',
                    'Cosine measures direction alignment, not transfer accuracy; no negative class inferred from unlabeled neurons.'])
    with store.build('analyses', recipe, 'SST–VIP probe direction comparison across epochs',
                     [dict(kind='analyses', id=args.reference)]) as (stage, aid):
        if stage is not None:
            tasks = [(str(root), e, str(store.path('analyses', args.reference)), str(args.coding_labels.resolve()),
                      str(stage / e['label'])) for e in entries]
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
                results = list(pool.map(evaluate, tasks))
            for key in ('cohort_identity', 'pooling_identity'):
                if len({r[key] for r in results}) != 1:
                    raise ValueError(f'Mismatched {key}')
            if file_digest(args.coding_labels) != recipe['coding_labels_sha256']:
                raise ValueError('Labels changed while fitting')
            write_csv(stage / 'cosines.csv', [row for result in results for row in result['cosines']])
            write_csv(stage / 'metrics.csv', [row for result in results for row in result['metrics']])
            write_csv(stage / 'coverage.csv', results[0]['coverage'])
            write_json(stage / 'provenance.json', results)
            plot(stage, results)
            plot(stage, results, content=True)
            write_json(stage / 'index.json', dict(primary_plot='sst_vip_probe_cosine.png',
                decoding_plot='sst_vip_decoding.png', secondary_plot='sst_vip_probe_cosine_content_only.png',
                limitations=recipe['limitations']))
    result = dict(analysis_id=aid, directory=str(store.path('analyses', aid)))
    write_json(root / 'sst_vip_analysis.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
