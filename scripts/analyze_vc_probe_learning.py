"""Frozen VB-only E30 encoder: VC probe learning curves across labeled animals.

Run numerical work only in an explicitly authorized Slurm allocation.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import socket
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from scripts.compare_e10_visual_regions import read_dataset
from src.artifacts.store import ArtifactStore, digest, file_digest, write_json
from src.artifacts.tracking import tracked_execution, read_receipt

PARENT = 'dfa23fb819e0a71451eabea3727bd7b19a958333f519ff25b70f3aa421c271e8'
COLLECTION = '769204f4448cdd02886e14c49f412979bfa09d544fe8e351f0614220c7612710'
CHECKPOINT = '9352edc065a379886597a8b7e90cae78547991092a5f0cc358750d73a275a22b'
CLASSES = np.array(['Pvalb', 'Sst', 'Vip'])
LEVELS = ('3', '6', '9', 'all')
PARAMETERS = dict(C=1., solver='newton-cg', tol=1e-4, max_iter=1000)
DATA = None


def csv_write(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare(store, work):
    manifest = store.read('analyses', PARENT, verify=False)
    parent = store.path('analyses', PARENT)
    recipe = manifest['recipe']
    entry = next(e for e in recipe['entries'] if e['epoch'] == 30 and e['variant'] == 'VB-only 10.5M')
    assert entry['collection_id'] == COLLECTION and entry['recipe']['checkpoint_id'] == CHECKPOINT
    assert store.read('checkpoints', CHECKPOINT, verify=False)['recipe']['training']['completed_epochs'] == 30
    for name in ('cohorts/vc_cell_type.npz', 'provenance/'+entry['label']+'.json'):
        assert file_digest(parent / name) == manifest['files'][name]
    rows, x, pooling, consumed = read_dataset(store, entry, 'allen_visual_coding')
    assert dict(rows=digest(rows), pooling=digest(pooling)) == recipe['reference']
    previous = json.loads((parent / 'provenance' / (entry['label']+'.json')).read_text())
    assert consumed == previous['consumed_payloads'], 'Consumed embedding payloads changed'
    with np.load(parent / 'cohorts/vc_cell_type.npz', allow_pickle=False) as z:
        cohort = {k: z[k].copy() for k in z.files}
    ids = cohort['indices']
    np.testing.assert_array_equal([rows[i]['unit_uid'] for i in ids], cohort['unit_uid'])
    np.testing.assert_array_equal([rows[i]['subject_uid'] for i in ids], cohort['animal'])
    np.testing.assert_array_equal(np.unique(cohort['labels']), CLASSES)
    assert len(ids) == 655 and len(set(cohort['animal'])) == 16
    for animal in np.unique(cohort['animal']):
        mask = cohort['animal'] == animal
        assert len(set(cohort['labels'][mask])) == len(set(cohort['folds'][mask])) == 1
    for fold in range(5):
        for mask in (cohort['folds'] == fold, cohort['folds'] != fold):
            np.testing.assert_array_equal(np.unique(cohort['labels'][mask]), CLASSES)
    np.savez_compressed(work/'data.npz', x=x[ids].astype(float), y=cohort['labels'],
                        animals=cohort['animal'], folds=cohort['folds'], unit_uid=cohort['unit_uid'])
    return dict(collection=COLLECTION, checkpoint=CHECKPOINT, epoch=30,
                cohort_sha256=manifest['files']['cohorts/vc_cell_type.npz'], consumed_payloads=consumed,
                reference=recipe['reference'], encoder_exposure=recipe['encoder_exposure'])


def init_worker(path):
    global DATA
    with np.load(path, allow_pickle=False) as z:
        DATA = {k: z[k].copy() for k in z.files}


def fit(indices, weighting):
    d = DATA
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model = LogisticRegression(**PARAMETERS, class_weight='balanced' if weighting == 'balanced' else None)
        model.fit(d['x'][indices], d['y'][indices])
    np.testing.assert_array_equal(model.classes_, CLASSES)
    assert model.n_iter_.max() < PARAMETERS['max_iter']
    return model


def evaluate(y, probabilities, animals):
    pred = CLASSES[probabilities.argmax(1)]
    result = dict(balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                  macro_auc=float(roc_auc_score(y, probabilities, labels=CLASSES, average='macro', multi_class='ovr')))
    animal_recalls = []
    for label in CLASSES:
        mask = y == label
        result[str(label)+'_recall'] = float(np.mean(pred[mask] == label))
        animal_recalls.append(np.mean([np.mean(pred[animals == a] == label) for a in np.unique(animals[mask])]))
    result['animal_balanced_accuracy'] = float(np.mean(animal_recalls))
    return result


def direction_metrics(w, reference):
    # Pairwise differences remove the common-vector freedom of multiclass logits.
    cosines = []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        v, r = w[a]-w[b], reference[a]-reference[b]
        cosines.append(float(v @ r / (np.linalg.norm(v)*np.linalg.norm(r))))
    def basis(weights):
        _, singular, vt = np.linalg.svd(weights-weights.mean(0), full_matrices=False)
        assert np.sum(singular > singular[0]*1e-8) == 2
        return vt[:2].T
    principal_cosines = np.linalg.svd(basis(w).T @ basis(reference), compute_uv=False)
    return dict(pair_direction_cosine=float(np.mean(cosines)),
                worst_pair_cosine=float(min(cosines)), subspace_similarity=float(np.mean(principal_cosines)))


def make_cases(repeats):
    d = DATA
    cases = []
    for fold in range(5):
        pool = {c: np.unique(d['animals'][(d['folds'] != fold) & (d['y'] == c)]) for c in CLASSES}
        assert all(len(a) >= 4 for a in pool.values())
        for repeat in range(repeats):
            rng = np.random.default_rng(73100 + 1000*fold + repeat)
            order = {c: rng.permutation(pool[c]) for c in CLASSES}
            baseline = np.flatnonzero(np.isin(d['animals'], [order[c][0] for c in CLASSES]))
            counts = {c: int(np.sum(d['y'][baseline] == c)) for c in CLASSES}
            previous = set()
            for level in LEVELS:
                selected = np.concatenate([order[c] if level == 'all' else order[c][:int(level)//3] for c in CLASSES])
                assert previous <= set(selected)
                previous = set(selected)
                full_indices = np.flatnonzero(np.isin(d['animals'], selected))
                assert not set(selected) & set(d['animals'][d['folds'] == fold])
                for arm in ('all_neurons', 'neuron_matched'):
                    if arm == 'all_neurons' and level == 'all' and repeat > 0:
                        continue
                    # Three-animal control is identical and reused during aggregation.
                    if arm == 'neuron_matched' and level == '3':
                        continue
                    indices = full_indices
                    if arm == 'neuron_matched':
                        indices = np.sort(np.concatenate([rng.choice(full_indices[d['y'][full_indices] == c], counts[c], replace=False) for c in CLASSES]))
                    for weighting in ('plain', 'balanced'):
                        case = dict(case_id=f'f{fold}-r{repeat:03d}-n{level}-{arm}-{weighting}',
                                    fold=fold, repeat=repeat, level=level, arm=arm, weighting=weighting,
                                    indices=indices.tolist(), selected_animals=selected.tolist(),
                                    matched_counts={str(c): counts[c] for c in CLASSES})
                        cases.append(case)
    return cases


def run_case(case):
    d = DATA
    idx = np.array(case['indices'])
    test = np.flatnonzero(d['folds'] == case['fold'])
    assert not set(d['animals'][idx]) & set(d['animals'][test])
    assert len(idx) == len(set(idx))
    if case['arm'] == 'neuron_matched':
        assert {str(c): int(np.sum(d['y'][idx] == c)) for c in CLASSES} == case['matched_counts']
    model = fit(idx, case['weighting'])
    probability = model.predict_proba(d['x'][test])
    scores = d['x'][test] @ model.coef_.T + model.intercept_
    np.testing.assert_array_equal(CLASSES[scores.argmax(1)], model.predict(d['x'][test]))
    ref = d[f'reference_f{case["fold"]}_{case["weighting"]}']
    record = {k: v for k, v in case.items() if k not in ('indices', 'selected_animals', 'matched_counts')}
    record.update(train_neurons=len(idx), candidate_animals=len(case['selected_animals']),
                  train_animals=len(set(d['animals'][idx])), iterations=int(model.n_iter_.max()),
                  **evaluate(d['y'][test], probability, d['animals'][test]),
                  **direction_metrics(model.coef_, ref))
    for c in CLASSES:
        record['train_'+str(c)] = int(np.sum(d['y'][idx] == c))
    arrays = dict(coef=model.coef_, intercept=model.intercept_, probabilities=probability,
                  test_indices=test, train_indices=idx, classes=CLASSES)
    return record, arrays


def aggregate(records, cases_dir, repeats):
    d = DATA
    lookup = {(r['fold'], r['repeat'], r['level'], r['arm'], r['weighting']): r for r in records}
    outputs, predictions = [], {}
    for arm in ('all_neurons', 'neuron_matched'):
        for weighting in ('plain', 'balanced'):
            for level in LEVELS:
                nreps = 1 if arm == 'all_neurons' and level == 'all' else repeats
                for repeat in range(nreps):
                    prob = np.full((len(d['y']), 3), np.nan)
                    chosen = []
                    for fold in range(5):
                        source_arm = 'all_neurons' if level == '3' else arm
                        row = lookup[(fold, repeat, level, source_arm, weighting)]
                        chosen.append(row)
                        with np.load(cases_dir/(row['case_id']+'.npz')) as z:
                            prob[z['test_indices']] = z['probabilities']
                    assert np.isfinite(prob).all()
                    record = dict(arm=arm, weighting=weighting, level=level, repeat=repeat,
                                  **evaluate(d['y'], prob, d['animals']))
                    for metric in ('train_neurons', 'train_animals', 'candidate_animals',
                                   'pair_direction_cosine', 'worst_pair_cosine', 'subspace_similarity'):
                        record[metric] = float(np.mean([r[metric] for r in chosen]))
                    outputs.append(record)
                    predictions[f'{arm}-{weighting}-{level}-r{repeat:03d}'] = prob
    summary = []
    for arm in ('all_neurons', 'neuron_matched'):
        for weighting in ('plain', 'balanced'):
            for level in LEVELS:
                group = [r for r in outputs if (r['arm'], r['weighting'], r['level']) == (arm, weighting, level)]
                row = dict(arm=arm, weighting=weighting, level=level, repeats=len(group))
                for key in group[0]:
                    if key in ('arm', 'weighting', 'level', 'repeat'):
                        continue
                    a = [r[key] for r in group]
                    for suffix, value in zip(('median', 'q10', 'q90'), np.quantile(a, [.5, .1, .9])):
                        row[key+'_'+suffix] = float(value)
                summary.append(row)
    return outputs, summary, predictions


def render(folder, summary, records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    def save(fig, name):
        for ext in ('png', 'pdf', 'svg'):
            fig.savefig(folder/(name+'.'+ext), dpi=180, facecolor='white')
        plt.close(fig)
    def line(ax, arm, weighting, metric, color, label, scale=1):
        group = sorted([r for r in summary if r['arm'] == arm and r['weighting'] == weighting], key=lambda r: LEVELS.index(r['level']))
        ax.plot(range(4), [scale*r[metric+'_median'] for r in group], 'o-', color=color, label=label)
        ax.fill_between(range(4), [scale*r[metric+'_q10'] for r in group], [scale*r[metric+'_q90'] for r in group], color=color, alpha=.15)
        ax.set_xticks(range(4), ['3', '6', '9', 'All (12–13)'])
        ax.set_xlabel('Candidate probe-training animals per outer fold')
        ax.grid(axis='y', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    for ax, metric, title, scale in zip(axes, ('balanced_accuracy', 'macro_auc', 'animal_balanced_accuracy'),
            ('Balanced accuracy (%)', 'Macro one-versus-rest AUROC', 'Animal-balanced accuracy (%)'), (100, 1, 100)):
        line(ax, 'all_neurons', 'plain', metric, '#D88B25', 'Plain probe', scale)
        line(ax, 'all_neurons', 'balanced', metric, '#2878B5', 'Class-balanced probe', scale)
        ax.set_ylabel(title)
        ax.axhline(.5 if metric == 'macro_auc' else 100/3, ls=':', color='gray')
    axes[0].legend(frameon=False)
    fig.suptitle('VC transfer with the VB-only E30 encoder frozen', fontsize=16)
    fig.text(.5, .02, '655 optotagged neurons / 16 animals; original five animal-held-out folds. Bands: 10–90% across 50 nested training-subset draws, not population CIs.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, .94)); save(fig, '01_vc_learning_curve')
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    for ax, metric, title in zip(axes, ('balanced_accuracy', 'macro_auc', 'train_neurons'),
                               ('Balanced accuracy (%)', 'Macro one-versus-rest AUROC', 'Mean training neurons per fold')):
        for arm, color, label in (('all_neurons', '#D88B25', 'All neurons'), ('neuron_matched', '#15958B', 'Neuron count matched to 3 animals')):
            line(ax, arm, 'plain', metric, color, label, 100 if metric == 'balanced_accuracy' else 1)
        ax.set_ylabel(title)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle('More animal diversity at a fixed per-class neuron budget', fontsize=16)
    fig.text(.5, .02, 'Within each repeat/fold, control samples the same number of neurons per class at every level; candidate animals may exceed animals represented in the sample.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, .94)); save(fig, '02_neuron_count_control')
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    for ax, metric, title in zip(axes, ('pair_direction_cosine', 'subspace_similarity', 'train_animals'),
                               ('Mean pairwise-direction cosine to full probe', 'Mean cosine of readout-subspace angles', 'Mean animals represented in training neurons')):
        for arm, color, label in (('all_neurons', '#D88B25', 'All neurons'), ('neuron_matched', '#15958B', 'Neuron count matched')):
            line(ax, arm, 'plain', metric, color, label)
        ax.set_ylabel(title)
    axes[0].legend(frameon=False)
    fig.suptitle('How training samples change the selected readout', fontsize=16)
    fig.text(.5, .02, 'Reference is the same-fold full-data probe; similarity is descriptive and does not establish that the reference direction is optimal.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, .94)); save(fig, '03_readout_stability')
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    for ax, label in zip(axes, CLASSES):
        line(ax, 'all_neurons', 'plain', str(label)+'_recall', '#D88B25', 'Plain', 100)
        line(ax, 'all_neurons', 'balanced', str(label)+'_recall', '#2878B5', 'Class-balanced', 100)
        ax.set(title=str(label), ylabel='Held-out recall (%)', ylim=(0, 100))
    axes[0].legend(frameon=False)
    fig.suptitle('VC transfer: class-specific decoding', fontsize=16)
    fig.text(.5, .02, 'Pvalb: 167 neurons / 5 animals; SST: 293 / 6; VIP: 195 / 5. Same evaluation neurons at every training-set size.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, .94)); save(fig, '04_class_recall')


def run(args):
    args.work.mkdir(parents=True, exist_ok=True)
    store = ArtifactStore(ROOT/'artifacts')
    status = dict(computation='preparing', wandb='pending', started_at=datetime.now(timezone.utc).isoformat())
    write_json(args.work/'status.json', status)
    provenance = prepare(store, args.work)
    init_worker(args.work/'data.npz')
    cases = make_cases(args.repeats)
    recipe = dict(operation='vc_frozen_vb_probe_animal_learning_v1', parent=PARENT, collection=COLLECTION,
                  checkpoint=CHECKPOINT, epoch=30, classifier=PARAMETERS, preprocessing='none',
                  outer_evaluation='Reuse original five animal-held-out folds; pool OOF predictions across folds for each draw',
                  classes=CLASSES.tolist(), levels=list(LEVELS), repetitions=args.repeats, seed=73100,
                  subsets='Nested within repeat/fold, stratified by class; minimum one animal per class',
                  neuron_control='Uniform without replacement within each class from nested candidate animals; counts fixed to three-animal baseline per repeat/fold',
                  weighting=['plain', 'balanced'], tuning='No threshold, regularization, checkpoint, or feature selection using VC evaluation',
                  checkpoint_choice='Final epoch 30, fixed before this learning curve; prior cohort is exploratory, previously inspected',
                  uncertainty='10th–90th percentile across subset draws, not confidence intervals; original test folds fixed',
                  source_sha256=file_digest(__file__), reader_sha256=file_digest(ROOT/'scripts/compare_e10_visual_regions.py'),
                  inputs=provenance)
    write_json(args.work/'recipe.json', recipe)
    write_json(args.work/'case_plan.json', cases)
    cache = args.work/'cases'; cache.mkdir(exist_ok=True)
    identity = store.identity('analyses', recipe)
    marker = cache/'recipe_id.txt'
    if marker.exists():
        assert marker.read_text().strip() == identity
    marker.write_text(identity+'\n')
    status.update(computation='running', expected_fits=len(cases), artifact_id=identity)
    write_json(args.work/'status.json', status)
    with tracked_execution(store, 'vc_probe_learning', recipe, name='Frozen VB-only encoder: VC probe animal learning curve') as tracking:
        for fold in range(5):
            for weighting in ('plain', 'balanced'):
                model = fit(np.flatnonzero(DATA['folds'] != fold), weighting)
                DATA[f'reference_f{fold}_{weighting}'] = model.coef_
        np.savez_compressed(args.work/'data.npz', **DATA)
        with store.build('analyses', recipe, 'VC transfer: frozen VB encoder and probe training-animal count',
                         parents=[dict(kind='analyses', id=PARENT), dict(kind='collections', id=COLLECTION)]) as (stage, aid):
            if stage is not None:
                records, pending = [], []
                for case in cases:
                    p = cache/(case['case_id']+'.json')
                    if p.exists() and (cache/(case['case_id']+'.npz')).exists():
                        records.append(json.loads(p.read_text()))
                    else:
                        pending.append(case)
                with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn'),
                                         initializer=init_worker, initargs=(str(args.work/'data.npz'),)) as pool:
                    futures = [pool.submit(run_case, c) for c in pending]
                    for future in as_completed(futures):
                        record, arrays = future.result()
                        np.savez_compressed(cache/(record['case_id']+'.npz'), **arrays)
                        write_json(cache/(record['case_id']+'.json'), record)
                        records.append(record)
                        if len(records) % 50 == 0 or len(records) == len(cases):
                            print('FIT_PROGRESS', len(records), '/', len(cases), flush=True)
                            write_json(args.work/'progress.json', dict(completed=len(records), expected=len(cases)))
                records.sort(key=lambda r: r['case_id'])
                pooled, summary, predictions = aggregate(records, cache, args.repeats)
                for row in records:
                    if row['level'] == 'all' and row['arm'] == 'all_neurons':
                        np.testing.assert_allclose(row['pair_direction_cosine'], 1., atol=1e-10)
                csv_write(stage/'fold_metrics.csv', records)
                csv_write(stage/'pooled_metrics.csv', pooled)
                csv_write(stage/'summary.csv', summary)
                write_json(stage/'summary.json', summary)
                write_json(stage/'case_plan.json', cases)
                write_json(stage/'inputs.json', provenance)
                np.savez_compressed(stage/'pooled_predictions.npz', **predictions)
                shutil.copy2(args.work/'data.npz', stage/'labeled_embeddings.npz')
                models = stage/'models'; models.mkdir()
                for case in cases:
                    shutil.copy2(cache/(case['case_id']+'.npz'), models/(case['case_id']+'.npz'))
                render(stage, summary, records)
                write_json(stage/'validation.json', dict(consumed_embeddings_match_original=True,
                    neuron_identity_and_labels_matched=True, animal_disjoint_folds=True,
                    all_classes_present_every_fit=True, neuron_control_counts_match=True,
                    subsets_nested=True, all_fits_converged=True, full_probe_reproduced=True,
                    sampling_fits=len(cases), reference_fits=10, encoder_changed=False,
                    tuning_on_evaluation=False, source_cohort_previously_inspected=True))
                write_json(stage/'execution.json', dict(started_at=status['started_at'], host=socket.gethostname(),
                    command=sys.argv, resources={k: os.environ.get(k) for k in ('SLURM_JOB_ID', 'SLURM_STEP_ID', 'SLURM_CPUS_PER_TASK')}))
                shutil.copy2(__file__, stage/'runner.py')
                for name in ('launch.sh', 'authorization.json', 'git_status_before.txt', 'protocol.json'):
                    if (args.work/name).exists():
                        shutil.copy2(args.work/name, stage/name)
                print('COMPUTATION_COMPLETE', aid, flush=True)
        store.read('analyses', aid, verify=True)
        receipt = read_receipt(store, 'analyses', aid) or {}
        status.update(computation='completed', wandb=receipt.get('state', 'pending'),
                      remote_payload_complete=receipt.get('remote_payload_complete', False),
                      output=str(store.path('analyses', aid)), run_url=tracking.url if tracking else None)
        if tracking is not None:
            import wandb
            tracking.log({p.stem: wandb.Image(str(p)) for p in store.path('analyses', aid).glob('*.png')})
    status['finished_at'] = datetime.now(timezone.utc).isoformat()
    write_json(args.work/'status.json', status)
    print(json.dumps(status), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--repeats', type=int, default=50)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        parser.error('Use an explicitly authorized Slurm compute step')
    try:
        run(args)
    except BaseException as exc:
        args.work.mkdir(parents=True, exist_ok=True)
        write_json(args.work/'failure.json', dict(error=type(exc).__name__+': '+str(exc), time=datetime.now(timezone.utc).isoformat()))
        raise
