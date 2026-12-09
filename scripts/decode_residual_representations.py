"""Matched pretrain-to-eval probes of single, residual, concatenated, and joint embeddings."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from itertools import combinations
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time

import numpy as np
from sklearn.metrics import confusion_matrix, recall_score

from scripts.residualize_joint_dataset_embeddings import load_dataset
from scripts.residualize_joint_vc_embeddings import ALPHAS, ridge_path, select_alpha, variance_metrics
from scripts.decode_pretrain_eval_cell_types import make_cohorts
from scripts.decode_pretrain_eval_regions import fit_decoder, bootstrap_draws
from scripts.compare_e10_cell_types import bootstrap_scores
from scripts.compare_vc_embedding_similarity import VARIANTS, write_csv
from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json

REGION_PARENT = 'fa86f77d727ae9375b21f3c793897cd79402e039917cb377b6190a0a2b937f5f'
CELL_PARENT = '5a30cc7de85e6242a3f7753a3d795513ae510ed5f6ac4356bec392f67f9909db'
EPOCHS = (5, 15, 30)
REPRESENTATIONS = ('single', 'residual', 'combined', 'joint')
NAMES = {'single': 'Single-dataset', 'residual': 'Residual only',
         'combined': 'Residual + single', 'joint': 'Joint'}
COLORS = {'single': '#D18A26', 'residual': '#8B60AA', 'combined': '#17877F', 'joint': '#2E65AA'}


def partitions(rows):
    splits = np.array([r['split'] for r in rows])
    groups = np.array([r['subject_uid'] for r in rows])
    if set(splits) != {'pretrain', 'eval'} or any(not g for g in groups):
        raise ValueError('Explicit pretrain/eval partitions and animals required')
    train = splits == 'pretrain'
    if set(groups[train]) & set(groups[~train]):
        raise ValueError('Animal leakage across pretrain and eval')
    if len({r['unit_uid'] for r in rows}) != len(rows):
        raise ValueError('Duplicate neuron')
    return train, groups


def fit_subtraction(train_x, train_y, train_groups):
    """Only pretrain inputs enter map selection or fitting."""
    alpha, losses = select_alpha(train_x, train_y, train_groups, 42)
    _, weights, intercept = next(ridge_path(train_x, train_y, (alpha,)))
    return weights, intercept, alpha, losses


def representations(x, y, weights, intercept):
    residual = y - x @ weights - intercept
    np.testing.assert_allclose(residual + x @ weights + intercept, y, rtol=1e-10, atol=1e-10)
    return dict(single=x, residual=residual, combined=np.concatenate((residual, x), axis=1), joint=y)


def region_cohort(rows, plan, original_cohort, slug):
    """Reuse the previously selected training-supported regions and exact neuron IDs."""
    lookup = {r['unit_uid']: i for i, r in enumerate(rows)}
    source = slug.upper()
    train_ids = [original_cohort[i]['unit_uid'] for i in plan['training'][source]['indices']]
    target = plan['targets'][source]['indices']
    classes = plan['training'][source]['classes']
    test_ids = [original_cohort[i]['unit_uid'] for i in target if plan['labels'][i] in classes]
    selected_ids = train_ids + test_ids
    selected = np.array([lookup[u] for u in selected_ids])
    label_lookup = {r['unit_uid']: plan['labels'][i] for i, r in enumerate(original_cohort)}
    labels = np.array([label_lookup[u] for u in selected_ids])
    train = np.arange(len(selected)) < len(train_ids)
    assert all(rows[i]['split'] == ('pretrain' if t else 'eval') for i, t in zip(selected, train))
    return dict(indices=selected, labels=labels, train=train, classes=classes,
                all_eval_neurons=len(target), unsupported_eval_neurons=len(target)-len(test_ids))


def saved_predict(coef, intercept, classes, x):
    scores = x @ coef.T + intercept
    return classes[(scores[:, 0] > 0).astype(int)] if len(classes) == 2 else classes[np.argmax(scores, axis=1)]


def score_task(features, cohort, rows, folder, task, slug, epoch, source, joint, store):
    folder.mkdir(parents=True)
    indices = cohort['indices']; train = cohort['train']; truth = cohort['labels'][~train]
    animals = np.array([rows[i]['subject_uid'] for i in indices])
    unit_ids = np.array([rows[i]['unit_uid'] for i in indices])
    assert not set(animals[train]) & set(animals[~train])
    write_csv(folder / 'cohort.csv', [dict(unit_uid=u, animal=g, label=l, split='pretrain' if t else 'eval')
              for u, g, l, t in zip(unit_ids, animals, cohort['labels'], train)])
    predictions, scores, draws, metrics = {}, {}, {}, []
    for name, values in features.items():
        x = values[indices]
        model = fit_decoder(x[train], cohort['labels'][train], cohort['classes'])
        pred = model.predict(x[~train])
        np.testing.assert_array_equal(saved_predict(model.coef_, model.intercept_, model.classes_, x[~train]), pred)
        if name in ('single', 'joint'):
            entry = source if name == 'single' else joint
            old = (store.path('analyses', CELL_PARENT) / 'all_regions' / entry['label'] if task == 'cell_type'
                   else store.path('analyses', REGION_PARENT) / entry['label'] / slug.upper() / slug.upper())
            with np.load(old / 'predictions.npz', allow_pickle=False) as prior:
                supported = np.ones(len(prior['labels']), dtype=bool) if task == 'cell_type' else prior['supported']
                for key, actual in (('unit_uid', unit_ids[~train]), ('animal', animals[~train]), ('labels', truth),
                                    ('predictions', pred)):
                    np.testing.assert_array_equal(prior[key][supported], actual)
        predictions[name] = pred
        eval_classes = np.unique(truth)
        recall = recall_score(truth, pred, labels=eval_classes, average=None, zero_division=0)
        scores[name] = float(recall.mean())
        if task == 'region':
            draws[name] = bootstrap_draws(truth, animals[~train], pred)
        part = folder / name; part.mkdir()
        np.savez_compressed(part / 'decoder.npz', classes=model.classes_, coef=model.coef_, intercept=model.intercept_)
        np.savez_compressed(part / 'predictions.npz', unit_uid=unit_ids[~train], animal=animals[~train],
                            labels=truth, predictions=pred, probabilities=model.predict_proba(x[~train]),
                            classes=model.classes_, confusion_counts=confusion_matrix(truth, pred, labels=model.classes_))
        write_csv(part / 'class_recall.csv', [dict(label=c, recall=float(v), neurons=int(np.sum(truth == c)),
                  animals=len(set(animals[~train][truth == c]))) for c, v in zip(eval_classes, recall)])
        metrics.append(dict(task=task, dataset=slug, epoch=epoch, representation=name, dimensions=values.shape[1],
                train_neurons=int(train.sum()), train_animals=len(set(animals[train])),
                eval_neurons=int((~train).sum()), eval_animals=len(set(animals[~train])),
                train_classes=len(model.classes_), eval_classes=len(eval_classes),
                unsupported_eval_neurons=cohort.get('unsupported_eval_neurons', 0),
                balanced_accuracy=scores[name], chance=1 / len(model.classes_)))
    if task == 'cell_type':
        intervals, differences = bootstrap_scores(truth, animals[~train], predictions)
    else:
        intervals = {k: list(map(float, np.quantile(v, [.025, .975]))) for k, v in draws.items()}
        differences = [dict(baseline=a, candidate=b,
            bootstrap_low=float(np.quantile(draws[b]-draws[a], .025)),
            bootstrap_high=float(np.quantile(draws[b]-draws[a], .975))) for a, b in combinations(REPRESENTATIONS, 2)]
        np.savez_compressed(folder / 'bootstrap_draws.npz', **draws)
    for record in metrics:
        record['bootstrap_low'], record['bootstrap_high'] = intervals[record['representation']]
    for record in differences:
        record.update(task=task, dataset=slug, epoch=epoch,
                      balanced_accuracy_difference=scores[record['candidate']]-scores[record['baseline']])
    write_csv(folder / 'metrics.csv', metrics); write_csv(folder / 'paired_differences.csv', differences)
    print(f'{slug.upper()} E{epoch} {task}: ' + ', '.join(f'{k}={100*v:.1f}%' for k, v in scores.items()), flush=True)
    return metrics, differences


def analyze(task):
    root, source, joint, slug, destination = task
    store = ArtifactStore(root)
    dataset = 'allen_visual_behavior' if slug == 'vb' else 'ibl_brain_wide_bench_2026'
    rows, x, pooling, px, _ = load_dataset(store, source, dataset)
    other, y, other_pooling, py, _ = load_dataset(store, joint, dataset)
    assert digest(rows) == digest(other) and digest(pooling) == digest(other_pooling)
    x, y = x.astype(np.float64), y.astype(np.float64)
    assert x.shape == (len(rows), 256) and y.shape == (len(rows), 512)
    train, groups = partitions(rows)
    weights, intercept, alpha, losses = fit_subtraction(x[train], y[train], groups[train])
    features = representations(x, y, weights, intercept)
    folder = Path(destination) / slug / f'E{joint["epoch"]}'; folder.mkdir(parents=True)
    np.savez_compressed(folder / 'subtraction_map.npz', weights=weights, intercept=intercept, alpha=alpha,
                        train_animals=np.unique(groups[train]), eval_animals=np.unique(groups[~train]))
    np.save(folder / 'residual_embeddings.npy', features['residual'].astype(np.float32))
    write_csv(folder / 'mapping_cohort.csv', [dict(unit_uid=r['unit_uid'], animal=r['subject_uid'], split=r['split']) for r in rows])
    write_csv(folder / 'mapping_selection.csv', [dict(alpha=a, validation_mse=float(loss)) for a, loss in zip(ALPHAS, losses)])
    write_json(folder / 'mapping_metrics.json', {split:variance_metrics(y[mask], features['residual'][mask])
               for split, mask in (('pretrain', train), ('eval', ~train))})
    old_region = store.path('analyses', REGION_PARENT)
    plan = json.loads((old_region / 'plan.json').read_text())
    with (old_region / 'cohort.csv').open() as stream:
        old_cohort = list(csv.DictReader(stream))
    cohorts = dict(region=region_cohort(rows, plan, old_cohort, slug))
    if slug == 'vb':
        cell = make_cohorts(rows)['all_regions']
        cohorts['cell_type'] = dict(indices=cell['indices'], labels=cell['labels'],
                                   train=cell['splits'] == 'pretrain', classes=['Sst', 'Vip'])
    metrics, differences = [], []
    for task_name, cohort in cohorts.items():
        m, d = score_task(features, cohort, rows, folder / task_name, task_name, slug, joint['epoch'], source, joint, store)
        metrics.extend(m); differences.extend(d)
    write_json(folder / 'provenance.json', dict(source=source, joint=joint, dataset=dataset,
               reference=dict(rows=digest(rows), pooling=digest(pooling)), source_payloads=px, target_payloads=py,
               baseline_predictions_reproduced=True, mapping_train_neurons=int(train.sum()),
               mapping_eval_neurons=int((~train).sum()), alpha=alpha))
    return metrics, differences


def render(folder, metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'pdf.fonttype':42, 'svg.fonttype':'none'})
    for task, slugs in (('cell_type', ('vb',)), ('region', ('vb', 'ibl'))):
        fig, axes = plt.subplots(1, len(slugs), figsize=(7 if task == 'cell_type' else 12, 5.5), squeeze=False, sharey=True)
        for ax, slug in zip(axes[0], slugs):
            for j, name in enumerate(REPRESENTATIONS):
                data = sorted([r for r in metrics if r['task'] == task and r['dataset'] == slug and r['representation'] == name], key=lambda r:r['epoch'])
                values = np.array([r['balanced_accuracy'] for r in data])*100
                lo = np.array([r['bootstrap_low'] for r in data])*100
                hi = np.array([r['bootstrap_high'] for r in data])*100
                positions = np.arange(3)+(j-1.5)*.19
                label = NAMES[name] if name != 'single' else slug.upper()+'-only'
                ax.bar(positions, values, width=.18, color=COLORS[name], label=label, zorder=3)
                ax.errorbar(positions, values, yerr=[values-lo, hi-values], fmt='none', ecolor='#343C46', capsize=2, lw=.9, zorder=4)
            sample = data[0]
            ax.axhline(100*sample['chance'], color='#888888', linestyle=':', label='Chance')
            title = 'VB SST vs VIP' if task == 'cell_type' else slug.upper()+' brain region'
            ax.set(title=f'{title}\n{sample["eval_neurons"]:,} eval neurons / {sample["eval_animals"]} animals',
                   xticks=np.arange(3), xticklabels=['E5', 'E15', 'E30'], xlabel='Pretraining checkpoint', ylim=(0, 105))
            ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='y', alpha=.2, zorder=0)
            ax.legend(loc='lower left', fontsize=8, ncol=2)
        axes[0,0].set_ylabel('Eval balanced accuracy (%)')
        fig.suptitle('What can we decode from the residual joint structure?', fontsize=14)
        fig.text(.5, .025, 'Subtraction and decoders fit on pretrain animals only. Same fixed eval cohort for all four representations.\n'
                 'Equal-prior shrinkage LDA; 95% paired animal-bootstrap intervals, conditional on fitted models.', ha='center', fontsize=8)
        fig.tight_layout(rect=(0,.085,1,.94))
        for ext in ('png', 'pdf', 'svg'): fig.savefig(folder / f'{task}_comparison.{ext}', dpi=220)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('store', 'collections', 'work'): parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('SLURM_STEP_ID')
    assert 1 <= args.workers <= int(os.environ['SLURM_CPUS_PER_TASK'])
    started = time.monotonic(); store = ArtifactStore(args.store); args.work.mkdir(parents=True, exist_ok=True)
    for parent in (REGION_PARENT, CELL_PARENT): store.read('analyses', parent, verify=True)
    entries = [e for e in json.loads(args.collections.read_text()) if e['epoch'] in EPOCHS]
    for e in entries: e['variant'], e['dimension'] = VARIANTS[e['label'].rsplit('-E',1)[0]]
    assert len(entries) == 9
    recipe = dict(operation='pretrain_eval_residual_four_representations_v1', models=entries,
        region_parent=REGION_PARENT, cell_parent=CELL_PARENT, epochs=EPOCHS,
        mapping='Separate VB-only to joint on all VB pretrain neurons; IBL-only to joint on all IBL pretrain neurons; three pretrain animal folds select ridge alpha by MSE; refit map on all pretrain neurons',
        residual='Apply same frozen map to pretrain and eval; training residuals are in-sample for the unsupervised map; no eval embeddings or labels used in fitting',
        features='Raw single 256D, residual 512D, concatenated [residual,single] 768D, raw joint 512D; no scaling or rate subtraction',
        decoder='LDA lsqr automatic shrinkage, equal class priors, no tuning; same fixed pretrain/eval labels and neurons as prior analyses',
        selection='VB SST/VIP all regions only; VB and IBL region training support >=50 neurons and >=5 animals, Beryl gray matter',
        uncertainty='2000 paired eval-animal bootstraps, seed42; cell type stratified by type; fixed fitted maps and decoders',
        runner_sha256=file_digest(__file__), implementation=implementation_stamp(),
        helpers={name:file_digest(Path(__file__).with_name(name+'.py')) for name in ('residualize_joint_dataset_embeddings','residualize_joint_vc_embeddings','decode_pretrain_eval_cell_types','decode_pretrain_eval_regions','compare_e10_cell_types')},
        caveats=['Combined contains all joint information and the single representation; performance differences can reflect decoder regularization and coordinates.',
                 'Residual signal need not be uniquely biological; nonlinear shared signal and mapping error remain.',
                 'Single encoders have 10.5M parameters; joint has 42M.',
                 'VB cell-type eval has 212 neurons and five animals, including fourteen VIP neurons from two animals.',
                 'Previously inspected eval cohort; exploratory analysis; uncertainty excludes encoder and decoder refitting.'])
    with store.build('analyses', recipe, 'Cell-type and region decoding from four matched representations',
                     [dict(kind='collections',id=e['collection_id']) for e in entries]+[dict(kind='analyses',id=p) for p in (REGION_PARENT,CELL_PARENT)]) as (stage, aid):
        if stage is not None:
            shutil.copyfile(__file__, stage/'runner.py'); metrics, differences, tasks = [], [], []
            for epoch in EPOCHS:
                joint = next(e for e in entries if e['variant']=='Joint 42M' and e['epoch']==epoch)
                for slug, variant in (('vb','VB-only 10.5M'), ('ibl','IBL-only 10.5M')):
                    source = next(e for e in entries if e['variant']==variant and e['epoch']==epoch)
                    tasks.append((str(store.root), source, joint, slug, str(stage)))
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
                for n, future in enumerate(as_completed([pool.submit(analyze,t) for t in tasks]),1):
                    m, d = future.result(); metrics.extend(m); differences.extend(d)
                    write_json(args.work/'status.json', dict(state='running', completed=n, total=6, analysis_id=aid))
            metrics.sort(key=lambda r:(r['task'],r['dataset'],r['epoch'],REPRESENTATIONS.index(r['representation'])))
            write_csv(stage/'metrics.csv', metrics); write_csv(stage/'paired_differences.csv', differences)
            render(stage, metrics)
            write_json(stage/'index.json', dict(decoder_fits=len(metrics), mapping_fits=6, caveats=recipe['caveats'], baseline_predictions_reproduced=True))
    manifest = store.read('analyses', aid, verify=True)
    result = dict(state='completed', analysis_id=aid, files_verified=len(manifest['files']), path=str(store.path('analyses',aid)), elapsed_seconds=time.monotonic()-started)
    for name in ('status.json','completed.json'): write_json(args.work/name,result)
    print(json.dumps(result),flush=True)


if __name__ == '__main__': main()
