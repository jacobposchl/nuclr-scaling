"""Matched Newton logistic and LDA probes, including frozen early readouts."""

import csv
import json
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from .brain_region_decoding import paired_animal_bootstrap
from .collections import load_unit_means
from .region_probe_directions import fit_region_readout
from .store import ArtifactStore, digest, file_digest, implementation_stamp, write_json
from .vb_pretrain_epoch_decoding import write_table
from .vc_region_decoding import verify_pooling


def fit_logistic(x, y):
    model = LogisticRegression(solver='newton-cg', C=1.0, class_weight='balanced',
                               tol=1e-6, max_iter=500, random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(np.asarray(x, dtype=float), y)
    if not np.isfinite(model.coef_).all() or not np.isfinite(model.intercept_).all():
        raise ValueError('Nonfinite fitted coefficients')
    return model


def load_checkpoint(store_root, entry, identity):
    x, rows = load_unit_means(ArtifactStore(store_root), [entry['collection_id']], max_rows=100000)
    for row in rows:
        row.pop('collection_id')
    if digest(rows) != identity:
        raise ValueError('Checkpoint neuron identities/order/metadata changed')
    return x


def fit_anchor(store_root, entry, identity, tasks):
    values = load_checkpoint(store_root, entry, identity)
    anchors = {}
    for task in tasks:
        name, train, labels = task['name'], task['train'], task['train_labels']
        print(f"ANCHOR E{entry['epoch']} {name}: fitting", flush=True)
        anchors[name,'logreg',entry['epoch']] = fit_logistic(values[train], labels)
        anchors[name,'lda',entry['epoch']] = fit_region_readout(values[train].astype(float), labels, np.unique(labels))
        print(f"ANCHOR E{entry['epoch']} {name}: complete", flush=True)
    return anchors


def evaluate_checkpoint(store_root, entry, identity, tasks, anchors):
    started = time.monotonic()
    epoch = entry['epoch']
    x = load_checkpoint(store_root, entry, identity)
    records, convergence, weights = [], [], {}
    for task in tasks:
        name, train, test = task['name'], task['train'], task['test']
        y, truth = task['train_labels'], task['test_labels']
        model = fit_logistic(x[train], y)
        weights[name] = dict(coef=model.coef_, intercept=model.intercept_, classes=model.classes_)
        convergence.append(dict(epoch=epoch, task=name, fold='all_pretrain', iterations=int(model.n_iter_.max())))
        oof = np.empty(len(train), dtype=y.dtype)
        for fold in range(5):
            fit, held = np.flatnonzero(task['folds'] != fold), np.flatnonzero(task['folds'] == fold)
            if set(task['train_animals'][fit]) & set(task['train_animals'][held]):
                raise ValueError('Cross-validation animal leakage')
            fitted = fit_logistic(x[train[fit]], y[fit])
            oof[held] = fitted.predict(x[train[held]].astype(float))
            convergence.append(dict(epoch=epoch, task=name, fold=str(fold), iterations=int(fitted.n_iter_.max())))
        records.append(dict(task=name, protocol='pretrain_animal_cv', solver='logreg', method='refit', epoch=epoch,
                            predicted=oof, scores=None))
        models = [('logreg', 'refit', model)]
        for solver in ('logreg', 'lda'):
            models.extend((solver, f'frozen_e{source}', anchors[name, solver, source]) for source in (5,10))
        for solver, method, fitted in models:
            predicted = fitted.predict(x[test].astype(float))
            scores = fitted.decision_function(x[test].astype(float)) if name == 'cell_type' else None
            records.append(dict(task=name, protocol='unseen_eval_animals', solver=solver, method=method,
                                epoch=epoch, predicted=predicted, scores=scores))
            print(f"E{epoch} {name} {solver}/{method}: {balanced_accuracy_score(truth,predicted):.4f}", flush=True)
    print(f'COMPLETE E{epoch} in {time.monotonic()-started:.1f}s', flush=True)
    return records, convergence, weights


def analyze(collections_path, baseline, output, workers=3, store_root='artifacts'):
    baseline, output = Path(baseline), Path(output)
    if output.exists():
        raise ValueError('Choose a new output directory')
    entries = sorted(json.loads(Path(collections_path).read_text()), key=lambda r: r['epoch'])
    store = ArtifactStore(store_root)
    x, rows = load_unit_means(store, [entries[0]['collection_id']], max_rows=100000)
    for row in rows:
        row.pop('collection_id')
    identity = digest(rows)
    lookup = {r['unit_uid']: i for i,r in enumerate(rows)}
    if len(lookup) != len(rows):
        raise ValueError('Duplicate neuron identities')
    for entry in entries:
        verify_pooling(store, entries[0]['collection_id'], entry['collection_id'], dataset=None)
    baseline_hash = file_digest(baseline/'predictions.csv')
    reference = {}
    with (baseline/'predictions.csv').open() as stream:
        for row in csv.DictReader(stream):
            epoch = int(row['epoch'])
            if epoch > 0:
                reference.setdefault((row['task'],row['protocol'],epoch), []).append(row)
    tasks = []
    for name in ('cell_type','brain_region'):
        task = dict(name=name)
        for protocol, prefix, split in [('pretrain_animal_cv','train','pretrain'), ('unseen_eval_animals','test','eval')]:
            table = reference[name,protocol,5]
            task[prefix] = np.array([lookup[r['unit_uid']] for r in table])
            task[prefix+'_labels'] = np.array([r['true_label'] for r in table])
            task[prefix+'_animals'] = np.array([r['animal'] for r in table])
            if prefix == 'train':
                task['folds'] = np.array([int(r['fold']) for r in table])
            for i,r in zip(task[prefix],table):
                if rows[i]['split'] != split or rows[i]['subject_uid'] != r['animal']:
                    raise ValueError('Saved split/animal metadata mismatch')
            keys = [(r['unit_uid'],r['true_label'],r['animal'],r['fold']) for r in table]
            for entry in entries:
                if [(r['unit_uid'],r['true_label'],r['animal'],r['fold']) for r in reference[name,protocol,entry['epoch']]] != keys:
                    raise ValueError('Reference cohorts or folds differ across epochs')
        if set(task['train_animals']) & set(task['test_animals']):
            raise ValueError('Pretraining/evaluation animal overlap')
        tasks.append(task)
    if [entry['epoch'] for entry in entries[:2]] != [5,10]:
        raise ValueError('Expected E5/E10 anchors')
    anchors = {}
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(fit_anchor,store_root,entry,identity,tasks) for entry in entries[:2]]
        for future in as_completed(futures):
            anchors.update(future.result())
    for entry in entries[:2]:
        values=load_checkpoint(store_root,entry,identity)
        for task in tasks:
            lda=anchors[task['name'],'lda',entry['epoch']]
            if not np.array_equal(lda.predict(values[task['test']].astype(float)),
                                  [r['prediction'] for r in reference[task['name'],'unseen_eval_animals',entry['epoch']]]):
                raise ValueError('LDA anchors do not reproduce previous predictions')
    output.mkdir(parents=True)
    metrics, recalls, convergence, cache, weights = [], [], [], {}, {}
    fields = ['task','protocol','solver','method','epoch','unit_uid','animal','fold','true_label','prediction','score']
    with (output/'predictions.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields); writer.writeheader()

        def record(result):
            key = {k: result[k] for k in ('task','protocol','solver','method','epoch')}
            task = next(t for t in tasks if t['name'] == result['task'])
            prefix = 'train' if result['protocol']=='pretrain_animal_cv' else 'test'
            truth, groups, indices = task[prefix+'_labels'], task[prefix+'_animals'], task[prefix]
            pred, scores = result['predicted'], result['scores']
            cache[tuple(key.values())] = pred
            metrics.append(dict(**key, neurons=len(truth), animals=len(set(groups)),
                                balanced_accuracy=float(balanced_accuracy_score(truth,pred)),
                                auc=float(roc_auc_score(truth=='Vip',scores)) if scores is not None else ''))
            for label in np.unique(truth):
                mask = truth==label
                recalls.append(dict(**key,label=label,neurons=int(mask.sum()),recall=float(np.mean(pred[mask]==label))))
            for j,i in enumerate(indices):
                writer.writerow(dict(**key,unit_uid=rows[i]['unit_uid'],animal=groups[j],
                    fold=int(task['folds'][j]) if prefix=='train' else -1,true_label=truth[j],prediction=pred[j],
                    score=float(scores[j]) if scores is not None else ''))

        for task in tasks:
            for entry in entries:
                for protocol in ('pretrain_animal_cv','unseen_eval_animals'):
                    record(dict(task=task['name'],protocol=protocol,solver='lda',method='refit',epoch=entry['epoch'],
                                predicted=np.array([r['prediction'] for r in reference[task['name'],protocol,entry['epoch']]]),scores=None))
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
            futures = {pool.submit(evaluate_checkpoint,store_root,entry,identity,tasks,anchors): entry['epoch'] for entry in entries}
            completed=[]
            for future in as_completed(futures):
                records, checks, fitted_weights = future.result()
                convergence.extend(checks)
                epoch=futures[future]
                for task, params in fitted_weights.items():
                    for name, array in params.items(): weights[f'{task}_e{epoch}_{name}']=array
                for result in records: record(result)
                stream.flush()
                completed.append(epoch)
                write_table(output/'metrics.csv', metrics)
                write_json(output/'status.json',dict(state='running',completed_epochs=sorted(completed)))
    differences=[]
    for task in tasks:
        name=task['name']; truth=task['test_labels']; groups=task['test_animals']
        for entry in entries:
            epoch=entry['epoch']
            comparisons=[('logreg','refit','lda','refit',epoch)]
            comparisons += [('logreg',f'frozen_e{source}','logreg','refit',epoch) for source in (5,10)]
            comparisons += [('logreg',method,'logreg',method,5 if method=='refit' else int(method[8:]))
                            for method in ('refit','frozen_e5','frozen_e10')]
            for solver,method,base_solver,base_method,base_epoch in comparisons:
                candidate=cache[name,'unseen_eval_animals',solver,method,epoch]
                ref=cache[name,'unseen_eval_animals',base_solver,base_method,base_epoch]
                low,high=paired_animal_bootstrap(truth,groups,ref,candidate)
                differences.append(dict(task=name,epoch=epoch,method=method,reference=f'{base_solver}/{base_method}/E{base_epoch}',
                    difference=float(balanced_accuracy_score(truth,candidate)-balanced_accuracy_score(truth,ref)),
                    bootstrap_low=float(low),bootstrap_high=float(high)))
        for solver in ('logreg','lda'):
            for source in (5,10):
                np.testing.assert_array_equal(cache[name,'unseen_eval_animals',solver,'refit',source],
                                              cache[name,'unseen_eval_animals',solver,f'frozen_e{source}',source])
    if file_digest(baseline/'predictions.csv') != baseline_hash:
        raise ValueError('Reference changed during analysis')
    for name,table in [('class_recall',recalls),('convergence',convergence),('paired_differences',differences)]:
        write_table(output/f'{name}.csv',table)
    np.savez_compressed(output/'logreg_weights.npz',**weights)
    write_json(output/'provenance.json',dict(collections=entries,implementation=implementation_stamp(),
        baseline_predictions_sha256=baseline_hash,metadata_identity=identity,
        logistic=dict(solver='newton-cg',C=1.0,regularization='L2',class_weight='balanced',tol=1e-6,max_iter=500),
        inputs='Raw full 256-dimensional embeddings, no scaling/PCA/alignment; same saved cohorts and animal folds as LDA',
        frozen='E5/E10 weights and intercept fixed; no evaluation fitting or recalibration',
        uncertainty='2000 paired animal bootstrap draws; fixed predictions; no multiple comparison adjustment'))
    render(output,metrics)
    write_json(output/'status.json',dict(state='complete',completed_epochs=[e['epoch'] for e in entries]))


def render(output,metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for col,task in enumerate(('cell_type','brain_region')):
        for row,solver in enumerate(('lda','logreg')):
            ax=axes[row,col]
            for method,label,color in [('refit','Refit each epoch','#555555'),('frozen_e5','Frozen E5','#2878b5'),('frozen_e10','Frozen E10','#df8324')]:
                table=sorted([r for r in metrics if r['task']==task and r['solver']==solver and r['method']==method and r['protocol']=='unseen_eval_animals'],key=lambda r:r['epoch'])
                ax.plot([r['epoch'] for r in table],[100*r['balanced_accuracy'] for r in table],'o-',label=label,color=color)
            ax.set(title=f"{'LDA' if solver=='lda' else 'Logistic regression'} · {task.replace('_',' ')}",xlabel='Embedding checkpoint epoch',ylabel='Eval-animal balanced accuracy (%)',ylim=(0,100),xticks=list(range(5,51,5)))
            ax.spines[['top','right']].set_visible(False); ax.legend(fontsize=9)
    fig.savefig(Path(output)/'frozen_decoder_comparison.png',dpi=200); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for ax,task in zip(axes,('cell_type','brain_region')):
        for solver,color in [('lda','#555555'),('logreg','#2878b5')]:
            for protocol,style in [('pretrain_animal_cv','--'),('unseen_eval_animals','-')]:
                table=sorted([r for r in metrics if r['task']==task and r['solver']==solver and r['method']=='refit' and r['protocol']==protocol],key=lambda r:r['epoch'])
                ax.plot([r['epoch'] for r in table],[100*r['balanced_accuracy'] for r in table],marker='o',linestyle=style,color=color,label=f"{solver.upper()} · {'pretrain CV' if protocol=='pretrain_animal_cv' else 'eval animals'}")
        ax.set(title=task.replace('_',' ').capitalize(),xlabel='Embedding checkpoint epoch',ylabel='Balanced accuracy (%)',xticks=list(range(5,51,5)))
        ax.spines[['top','right']].set_visible(False);ax.legend(fontsize=8)
    fig.savefig(Path(output)/'refitted_decoder_comparison.png',dpi=200);plt.close(fig)
