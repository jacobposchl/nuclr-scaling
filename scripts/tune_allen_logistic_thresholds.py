"""Training-animal OOF threshold tuning with unchanged saved logistic heads."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import socket
import time
import traceback
import warnings

import numpy as np
from scipy.special import softmax, expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from scripts.compare_e10_visual_regions import read_dataset
from scripts.decode_allen_inductive_logistic import DATASETS, CLASSIFIER, annotate, atomic_json, now
from scripts.decode_pretrain_eval_regions import bootstrap_draws, write_csv
from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json
from src.artifacts.tracking import tracked_execution, read_receipt

BASE = '0873c86dc276657711239c1b10d00f5f53f699eac5b4ad46f6a09c892f36b9db'


def balanced(y, predicted, k):
    counts = np.bincount(y, minlength=k)
    correct = np.bincount(y[y == predicted], minlength=k)
    present = counts > 0
    return float(np.mean(correct[present] / counts[present]))


def candidates_for(margins, current):
    values = np.unique(margins)
    # Midpoints avoid placing a new decision boundary exactly on a training
    # score, where floating-point addition can resolve ties inconsistently.
    return np.unique(np.r_[values[0]-1., values[:-1] + np.diff(values)/2,
                           values[-1]+1., current])


def tune_offsets(scores, truth, tunable, passes=3):
    """Single-coordinate BA searches between observed decision changes.

    Binary: the one free coordinate gives a globally optimal score cutoff.
    Multiclass: three deterministic coordinate sweeps; no global-optimum claim.
    Zero initialization and strict improvements preserve defaults on score ties.
    """
    n, k = scores.shape
    if not np.isfinite(scores).all() or set(np.unique(truth)) - set(range(k)):
        raise ValueError('Invalid training OOF scores')
    offsets = np.zeros(k)
    best = balanced(truth, scores.argmax(1), k)
    counts = np.bincount(truth, minlength=k)
    weights = np.divide(1., counts * sum(counts > 0), out=np.zeros(k), where=counts > 0)
    history = [best]
    for _ in range(1 if k == 2 else passes):
        changed = False
        for c in ([1] if k == 2 else tunable):
            other = scores + offsets
            other[:, c] = -np.inf
            competitor = other.argmax(1)
            margins = other[np.arange(n), competitor] - scores[:, c]
            order = np.argsort(margins, kind='stable')
            mm, yy, pp = margins[order], truth[order], competitor[order]
            gain = ((yy == c).astype(float) - (yy == pp).astype(float)) * weights[yy]
            prefix = np.r_[0., np.cumsum(gain)]
            values, starts = np.unique(mm, return_index=True)
            boundary_gain = np.add.reduceat(gain * (c < pp), starts)
            candidates = candidates_for(mm, offsets[c])
            objective = np.sum((yy == pp) * weights[yy]) + prefix[np.searchsorted(mm, candidates, side='left')]
            indices = np.searchsorted(values, candidates)
            valid = indices < len(values)
            exact = np.zeros(len(candidates), dtype=bool)
            exact[valid] = values[indices[valid]] == candidates[valid]
            objective[exact] += boundary_gain[indices[exact]]
            tied = np.flatnonzero(np.isclose(objective, objective.max(), atol=1e-12, rtol=0))
            chosen = min(tied, key=lambda i:(abs(candidates[i]-offsets[c]), abs(candidates[i]), candidates[i]))
            proposed = offsets.copy(); proposed[c] = candidates[chosen]
            actual = balanced(truth, (scores + proposed).argmax(1), k)
            np.testing.assert_allclose(actual, objective[chosen], atol=1e-10, rtol=0)
            if actual > best + 1e-12:
                offsets, best, changed = proposed, actual, True
                history.append(best)
        if not changed:
            break
    return offsets, best, history


def validate_optimizer():
    """Compare the fast coordinate objective with direct exhaustive scoring."""
    rng = np.random.default_rng(42)
    cases = 0
    for k in [2, 3, 5]:
        for ties in [False, True]:
            for repeat in range(8):
                y = np.tile(np.arange(k), 6)
                scores = rng.normal(size=(len(y), k))
                if ties: scores = np.round(scores)
                fast, value, history = tune_offsets(scores, y, list(range(k)), passes=1)
                brute = np.zeros(k); best = balanced(y, scores.argmax(1), k)
                for c in ([1] if k == 2 else range(k)):
                    other = scores + brute; other[:, c] = -np.inf
                    margin = other.max(1) - scores[:, c]
                    candidates = candidates_for(margin, brute[c])
                    objectives = []
                    for candidate in candidates:
                        offset = brute.copy(); offset[c] = candidate
                        objectives.append(balanced(y, (scores+offset).argmax(1), k))
                    tied = np.flatnonzero(np.isclose(objectives, max(objectives), atol=1e-12, rtol=0))
                    chosen = min(tied, key=lambda i:(abs(candidates[i]-brute[c]), abs(candidates[i]), candidates[i]))
                    if objectives[chosen] > best + 1e-12:
                        brute[c] = candidates[chosen]; best = objectives[chosen]
                np.testing.assert_allclose(fast, brute, atol=1e-12, rtol=0)
                np.testing.assert_allclose(value, best, atol=1e-12, rtol=0)
                assert np.all(np.diff(history) > 0)
                cases += 1
    return dict(exhaustive_coordinate_checks=cases, includes_boundary_ties=True, passed=True)


def make_cv_plan(rows, plan):
    indices = np.asarray(plan['train'])
    labels = np.array([plan['labels'][i] for i in indices])
    groups = np.array([rows[i]['subject_uid'] for i in indices])
    classes = np.array(plan['classes'])
    # A class present in only one animal cannot support animal-held-out tuning.
    # Keep that animal in fold training, and leave that class's offset at zero.
    anchored = set()
    while True:
        available = ~np.isin(groups, list(anchored))
        newly = set()
        for c in classes:
            support = set(groups[available & (labels == c)])
            if len(support) == 1: newly.update(support)
        if not (newly - anchored): break
        anchored.update(newly)
    available = ~np.isin(groups, list(anchored))
    present = sorted(set(labels[available]))
    if len(present) < 2: raise ValueError('Too few labels with independent animals for tuning')
    nfolds = min(3, min(len(set(groups[available & (labels == c)])) for c in present))
    available_indices = np.flatnonzero(available)
    selected = None
    for seed in range(42, 1042):
        folds = np.full(len(indices), -1, dtype=int)
        splitter = StratifiedGroupKFold(n_splits=nfolds, shuffle=True, random_state=seed)
        for fold, (_, v) in enumerate(splitter.split(np.zeros(len(available_indices)), labels[available], groups[available])):
            folds[available_indices[v]] = fold
        if all(set(labels[folds == f]) == set(present) and set(labels[folds != f]) == set(classes) for f in range(nfolds)):
            selected = folds; break
    if selected is None: raise ValueError('Cannot construct animal folds with class support')
    for fold in range(nfolds):
        if set(groups[selected == fold]) & set(groups[selected != fold]):
            raise ValueError('Animal leakage in threshold CV')
    eval_animals = {rows[i]['subject_uid'] for i in plan['test']}
    if eval_animals & set(groups): raise ValueError('Eval animals entered threshold CV')
    return dict(folds=selected.tolist(), nfolds=nfolds, seed=seed,
                anchored_animals=sorted(anchored), fixed_offset_classes=sorted(set(classes)-set(present)),
                tunable_indices=[i for i,c in enumerate(classes) if c in present],
                cv_neurons=int(available.sum()), train_neurons=len(indices),
                class_animal_counts={c:len(set(groups[labels == c])) for c in classes})


def logits_from_head(x, coef, intercept, classes):
    logits = np.asarray(x, dtype=np.float64) @ coef.T + intercept
    return np.column_stack([np.zeros(len(x)), logits[:,0]]) if len(classes) == 2 else logits


def fit_thresholds(train_x, train_y, classes, cv, folder):
    """This fitting boundary receives no held-out eval features or labels."""
    folds = np.asarray(cv['folds'])
    oof = np.full((len(train_y), len(classes)), np.nan)
    iterations = []
    for fold in range(cv['nfolds']):
        train, valid = folds != fold, folds == fold
        model = LogisticRegression(C=1., solver='newton-cg', class_weight=None, tol=1e-4, max_iter=1000)
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            model.fit(train_x[train], train_y[train])
        np.testing.assert_array_equal(model.classes_, classes)
        if model.n_iter_.max() >= 1000: raise ValueError('CV fit did not converge')
        oof[valid] = logits_from_head(train_x[valid],model.coef_,model.intercept_,classes)
        iterations.append(int(model.n_iter_.max()))
        np.savez_compressed(folder/f'cv_model_{fold}.npz',classes=classes,coef=model.coef_,intercept=model.intercept_,iterations=model.n_iter_)
    usable = folds >= 0
    yy = np.searchsorted(classes,train_y[usable])
    offsets, score, history = tune_offsets(oof[usable],yy,cv['tunable_indices'])
    np.savez_compressed(folder/'threshold_cv.npz', classes=classes, labels=train_y,
                        folds=folds, logits=oof, offsets=offsets)
    parameters = dict(objective='pooled training-animal OOF balanced accuracy',
                      oof_baseline=balanced(yy,oof[usable].argmax(1),len(classes)),
                      oof_tuned=score, offsets=offsets.tolist(), strict_improvement_history=history,
                      cv_fit_iterations=iterations, fixed_offset_classes=cv['fixed_offset_classes'])
    if len(classes) == 2:
        parameters.update(positive_class=str(classes[1]), decision_threshold=float(-offsets[1]),
                          probability_threshold=float(expit(-offsets[1])), rule='positive score strictly above threshold')
    write_json(folder/'thresholds.json',parameters)
    return offsets, parameters


def score_task(store, x, rows, plan, cv, entry, task, output):
    started=time.monotonic()
    folder=Path(output)/entry['dataset']/f"E{entry['epoch']}"/task
    folder.mkdir(parents=True,exist_ok=True)
    baseline=store.path('analyses',BASE)/entry['dataset']/f"E{entry['epoch']}"/task
    train,test=np.asarray(plan['train']),np.asarray(plan['test'])
    labels=np.asarray(plan['labels'],dtype=object)
    classes=np.array(plan['classes'])
    offsets,parameters=fit_thresholds(np.asarray(x[train],dtype=np.float64),labels[train].astype(str),classes,cv,folder)
    with np.load(baseline/'decoder.npz',allow_pickle=False) as head:
        coef,intercept,iterations=head['coef'].copy(),head['intercept'].copy(),head['iterations'].copy()
        np.testing.assert_array_equal(head['classes'],classes)
    scores=logits_from_head(x[test],coef,intercept,classes)
    original_predicted=classes[scores.argmax(1)]
    predicted=classes[(scores+offsets).argmax(1)]
    truth=labels[test].astype(str)
    animals=np.array([rows[i]['subject_uid'] for i in test])
    unit_ids=np.array([rows[i]['unit_uid'] for i in test])
    with np.load(baseline/'predictions.npz',allow_pickle=False) as saved:
        for name,actual in [('predicted',original_predicted),('truth',truth),('animal',animals),('unit_uid',unit_ids)]:
            np.testing.assert_array_equal(saved[name],actual)
        np.testing.assert_allclose(softmax(scores,axis=1),saved['probabilities'],atol=1e-10,rtol=1e-10)
    yy=np.searchsorted(classes,truth)
    draws=bootstrap_draws(truth,animals,predicted)
    previous_draws=bootstrap_draws(truth,animals,original_predicted)
    low,high=np.quantile(draws,[.025,.975])
    delta_low,delta_high=np.quantile(draws-previous_draws,[.025,.975])
    old=json.loads((baseline/'metrics.json').read_text())
    eval_classes=np.unique(truth)
    record=dict(dataset=entry['dataset'],epoch=entry['epoch'],task=task,run_id=entry['run_id'],
                collection_id=entry['collection_id'],train_neurons=len(train),eval_neurons=len(test),
                train_animals=len({rows[i]['subject_uid'] for i in train}),eval_animals=len(set(animals)),
                train_classes=len(classes),eval_classes=len(eval_classes),
                baseline_balanced_accuracy=old['balanced_accuracy'],
                balanced_accuracy=balanced(yy,np.searchsorted(classes,predicted),len(classes)),
                baseline_macro_f1=old['macro_f1'],
                macro_f1=float(f1_score(truth,predicted,labels=eval_classes,average='macro',zero_division=0)),
                bootstrap_low=float(low),bootstrap_high=float(high),
                delta_bootstrap_low=float(delta_low),delta_bootstrap_high=float(delta_high),
                cv_folds=cv['nfolds'],oof_baseline=parameters['oof_baseline'],oof_tuned=parameters['oof_tuned'],
                elapsed_seconds=time.monotonic()-started)
    np.testing.assert_allclose(old['balanced_accuracy'],balanced(yy,np.searchsorted(classes,original_predicted),len(classes)),atol=1e-12)
    np.savez_compressed(folder/'decoder.npz',classes=classes,coef=coef,intercept=intercept,offsets=offsets,iterations=iterations)
    np.savez_compressed(folder/'predictions.npz',unit_uid=unit_ids,animal=animals,truth=truth,
                        predicted=predicted,baseline_predicted=original_predicted,classes=classes,
                        logits=scores,adjusted_softmax_scores=softmax(scores+offsets,axis=1),
                        confusion=confusion_matrix(truth,predicted,labels=classes),bootstrap_balanced_accuracy=draws)
    recalls=[dict(label=c,eval_neurons=int(sum(truth==c)),
                  baseline_recall=float(np.mean(original_predicted[truth==c]==c)) if np.any(truth==c) else None,
                  recall=float(np.mean(predicted[truth==c]==c)) if np.any(truth==c) else None) for c in classes]
    write_csv(folder/'class_recall.csv',recalls)
    atomic_json(folder/'metrics.json',record)
    print('THRESHOLD_COMPLETE',entry['dataset'],entry['epoch'],task,
          f"BA {record['baseline_balanced_accuracy']:.4f} -> {record['balanced_accuracy']:.4f}",flush=True)
    return record


def evaluate(args):
    root,entry,references,plans,cvs,output=args
    with threadpool_limits(limits=1):
        store=ArtifactStore(root)
        entry=dict(entry,recipe=store.read('collections',entry['collection_id'],verify=False)['recipe'])
        rows,x,pooling,payloads=read_dataset(store,entry,DATASETS[entry['dataset']])
        rows=annotate(store,rows,entry['dataset'])
        if dict(rows=digest(rows),pooling=digest(pooling)) != references or x.shape!=(len(rows),256):
            raise ValueError('Input cohort, annotation, windows or dimensions changed')
        records=[score_task(store,x,rows,plans[t],cvs[t],entry,t,output) for t in ['cell_type','visual_region']]
        write_json(Path(output)/entry['dataset']/f"E{entry['epoch']}"/'provenance.json',dict(collection_id=entry['collection_id'],consumed_payloads=payloads,references=references))
        return records


def validate_saved(output, records, plans, rows, cvs):
    for record in records:
        d,t,e=record['dataset'],record['task'],record['epoch']
        folder=output/d/f'E{e}'/t
        plan=plans[d][t]
        with np.load(folder/'decoder.npz',allow_pickle=False) as head,np.load(folder/'predictions.npz',allow_pickle=False) as pred,np.load(folder/'threshold_cv.npz',allow_pickle=False) as cv:
            classes=head['classes']
            np.testing.assert_array_equal(pred['unit_uid'],[rows[d][i]['unit_uid'] for i in plan['test']])
            np.testing.assert_array_equal(pred['truth'],[plan['labels'][i] for i in plan['test']])
            np.testing.assert_array_equal(pred['predicted'],classes[(pred['logits']+head['offsets']).argmax(1)])
            np.testing.assert_array_equal(pred['confusion'],confusion_matrix(pred['truth'],pred['predicted'],labels=classes))
            yy=np.searchsorted(classes,pred['truth'])
            np.testing.assert_allclose(record['balanced_accuracy'],balanced(yy,np.searchsorted(classes,pred['predicted']),len(classes)),atol=1e-12)
            np.testing.assert_allclose(record['macro_f1'],f1_score(pred['truth'],pred['predicted'],labels=np.unique(pred['truth']),average='macro',zero_division=0),atol=1e-12)
            usable=cv['folds']>=0
            ytrain=np.searchsorted(classes,cv['labels'][usable])
            offset,score,_=tune_offsets(cv['logits'][usable],ytrain,cvs[d][t]['tunable_indices'])
            np.testing.assert_array_equal(offset,head['offsets'])
            np.testing.assert_allclose(score,record['oof_tuned'],atol=1e-12)
    return dict(checkpoints=66,tuned_readouts=132,all_cv_fits_converged=True,
                saved_predictions_and_metrics_recomputed=True,threshold_selection_reproduced=True,
                original_coefficients_and_baseline_predictions_preserved=True,
                train_eval_animal_overlap=False,cv_animal_leakage=False,
                metadata_checksums_verified=True,consumed_embedding_checksums_recorded=True,
                full_collection_hdf5_bytes_rehashed=False)


def render(output,records):
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
    for metric,title in [('balanced_accuracy','Balanced accuracy'),('macro_f1','Macro F1')]:
        fig,axes=plt.subplots(2,2,figsize=(12,8))
        for row,d in enumerate(['VB','VC']):
            for col,t in enumerate(['cell_type','visual_region']):
                ax=axes[row,col]; points=sorted([r for r in records if r['dataset']==d and r['task']==t],key=lambda r:r['epoch'])
                epochs=[r['epoch'] for r in points]
                ax.plot(epochs,[100*r['baseline_'+metric] for r in points],'--',color='#777777',label='Default decisions')
                ax.plot(epochs,[100*r[metric] for r in points],'-o',markersize=3,color='#2166ac' if d=='VB' else '#b35806',label='Threshold tuned')
                ax.set(title=f"{d} · {'Cell type' if t=='cell_type' else 'VIS-prefixed regions'}",xlabel='Pretraining epoch',ylabel=title+' (%)',ylim=(0,100))
                ax.legend(frameon=False,fontsize=9); ax.grid(axis='y',alpha=.18)
        fig.suptitle('Threshold tuning on pretraining animals · held-out evaluation',fontsize=15)
        fig.text(.5,.01,'Same fitted logistic heads · raw embeddings · C=1 · no class weighting\nThresholds maximize training-animal out-of-fold balanced accuracy; eval labels never enter tuning.',ha='center',fontsize=9)
        fig.tight_layout(rect=(0,.06,1,.95))
        for ext in ['png','pdf','svg']: fig.savefig(output/f'threshold_comparison_{metric}.{ext}',dpi=180)
        plt.close(fig)
    recalls=[]
    for record in records:
        with (output/record['dataset']/f"E{record['epoch']}"/record['task']/'class_recall.csv').open() as stream:
            for r in csv.DictReader(stream):
                recalls.append(dict(dataset=record['dataset'],epoch=record['epoch'],task=record['task'],label=r['label'],
                                    eval_neurons=int(r['eval_neurons']),baseline_recall=float(r['baseline_recall']) if r['baseline_recall'] else None,
                                    recall=float(r['recall']) if r['recall'] else None))
    write_csv(output/'per_class_recall.csv',recalls)
    fig,axes=plt.subplots(2,2,figsize=(15,9))
    for row,d in enumerate(['VB','VC']):
        for col,t in enumerate(['cell_type','visual_region']):
            ax=axes[row,col]; points=[r for r in recalls if r['dataset']==d and r['task']==t]
            for i,c in enumerate(sorted({r['label'] for r in points if r['eval_neurons']>0})):
                line=sorted([r for r in points if r['label']==c],key=lambda r:r['epoch']); color=plt.get_cmap('tab10')(i)
                ax.plot([r['epoch'] for r in line],[100*r['baseline_recall'] for r in line],'--',color=color,alpha=.45,lw=1)
                ax.plot([r['epoch'] for r in line],[100*r['recall'] for r in line],'-o',markersize=2,color=color,label=f"{c} (n={line[0]['eval_neurons']})")
            ax.set(title=f"{d} · {'Cell type' if t=='cell_type' else 'VIS-prefixed regions'}",xlabel='Pretraining epoch',ylabel='Held-out recall (%)',ylim=(0,100))
            ax.legend(loc='center left',bbox_to_anchor=(1.01,.5),frameon=False,fontsize=9);ax.grid(axis='y',alpha=.18)
    fig.suptitle('Per-class recall · threshold tuned versus default decisions',fontsize=15)
    fig.text(.5,.01,'Solid: thresholds selected on pretraining animals. Dashed: original default decisions. Classes absent from eval have no recall estimate.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.95))
    for ext in ['png','pdf','svg']: fig.savefig(output/f'threshold_comparison_per_class_recall.{ext}',dpi=180)
    plt.close(fig)
    final=[r for r in records if r['epoch']==(112 if r['dataset']=='VB' else 214)]
    final_recalls=[r for r in recalls if r['epoch']==(112 if r['dataset']=='VB' else 214)]
    write_csv(output/'final_checkpoint_metrics.csv',final)
    write_csv(output/'final_checkpoint_recall.csv',final_recalls)
    return recalls,final


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=20)
    parser.add_argument('--validate-only',action='store_true')
    args=parser.parse_args();work=args.work.resolve()
    if not os.environ.get('SLURM_JOB_ID') or args.workers>len(os.sched_getaffinity(0)):
        raise RuntimeError('Authorized CPU allocation required')
    optimizer_validation=validate_optimizer()
    write_json(work/'optimizer_validation.json',optimizer_validation)
    if args.validate_only:
        print(json.dumps(optimizer_validation),flush=True);return
    store=ArtifactStore();parent=store.read('analyses',BASE,verify=True);base=store.path('analyses',BASE)
    original=store.read('analyses',parent['recipe']['input_analysis'],verify=False)
    entries=original['recipe']['entries']
    assert len(entries)==66 and len({(e['dataset'],e['epoch']) for e in entries})==66
    plans=json.loads((base/'metadata/plans.json').read_text())
    references=json.loads((base/'metadata/reference.json').read_text())
    rows={d:json.loads((base/'metadata'/f'{d}_rows.json').read_text()) for d in DATASETS}
    cvs={d:{t:make_cv_plan(rows[d],plans[d][t]) for t in plans[d]} for d in DATASETS}
    for d,tasks in cvs.items():
        for t,cv in tasks.items():print('CV_PLAN',d,t,{k:v for k,v in cv.items() if k!='folds'},flush=True)
    shutil.copytree(base/'metadata',work/'metadata',dirs_exist_ok=True)
    write_json(work/'metadata/cv_plans.json',cvs)
    recipe=dict(operation='allen_inductive_threshold_only',baseline_analysis=BASE,entries=entries,
                classifier=CLASSIFIER,final_heads='reuse exact previous fitted coefficients and intercepts',
                threshold=dict(objective='pooled training-animal OOF balanced accuracy',initial_offsets='zero',
                               binary='score cutoff between distinct OOF scores',multiclass='three coordinate sweeps over per-class additive logits between observed decision changes; no global-optimum claim',
                               ties='retain current decisions unless strict improvement; closest offset wins candidate ties',
                               cv='up to three grouped folds, capped by minimum class-animal support; first training-label-valid seed from 42',
                               rare_class='single-animal classes fixed at zero offset; their animal remains in fold training and is excluded from threshold validation',
                               cv_plans_sha256=digest(cvs)),
                reported_metrics=['balanced_accuracy','per_class_recall','macro_f1'],
                evaluation='same fixed held-out eval animals; eval data never enters fitting or threshold selection; macro metrics over eval-present classes',
                scores='adjusted softmax outputs are decision scores, not calibrated probabilities',
                implementation=implementation_stamp(),source_manifest=json.loads((work/'source-manifest.json').read_text()))
    write_json(work/'recipe.json',recipe)
    write_json(work/'environment.json',dict(host=socket.gethostname(),job=os.environ['SLURM_JOB_ID'],workers=args.workers,
                                          threads_per_worker=1,started_at=now(),affinity=sorted(os.sched_getaffinity(0))))
    output=work/'completed';output.mkdir(exist_ok=True)
    records=[]
    with tracked_execution(store,'threshold_tuning',recipe,name='VB + VC all epochs · threshold-only logistic tuning',group='allen-inductive-50k-20261209') as run:
        url=run.url if run else None
        atomic_json(work/'status.json',dict(state='running',job=os.environ['SLURM_JOB_ID'],run_url=url,started_at=now()))
        with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('spawn')) as pool:
            futures=[pool.submit(evaluate,(str(store.root),e,references[e['dataset']],plans[e['dataset']],cvs[e['dataset']],str(output))) for e in sorted(entries,key=lambda e:(e['epoch'],e['dataset']))]
            for future in as_completed(futures):
                records.extend(future.result())
                atomic_json(work/'progress.json',dict(completed_checkpoints=len(records)//2,total_checkpoints=66,completed_readouts=len(records),updated_at=now()))
                if run:run.log({'completed_checkpoints':len(records)//2})
        assert len(records)==132 and len({(r['dataset'],r['epoch'],r['task']) for r in records})==132
        records.sort(key=lambda r:(r['dataset'],r['task'],r['epoch']))
        atomic_json(work/'status.json',dict(state='validating',job=os.environ['SLURM_JOB_ID'],run_url=url))
        validation=validate_saved(output,records,plans,rows,cvs)
        validation['optimizer']=optimizer_validation
        write_json(output/'validation.json',validation)
        write_csv(output/'metrics.csv',records)
        recalls,final=render(output,records)
        atomic_json(work/'status.json',dict(state='publishing',computation='completed',run_url=url))
        with store.build('analyses',recipe,label='VB and VC all epochs: training-animal threshold tuning',parents=[dict(kind='analyses',id=BASE)]) as (stage,aid):
            if stage is not None:
                shutil.copytree(output,stage,dirs_exist_ok=True)
                shutil.copytree(work/'metadata',stage/'metadata')
                shutil.copytree(work/'source',stage/'source',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
                for name in ['source-manifest.json','git-status.txt','git-diff.patch','git-commit.txt','environment.json']:
                    shutil.copy2(work/name,stage/name)
        destination=store.path('analyses',aid);store.read('analyses',aid,verify=True)
        if run:
            import wandb
            for name,table in [('metrics',records),('per_class_recall',recalls)]:
                columns=list(table[0]);run.log({name:wandb.Table(columns=columns,data=[[r[k] for k in columns] for r in table])})
            for metric in ['balanced_accuracy','macro_f1','per_class_recall']:
                run.log({metric:wandb.Image(str(destination/f'threshold_comparison_{metric}.png'))})
            for r in final:
                for metric in ['balanced_accuracy','macro_f1']:run.summary[f"final/{r['dataset']}/{r['task']}/{metric}"]=r[metric]
        atomic_json(work/'status.json',dict(state='completed',job=os.environ['SLURM_JOB_ID'],artifact_id=aid,output=str(destination),
                    run_url=url,completed_at=now(),validation=validation,synchronization=read_receipt(store,'analyses',aid)))
        print('COMPLETED',destination,flush=True)
        print('FINAL_METRICS',json.dumps(final),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException:
        traceback.print_exc()
        raise
