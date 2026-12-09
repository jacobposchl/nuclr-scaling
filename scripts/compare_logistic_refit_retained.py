"""Animal-validated logistic refit versus frozen earlier heads on inductive VB."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from scripts.ablate_vb_cell_type_pcs import animal_folds
from scripts.compare_e10_cell_types import bootstrap_scores
from scripts.compare_vb_joint_spaces import PARENT, load
from scripts.decode_pretrain_eval_cell_types import TYPES, EPOCHS, make_cohorts, write_csv
from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

CS = (1e-5, 1e-4, 1e-3, .01, .1, 1., 10., 100., 1000.)
SCALINGS = ('raw', 'standard')
PANELS = ('scaling_C', 'scaling_C_threshold')


def fit_head(x, y, scaling, c):
    """Fit using training data only; also expose equivalent raw-coordinate weights."""
    scaler = StandardScaler().fit(x) if scaling == 'standard' else None
    z = scaler.transform(x) if scaler is not None else x
    model = LogisticRegression(solver='newton-cg', C=c, class_weight='balanced',
                               max_iter=1000, tol=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(z, y)
    np.testing.assert_array_equal(model.classes_, TYPES)
    if np.max(model.n_iter_) >= 1000:
        raise RuntimeError('Logistic regression did not converge')
    mean = scaler.mean_ if scaler is not None else np.zeros(x.shape[1])
    scale = scaler.scale_ if scaler is not None else np.ones(x.shape[1])
    w = model.coef_[0] / scale
    b = float(model.intercept_[0] - mean @ w)
    np.testing.assert_allclose(x @ w + b, model.decision_function(z), atol=1e-10, rtol=1e-10)
    return dict(weight=w, bias=b, mean=mean, scale=scale, coef=model.coef_[0],
                intercept=float(model.intercept_[0]), iterations=int(model.n_iter_[0]))


def predict(scores, threshold):
    return np.array(TYPES)[(scores > threshold).astype(int)]


def best_threshold(y, scores):
    """Exact balanced-accuracy threshold search; closest to zero breaks ties."""
    if set(y) != set(TYPES) or not np.isfinite(scores).all():
        raise ValueError('Both classes and finite scores required')
    values = np.unique(scores)
    candidates = np.unique(np.r_[np.nextafter(values[0], -np.inf),
                                 values[:-1] + np.diff(values)/2, values[-1], 0.])
    negative = np.sort(scores[y == TYPES[0]])
    positive = np.sort(scores[y == TYPES[1]])
    ba = .5 * (np.searchsorted(negative, candidates, side='right') / len(negative)
               + 1 - np.searchsorted(positive, candidates, side='right') / len(positive))
    tied = np.flatnonzero(np.isclose(ba, ba.max(), rtol=0, atol=1e-14))
    chosen = min(tied, key=lambda i: (abs(candidates[i]), candidates[i]))
    return float(candidates[chosen]), float(ba[chosen])


def tune(x, y, animals, cs=CS):
    """No evaluation features or labels enter tuning. Scalers refit within folds."""
    folds = animal_folds(y, animals)
    grid, oof = [], []
    for scaling in SCALINGS:
        for c in cs:
            scores = np.full(len(y), np.nan)
            for fold in np.unique(folds):
                valid = folds == fold
                head = fit_head(x[~valid], y[~valid], scaling, c)
                scores[valid] = x[valid] @ head['weight'] + head['bias']
            threshold, tuned_ba = best_threshold(y, scores)
            grid.append(dict(scaling=scaling, C=c, threshold=threshold,
                             scaling_C=float(balanced_accuracy_score(y, predict(scores, 0.))),
                             scaling_C_threshold=tuned_ba))
            oof.append(scores)
    selected = {}
    for panel in PANELS:
        # Max pooled OOF balanced accuracy; smaller C then raw scaling breaks ties.
        best = max(range(len(grid)), key=lambda i: (round(grid[i][panel], 12),
                   -grid[i]['C'], grid[i]['scaling'] == 'raw'))
        record = dict(grid[best], candidate_index=best)
        record['threshold'] = 0. if panel == PANELS[0] else record['threshold']
        selected[panel] = record
    return selected, grid, folds, np.stack(oof)


def fit_epoch(task):
    root, entry, reference, destination = task
    folder = Path(destination) / f'E{entry["epoch"]}'
    folder.mkdir()
    rows, x, payloads = load(ArtifactStore(root), entry, reference)
    cohort = make_cohorts(rows)['all_regions']
    x = x[cohort['indices']]
    train = cohort['splits'] == 'pretrain'
    y, animals = cohort['labels'], cohort['animals']
    selected, grid, folds, oof = tune(x[train], y[train], animals[train])
    arrays = dict(train_features=x[train], eval_features=x[~train],
                  labels=y, animals=animals, splits=cohort['splits'],
                  unit_uid=np.array([r['unit_uid'] for r in cohort['records']]),
                  train_folds=folds, cv_scores=oof)
    np.savez_compressed(folder/'data.npz', **arrays)
    write_csv(folder/'cohort.csv', cohort['records'])
    write_csv(folder/'cv_grid.csv', grid)
    for panel, settings in selected.items():
        head = fit_head(x[train], y[train], settings['scaling'], settings['C'])
        np.savez_compressed(folder/f'{panel}_head.npz', **head, threshold=settings['threshold'])
    write_json(folder/'selection.json', selected)
    write_json(folder/'provenance.json', dict(entry=entry, payloads=payloads, coverage=cohort['coverage']))
    print(f'FITTED E{entry["epoch"]}: {json.dumps(selected)}', flush=True)


def score_all(stage):
    data = {}
    for epoch in EPOCHS:
        with np.load(stage/f'E{epoch}'/'data.npz') as f:
            data[epoch] = {k: f[k] for k in f.files}
    first = data[EPOCHS[0]]
    for d in data.values():
        for key in ('labels', 'animals', 'splits', 'unit_uid', 'train_folds'):
            np.testing.assert_array_equal(d[key], first[key])
    test = first['splits'] == 'eval'
    y, animals = first['labels'][test], first['animals'][test]
    metrics, comparisons, predictions = [], [], {}
    for panel in PANELS:
        for target in EPOCHS:
            preds = {}
            # Insert refit first so paired intervals are retained minus refit.
            sources = [target] + [e for e in EPOCHS if e < target]
            rows = []
            for source in sources:
                with np.load(stage/f'E{source}'/f'{panel}_head.npz') as h:
                    x = data[target]['eval_features']
                    scores = x @ h['weight'] + h['bias']
                    # Independent pipeline reconstruction confirms scaling stays frozen.
                    np.testing.assert_allclose(scores, ((x-h['mean'])/h['scale']) @ h['coef']
                                               + h['intercept'], atol=1e-9, rtol=1e-9)
                    p = predict(scores, h['threshold'])
                name = 'Refit' if source == target else f'Retain E{source}'
                preds[name] = p
                key = f'{panel}_source{source}_target{target}'
                predictions[key] = p
                predictions[key+'_scores'] = scores
                recalls = recall_score(y, p, labels=TYPES, average=None)
                rows.append(dict(panel=panel, source_epoch=source, target_epoch=target, method=name,
                    balanced_accuracy=float(balanced_accuracy_score(y, p)), sst_recall=float(recalls[0]),
                    vip_recall=float(recalls[1]), roc_auc=float(roc_auc_score(y == 'Vip', scores))))
            intervals, diffs = bootstrap_scores(y, animals, preds)
            for row in rows:
                row.update(bootstrap_low=intervals[row['method']][0], bootstrap_high=intervals[row['method']][1])
                metrics.append(row)
            for d in diffs:
                if d['baseline'] == 'Refit':
                    source = int(d['candidate'].split('E')[1])
                    a = next(r for r in rows if r['source_epoch'] == source)['balanced_accuracy']
                    b = rows[0]['balanced_accuracy']
                    comparisons.append(dict(panel=panel,target_epoch=target,source_epoch=source,
                        delta_balanced_accuracy=a-b,bootstrap_low=d['bootstrap_low'],bootstrap_high=d['bootstrap_high']))
    np.savez_compressed(stage/'predictions.npz', **predictions, labels=y, animals=animals, unit_uid=first['unit_uid'][test])
    write_csv(stage/'metrics.csv', metrics)
    write_csv(stage/'retained_minus_refit.csv', comparisons)
    return metrics


def render(stage, metrics):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    colors = {5:'#0072B2',10:'#E69F00',15:'#56B4E9',20:'#009E73',25:'#CC79A7',30:'#6A3D9A'}
    fig, axes = plt.subplots(1,2,figsize=(15,6),sharey=True)
    values = [100*r['balanced_accuracy'] for r in metrics]
    lo = max(0, 5*np.floor((min(values)-3)/5))
    hi = min(100, 5*np.ceil((max(values)+3)/5))
    for ax,panel,title in zip(axes,PANELS,('Tune scaling + C','Tune scaling + C + threshold')):
        refit = [r for r in metrics if r['panel']==panel and r['source_epoch']==r['target_epoch']]
        ax.plot(EPOCHS,[100*r['balanced_accuracy'] for r in refit],'-o',color='#777777',lw=3.5,ms=8,zorder=3)
        for source in EPOCHS:
            rows = sorted([r for r in metrics if r['panel']==panel and r['source_epoch']==source],key=lambda r:r['target_epoch'])
            ax.plot([r['target_epoch'] for r in rows],[100*r['balanced_accuracy'] for r in rows],
                    '-D' if source==30 else '-o',color=colors[source],lw=2,ms=8 if source==30 else 5,
                    markerfacecolor='none' if source==30 else colors[source],zorder=4)
        ax.set(title=title,xlabel='Embedding checkpoint epoch',xticks=EPOCHS,ylim=(lo,hi),ylabel='Balanced accuracy (%)')
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.18)
    handles = [Line2D([0],[0],color='#777777',marker='o',lw=3,label='Refit each epoch')]
    handles += [Line2D([0],[0],color=colors[e],marker='D' if e==30 else 'o',lw=2,
                      markerfacecolor='none' if e==30 else colors[e],label=f'Retain E{e}') for e in EPOCHS]
    fig.suptitle('VB-only 10.5M · SST / VIP · Logistic regression',fontsize=18,y=.99)
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.94),ncol=7,frameon=False,fontsize=11)
    fig.text(.5,.015,'Train: 1,190 neurons / 27 animals. Eval: 212 neurons / 5 held-out animals.\n'
             'Tuning uses four pretrain-animal folds only. Retained curves freeze scaling, weights and threshold; no alignment.',
             ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.09,1,.84))
    for ext in ('png','pdf','svg'):
        fig.savefig(stage/f'vb_logistic_refit_retained.{ext}',dpi=200)
    plt.close(fig)


def run(args):
    started = time.monotonic()
    store = ArtifactStore(args.store)
    parent = store.read('analyses',PARENT,verify=True)
    entries = sorted([e for e in parent['recipe']['models'] if e['variant']=='VB-only 10.5M'],key=lambda e:e['epoch'])
    if [e['epoch'] for e in entries] != list(EPOCHS):
        raise ValueError('Expected all six VB-only checkpoints')
    recipe = dict(operation='vb_logistic_refit_retained_v1', parent=PARENT, models=entries,
        C_grid=CS,scalings=SCALINGS,panels=PANELS,
        classifier='L2 logistic regression, balanced training class weights, newton-cg, max_iter=1000, tol=1e-6',
        tuning='Four genotype-stratified training-animal folds, seed42; maximize pooled OOF balanced accuracy. '
               'Each panel independently selects scaling and C; right jointly selects score threshold. '
               'Ties: smaller C then raw. Threshold tie: nearest zero then lower threshold.',
        retention='Freeze source-epoch scaler, coefficients, intercept and threshold; direct application to later checkpoints; no alignment or target adaptation',
        uncertainty='2000 paired evaluation-animal bootstrap draws stratified by cell type, seed42, fixed predictions; intervals in CSV',
        implementation=implementation_stamp(),runner_sha256=file_digest(__file__),
        caveats=['Exploratory reuse of previously inspected eval set.',
                 'Only five labeled eval animals; fourteen VIP neurons from two animals.',
                 'Cross-validation scores used for selection are not unbiased performance estimates.',
                 'Frozen decoder transfer includes coordinate and scale drift; no alignment.',
                 'Bootstrap conditions on fitted decoders and does not capture training or hyperparameter-selection variability.'])
    with store.build('analyses',recipe,'VB-only logistic regression: refit versus retained decoders',
                     [dict(kind='analyses',id=PARENT)]) as (stage,aid):
        if stage is not None:
            shutil.copyfile(__file__,stage/'runner.py')
            tasks = [(str(store.root),e,parent['recipe']['reference'],str(stage)) for e in entries]
            with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
                list(pool.map(fit_epoch,tasks))
            metrics = score_all(stage)
            render(stage,metrics)
            write_json(stage/'index.json',dict(epochs=EPOCHS,panels=PANELS,eval_scores=len(metrics),
                selection_uses_eval=False,alignment=False,method='Logistic regression; no LDA models fitted or scored'))
    manifest = store.read('analyses',aid,verify=True)
    shutil.copytree(store.path('analyses',aid),args.export,dirs_exist_ok=True)
    result=dict(state='completed',analysis_id=aid,files_verified=len(manifest['files']),
                elapsed_seconds=time.monotonic()-started,export=str(args.export))
    write_json(args.work/'completed.json',result)
    print(json.dumps(result),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('store','work','export'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        parser.error('Authorized compute step required')
    if not 1 <= args.workers <= int(os.environ.get('SLURM_CPUS_PER_TASK','1')):
        parser.error('CPU budget exceeded')
    args.work.mkdir(parents=True,exist_ok=True)
    run(args)


if __name__=='__main__':
    main()
