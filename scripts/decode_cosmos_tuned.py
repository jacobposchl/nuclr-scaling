"""Four inductive encoders: fixed and animal-CV-tuned multiclass logistic readouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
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
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from scripts.decode_pretrain_eval_cosmos import fit_pairs
from scripts.decode_pretrain_eval_regions import load_collection, score_decoder, write_csv, CONTROL, EPOCHS
from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json

PARENT = 'fa4244e993c602b11decd2f8fa8731b6a59b39129de1f0d7c577842a28c58be3'
CS = (.001, .01, .1, 1., 10.)
SCALINGS = ('raw', 'standard')
VARIANTS = (('Joint 42M', '#2878B5'), ('Joint 10.5M', '#148D78'),
            ('VB-only 10.5M', '#D88B25'), ('IBL-only 10.5M', '#7B5CA5'))


def macro(truth, predicted, nclasses):
    true_count = np.bincount(truth, minlength=nclasses)
    pred_count = np.bincount(predicted, minlength=nclasses)
    tp = np.bincount(truth[truth == predicted], minlength=nclasses)
    return float(np.mean(np.divide(2 * tp, true_count + pred_count,
        out=np.zeros(nclasses, dtype=float), where=(true_count + pred_count) > 0)))


def tune_offsets(scores, truth, passes=3, bound=4.):
    """Exact coordinate sweeps over class logit offsets, bounded to [-4,4].

    Each coordinate switches rows from their best other class to this class.
    Prefix counts give the macro-F1 at every distinct switch in O(K*N log N).
    Only a strict improvement is accepted, making ties retain the current rule.
    """
    n, k = scores.shape
    if not np.isfinite(scores).all() or set(truth) != set(range(k)):
        raise ValueError('Invalid out-of-fold scores or missing classes')
    offsets = np.zeros(k)
    best = macro(truth, scores.argmax(1), k)
    counts = np.bincount(truth, minlength=k)
    for _ in range(passes):
        changed = False
        for c in range(k):
            other = scores + offsets
            other[:, c] = -np.inf
            competitor = other.argmax(1)
            margins = other[np.arange(n), competitor] - scores[:, c]
            order = np.argsort(margins, kind='stable')
            yy, pp, mm = truth[order], competitor[order], margins[order]
            initial = np.bincount(pp, minlength=k)
            prefix = np.arange(n + 1)
            objective = np.zeros(n + 1)
            for j in range(k):
                predicted = initial[j] - np.r_[0, np.cumsum(pp == j)]
                tp = int(np.sum((pp == j) & (yy == j))) - np.r_[0, np.cumsum((pp == j) & (yy == j))]
                if j == c:
                    predicted += prefix
                    tp += np.r_[0, np.cumsum(yy == j)]
                objective += np.divide(2 * tp, counts[j] + predicted,
                    out=np.zeros(n + 1), where=counts[j] + predicted > 0) / k
            unique = np.unique(mm)
            candidates = np.r_[-bound, (unique[:-1] + unique[1:]) / 2, bound]
            candidates = candidates[(candidates >= -bound) & (candidates <= bound)]
            values = objective[np.searchsorted(mm, candidates, side='left')]
            idx = int(np.argmax(values))
            if values[idx] > best + 1e-12:
                proposed = offsets.copy(); proposed[c] = candidates[idx]
                actual = macro(truth, (scores + proposed).argmax(1), k)
                if actual > best + 1e-12:
                    offsets, best, changed = proposed, actual, True
        if not changed:
            break
    return offsets, best


def animal_folds(labels, animals):
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    result = np.full(len(labels), -1, dtype=np.int8)
    for fold, (train, val) in enumerate(splitter.split(np.zeros(len(labels)), labels, animals)):
        if set(animals[train]) & set(animals[val]):
            raise ValueError('CV animal leakage')
        if set(labels[train]) != set(labels) or set(labels[val]) != set(labels):
            raise ValueError('CV fold missing a class')
        result[val] = fold
    if np.any(result < 0):
        raise ValueError('Incomplete folds')
    return result


def new_head(C, warm=False):
    return LogisticRegression(C=C, solver='newton-cg', class_weight='balanced',
                              max_iter=1000, warm_start=warm)


def fit_head(head, x, y):
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        head.fit(x, y)
    if head.n_iter_.max() >= head.max_iter:
        raise RuntimeError('Iteration limit')
    return head


class Readout:
    def __init__(self, classes, weights, intercept, offsets):
        self.classes_, self.weights, self.intercept, self.offsets = classes, weights, intercept, offsets

    def decision_function(self, x):
        return np.asarray(x, dtype=np.float64) @ self.weights.T + self.intercept + self.offsets

    def predict(self, x):
        return self.classes_[self.decision_function(x).argmax(1)]

    def predict_proba(self, x):
        # Softmax of adjusted logits is saved for reproducibility, not calibration.
        z = self.decision_function(x); z -= z.max(1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(1, keepdims=True)


def fit_tuned(x, y, animals, folder, tag):
    folder.mkdir(parents=True)
    classes, yy = np.unique(y, return_inverse=True)
    fold = animal_folds(y, animals)
    x = np.asarray(x, dtype=np.float64)
    grid, winner = [], None
    for scaling in SCALINGS:
        oof = {c: np.full((len(y), len(classes)), np.nan) for c in CS}
        for f in range(3):
            a, b = fold != f, fold == f
            scaler = StandardScaler(with_mean=scaling == 'standard', with_std=scaling == 'standard')
            train = scaler.fit_transform(x[a]); val = scaler.transform(x[b])
            head = new_head(CS[0], warm=True)
            for c in CS:
                head.set_params(C=c); fit_head(head, train, y[a])
                np.testing.assert_array_equal(head.classes_, classes)
                oof[c][b] = head.decision_function(val)
            print(f'CV_FOLD {tag} {scaling} {f + 1}/3', flush=True)
        for c in CS:
            offsets, score = tune_offsets(oof[c], yy)
            rec = dict(scaling=scaling, C=c, oof_macro_f1=score,
                       oof_without_offsets=macro(yy, oof[c].argmax(1), len(classes)))
            grid.append(rec)
            # Fixed tie-break: lower C, then raw scaling. No eval results used.
            key = (score, -c, scaling == 'raw')
            if winner is None or key > winner['key']:
                winner = dict(key=key, **rec, offsets=offsets, oof=oof[c].copy())
        print(f'CV_SCALING {tag} {scaling} best={max(r["oof_macro_f1"] for r in grid):.4f}', flush=True)
    scaling, c = winner['scaling'], winner['C']
    scaler = StandardScaler(with_mean=scaling == 'standard', with_std=scaling == 'standard')
    head = fit_head(new_head(c), scaler.fit_transform(x), y)
    mean = scaler.mean_ if scaling == 'standard' else np.zeros(x.shape[1])
    scale = scaler.scale_ if scaling == 'standard' else np.ones(x.shape[1])
    weights = head.coef_ / scale
    bias = head.intercept_ - weights @ mean
    model = Readout(classes, weights, bias, winner['offsets'])
    np.testing.assert_allclose(model.decision_function(x[:100]),
        head.decision_function(scaler.transform(x[:100])) + winner['offsets'], atol=1e-9)
    np.savez_compressed(folder/'decoder.npz', classes=classes, raw_coef=weights, raw_intercept=bias,
        offsets=winner['offsets'], scaler_mean=mean, scaler_scale=scale, coef=head.coef_, intercept=head.intercept_,
        iterations=head.n_iter_)
    np.savez_compressed(folder/'selected_oof.npz', classes=classes, labels=y, animals=animals,
        folds=fold, logits=winner['oof'], offsets=winner['offsets'])
    write_csv(folder/'cv_grid.csv', grid)
    parameters = dict(scaling=scaling, C=c, offsets=winner['offsets'].tolist(),
        oof_macro_f1=winner['oof_macro_f1'], classifier=head.get_params(), objective='pooled OOF macro-F1',
        folds='3 StratifiedGroupKFold folds by training animal; seed 42',
        probabilities='softmax of offset-adjusted logits; not calibrated probabilities')
    write_json(folder/'parameters.json', parameters)
    return model, parameters


def evaluate(task):
    root, entry, reference, plan_path, stage, work = task
    start = time.monotonic()
    store = ArtifactStore(root)
    rows, x, pooling, payloads = load_collection(store, entry, with_embeddings=entry['label'] != CONTROL)
    if dict(rows=digest(rows), pooling=digest(pooling)) != reference:
        raise ValueError('Cohort or pooling mismatch')
    if entry['label'] == CONTROL:
        x = np.array([[r['firing_rate_hz']] for r in rows])
    if x.shape != (len(rows), entry['dimension']):
        raise ValueError('Embedding dimensions differ')
    stage = Path(stage); plan = json.loads(Path(plan_path).read_text())
    if entry['variant'] == 'Joint 10.5M':
        regular = fit_pairs(x, rows, plan, entry, stage/'regular', 'logreg')
    else:
        origin = store.path('analyses', PARENT)/entry['label']
        shutil.copytree(origin, stage/'regular'/entry['label'])
        regular = []
        for dataset in ('VB', 'IBL'):
            regular.append(json.loads((origin/dataset/'eval/metrics.json').read_text()))
            with np.load(origin/dataset/'decoder.npz') as head, np.load(origin/dataset/'eval/predictions.npz') as pred:
                indices = np.array(plan['targets'][dataset]['indices'])
                actual = head['classes'][(np.asarray(x[indices], dtype=np.float64) @ head['raw_coef'].T + head['raw_intercept']).argmax(1)]
                np.testing.assert_array_equal(actual, pred['predictions'])
    records = [dict(**{k:v for k,v in r.items() if k not in ('decoder','iterations','macro_f1_fixed_10')},
                    mode='regular', selected_scaling='standard', selected_C=1., oof_macro_f1=None) for r in regular]
    for dataset in ('VB', 'IBL'):
        indices = np.array(plan['training'][dataset]['indices'])
        y = np.array([plan['labels'][i] for i in indices])
        animals = np.array([rows[i]['subject_uid'] for i in indices])
        folder = stage/'tuned'/entry['label']/dataset
        model, params = fit_tuned(x[indices], y, animals, folder, f'{entry["label"]}/{dataset}')
        rec = score_decoder(model, x, rows, plan, dataset, dataset, folder/'eval', entry)
        rec.update(mode='tuned', selected_scaling=params['scaling'], selected_C=params['C'],
                   oof_macro_f1=params['oof_macro_f1'])
        records.append(rec)
        write_json(Path(work)/(entry['label']+'.json'), dict(state='running', dataset_complete=dataset,
                   elapsed_seconds=time.monotonic()-start, records=records))
    write_json(stage/'tuned'/entry['label']/'provenance.json', dict(entry=entry, payloads=payloads))
    write_json(Path(work)/(entry['label']+'.json'), dict(state='completed',
               elapsed_seconds=time.monotonic()-start, records=records))
    print(f'COMPLETE {entry["label"]} elapsed={time.monotonic()-start:.1f}s', flush=True)
    return records


def render(stage, records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scripts.decoding_plot_style import label_peaks
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,'svg.fonttype':'none'})
    for metric, title in (('macro_f1', 'Macro-F1 (%)'), ('balanced_accuracy', 'Balanced accuracy (%)')):
        fig, axes = plt.subplots(2, 2, figsize=(12.5, 9), sharex=True, sharey='col')
        fig.subplots_adjust(left=.08, right=.98, bottom=.14, top=.86, hspace=.32, wspace=.22)
        for col, dataset in enumerate(('VB','IBL')):
            all_values = [100*r[metric] for r in records if r['eval_dataset'] == dataset and r['model'] != CONTROL]
            low = max(0, 5*np.floor((min(all_values)-4)/5)); high = min(100, 5*np.ceil((max(all_values)+6)/5))
            for row, mode in enumerate(('regular','tuned')):
                ax = axes[row,col]; curves = []
                selected = [r for r in records if r['eval_dataset'] == dataset and r['mode'] == mode]
                for variant, color in VARIANTS:
                    group = sorted([r for r in selected if r['encoder'] == variant], key=lambda r:r['epoch'])
                    if [r['epoch'] for r in group] != list(EPOCHS):
                        raise ValueError('Missing checkpoint')
                    ys = [100*r[metric] for r in group]
                    ax.plot(EPOCHS, ys, color=color, label=variant, lw=2.2, marker='o', ms=5, mec='white', mew=.6)
                    curves.append(dict(x=EPOCHS,y=ys,color=color))
                rate = next(r for r in selected if r['model'] == CONTROL)
                value = 100*rate[metric]
                ax.text(.02,.025,f'Rate-only: {value:.1f}%'+(' (below axis)' if value < low else ''),
                        transform=ax.transAxes,fontsize=8.5,color='#777777')
                if low <= value <= high: ax.axhline(value, color='#999999', ls='--', lw=1)
                ax.set(xlim=(4,31),xticks=EPOCHS,ylim=(low,high),ylabel=title)
                if row == 1: ax.set_xlabel('Pretraining epoch')
                ax.set_title(('Regular logreg · standardized, C = 1' if row == 0 else 'Tuned logreg · scaling + C + thresholds'),fontsize=11,pad=14)
                ax.grid(axis='y',color='#E8E8E8'); ax.set_axisbelow(True)
                ax.spines[['top','right']].set_visible(False)
                ax.spines[['left','bottom']].set_color('#AAAAAA')
                label_peaks(ax,curves)
            axes[0,col].text(.5,1.20,f'{dataset} regions · {5 if dataset == "VB" else 10} broad classes',
                                    transform=axes[0,col].transAxes,ha='center',fontsize=15)
        handles, labels = axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.055),ncols=4,frameon=False,fontsize=10)
        fig.text(.5,.017,'Inductive evaluation on held-out animals. Tuning uses three-fold training-animal CV only.\n'
                 'Multiclass thresholds are per-region logit offsets selected for macro-F1; both rows use class-balanced logistic regression.',
                 ha='center',fontsize=8.5)
        for ext in ('png','pdf','svg'):
            fig.savefig(stage/f'cosmos_four_variants_{metric}.{ext}',dpi=200,facecolor='white')
        plt.close(fig)


def run(args):
    start = time.monotonic(); store = ArtifactStore(args.store)
    parent = store.read('analyses', PARENT, verify=True)
    entries = parent['recipe']['models'] + [dict(e,variant='Joint 10.5M',dimension=256)
        for e in json.loads(args.collections.read_text())]
    if len(entries) != 24 or len({e['collection_id'] for e in entries}) != 24:
        raise ValueError('Expected 24 unique checkpoints')
    origin = store.path('analyses', PARENT)
    recipe = dict(operation='cosmos_four_variants_fixed_and_tuned_logreg_v1',parent=PARENT,
        models=entries,reference=parent['recipe']['reference'],C_grid=CS,scalings=SCALINGS,
        cv='StratifiedGroupKFold(3,shuffle=True,random_state=42); grouped by pretraining animal',
        threshold='Per-class additive logit offsets bounded [-4,4], three deterministic coordinate sweeps, zero initialized',
        objective='Pooled training OOF macro-F1; scaling/C/offsets selected jointly; ties lower C then raw',
        estimator='Class-balanced LogisticRegression L2 newton-cg tol=1e-4 max_iter=1000; warm-start ascending C within CV only',
        heldout='Untouched eval animals, original same-dataset Cosmos classes; refit selected estimator on all pretraining neurons',
        regular='Reuse and validate previous fixed heads; fit new Joint 10.5M with identical StandardScaler+C=1 protocol',
        limitations='Single encoder seed; approximate bounded coordinate search, no uncertainty for tuning selection. Not paper replication.',
        runner_sha256=file_digest(__file__),implementation=implementation_stamp())
    with store.build('analyses',recipe,'Four inductive encoders: fixed and tuned Cosmos logistic regression',
                     [dict(kind='analyses',id=PARENT)]) as (stage,aid):
        if stage is not None:
            shutil.copyfile(__file__,stage/'runner.py')
            for name in ('plan.json','coverage.csv','cohort.csv','mapping.json'):
                shutil.copyfile(origin/name,stage/name)
            # Start the expensive 512-dimensional models first.
            rate = dict(entries[0],label=CONTROL,variant=CONTROL,epoch=0,dimension=1)
            tasks = [(str(store.root),e,recipe['reference'],str(stage/'plan.json'),str(stage),str(args.work))
                     for e in entries+[rate]]
            records = []
            with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
                futures = [pool.submit(evaluate,t) for t in tasks]
                for number,f in enumerate(as_completed(futures),1):
                    records.extend(f.result())
                    write_json(args.work/'status.json',dict(state='running',complete=number,total=25))
            records.sort(key=lambda r:(r['mode'],r['eval_dataset'],r['encoder'],r['epoch']))
            write_csv(stage/'metrics.csv',records)
            render(stage,records)
            write_json(stage/'index.json',dict(checkpoints=24,embedding_readouts=96,rate_readouts=4,
                        metrics=100,fold_count=3,regular_parent=PARENT))
    manifest = store.read('analyses',aid,verify=True)
    shutil.copytree(store.path('analyses',aid),args.export,dirs_exist_ok=True)
    result = dict(state='completed',analysis_id=aid,path=str(store.path('analyses',aid)),
        export=str(args.export),files_verified=len(manifest['files']),elapsed_seconds=time.monotonic()-start)
    write_json(args.work/'completed.json',result);write_json(args.work/'status.json',result)
    print(json.dumps(result),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('store','collections','work','export'): parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--workers',type=int,default=8)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'): parser.error('Authorized compute step required')
    if not 1 <= args.workers <= int(os.environ.get('SLURM_CPUS_PER_TASK','1')): parser.error('CPU budget exceeded')
    args.work.mkdir(parents=True,exist_ok=True)
    run(args)
