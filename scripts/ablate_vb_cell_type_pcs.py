"""Pretrain-only PCA ablation and animal-validated LDA shrinkage on VB checkpoints."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time

import numpy as np
from scipy import linalg
from sklearn.model_selection import StratifiedKFold

from scripts.compare_vb_joint_spaces import PARENT, load
from scripts.decode_pretrain_eval_cell_types import TYPES, EPOCHS, make_cohorts, fit_decoder, write_csv
from scripts.compare_e10_cell_types import bootstrap_scores
from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

KS = (0, 1, 2, 4, 8, 16, 32, 64, 96, 128, 192)
ALPHAS = (.0001, .001, .01, .05, .1, .25, .5, .75, 1.)


def fit_pca(train_x):
    mean = train_x.mean(0)
    centered = train_x - mean
    values, vectors = linalg.eigh(centered.T @ centered / len(train_x))
    return mean, vectors[:, ::-1], np.maximum(values[::-1], 0)


def retained(dimension, k, removal):
    if not 0 <= k < dimension or removal not in ('top', 'bottom'):
        raise ValueError('Invalid ablation')
    return np.arange(k, dimension) if removal == 'top' else np.arange(dimension-k)


def residual_features(x, mean, vectors, k):
    # Preserve original coordinates, including the exact k=0 baseline. Auto
    # shrinkage standardizes coordinates internally and is not rotation invariant.
    return x.copy() if k == 0 else x - (x-mean) @ vectors[:, :k] @ vectors[:, :k].T


def animal_folds(labels, animals):
    subjects = np.unique(animals)
    genotypes = []
    for animal in subjects:
        values = np.unique(labels[animals == animal])
        if len(values) != 1:
            raise ValueError('Expected one genotype per animal')
        genotypes.append(values[0])
    splitter = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    assignment = np.full(len(labels), -1, dtype=int)
    for fold, (_, ids) in enumerate(splitter.split(subjects, genotypes)):
        assignment[np.isin(animals, subjects[ids])] = fold
    for fold in range(4):
        if set(labels[assignment == fold]) != set(TYPES):
            raise ValueError('Validation fold lacks a cell type')
        if set(animals[assignment == fold]) & set(animals[assignment != fold]):
            raise ValueError('Animal leakage')
    return assignment


def lda_grid(train_x, train_y, query_x, alphas=ALPHAS):
    """Equal-prior LDA; numerically matches sklearn numeric shrinkage.

    One eigendecomposition solves all strengths. No query labels are accepted.
    """
    means = np.stack([train_x[train_y == c].mean(0) for c in TYPES])
    covariance = np.zeros((train_x.shape[1], train_x.shape[1]))
    for c, mean in zip(TYPES, means):
        centered = train_x[train_y == c] - mean
        if len(centered) < 2:
            raise ValueError('Insufficient training class support')
        covariance += .5 * centered.T @ centered / len(centered)
    values, vectors = linalg.eigh(covariance)
    values = np.maximum(values, 0)
    alpha = np.asarray(alphas)
    denominators = values[:, None]*(1-alpha) + np.trace(covariance)/len(covariance)*alpha
    if np.any(denominators <= 0):
        raise ValueError('Degenerate covariance')
    weights = vectors @ ((vectors.T @ (means[1]-means[0]))[:, None] / denominators)
    bias = -.5 * (means[1]+means[0]) @ weights
    return query_x @ weights + bias, weights, bias


def balanced(labels, predictions):
    return np.mean([np.mean(predictions[labels == c] == c, axis=0) for c in TYPES], axis=0)


def tune(train_population, population_animals, labeled_x, labels, animals):
    """Inner animal CV excludes validation animals even from unsupervised PCA."""
    folds = animal_folds(labels, animals)
    oof = {(removal, k): np.empty((len(labels), len(ALPHAS)), dtype='<U3')
           for removal in ('top', 'bottom') for k in KS}
    for fold in range(4):
        validation = folds == fold
        heldout_animals = np.unique(animals[validation])
        pca_train = ~np.isin(population_animals, heldout_animals)
        mean, vectors, _ = fit_pca(train_population[pca_train])
        z = (labeled_x - mean) @ vectors
        for (removal, k), predicted in oof.items():
            ids = retained(z.shape[1], k, removal)
            scores, _, _ = lda_grid(z[~validation][:, ids], labels[~validation], z[validation][:, ids])
            predicted[validation] = np.array(TYPES)[(scores > 0).astype(int)]
    records, selected = [], {}
    for (removal, k), predictions in oof.items():
        scores = balanced(labels, predictions)
        # Fixed tie-break: strongest shrinkage among exactly tied OOF accuracies.
        best = int(np.flatnonzero(scores == scores.max())[-1])
        selected[removal, k] = best
        records.extend(dict(removal=removal, k=k, alpha=alpha, inner_balanced_accuracy=float(score),
                            selected_alpha=(a == best)) for a, (alpha, score) in enumerate(zip(ALPHAS, scores)))
    return selected, records, folds, oof


def evaluate(task):
    root, entry, reference, destination = task
    epoch = entry['epoch']
    folder = Path(destination)/f'E{epoch}'
    folder.mkdir()
    store = ArtifactStore(root)
    rows, x, payloads = load(store, entry, reference)
    cohort = make_cohorts(rows)['all_regions']
    train_all = np.array([r['split'] == 'pretrain' for r in rows])
    animals_all = np.array([r['subject_uid'] for r in rows])
    labeled = x[cohort['indices']]
    train = cohort['splits'] == 'pretrain'
    labels, animals = cohort['labels'], cohort['animals']
    selected, cv, folds, oof = tune(x[train_all], animals_all[train_all], labeled[train], labels[train], animals[train])
    mean, vectors, values = fit_pca(x[train_all])
    z = (labeled-mean) @ vectors
    predictions, heads, metrics = {}, {}, []
    # Independent selection of k for each direction-removal experiment, using
    # pretrain OOF labels only. Lowest k wins ties, then strongest shrinkage.
    selected_k = {}
    for removal in ('top', 'bottom'):
        candidates = [r for r in cv if r['removal'] == removal and r['selected_alpha']]
        selected_k[removal] = max(candidates, key=lambda r:(r['inner_balanced_accuracy'], -r['k']))['k']
    for removal in ('top', 'bottom'):
        for k in KS:
            ids = retained(x.shape[1], k, removal)
            a = selected[removal, k]
            scores, weights, bias = lda_grid(z[train][:, ids], labels[train], z[~train][:, ids], [ALPHAS[a]])
            key = f'{removal}_tuned_k{k}'
            predictions[key] = np.array(TYPES)[(scores[:, 0] > 0).astype(int)]
            w = vectors[:, ids] @ weights[:, 0]
            heads[key+'_coef'], heads[key+'_intercept'] = w, bias[0]-mean@w
            metrics.append(dict(epoch=epoch, method='tuned', removal=removal, k=k,
                retained_dimensions=len(ids), alpha=ALPHAS[a],
                inner_balanced_accuracy=float(balanced(labels[train], oof[removal,k][:,a])),
                cv_selected_k=(k == selected_k[removal]),
                variance_removed=float(1-values[ids].sum()/values.sum()), prediction_key=key))
    # Hold the k=0 pretrain-selected numeric strength fixed across top-PC removal.
    # This separates component removal from changes in the chosen shrinkage.
    fixed_alpha = ALPHAS[selected['top', 0]]
    for k in KS:
        ids = retained(x.shape[1], k, 'top')
        scores, weights, bias = lda_grid(z[train][:,ids],labels[train],z[~train][:,ids],[fixed_alpha])
        key = f'top_fixed_k{k}'
        predictions[key] = np.array(TYPES)[(scores[:,0]>0).astype(int)]
        w = vectors[:,ids] @ weights[:,0]
        heads[key+'_coef'], heads[key+'_intercept'] = w, bias[0]-mean@w
        metrics.append(dict(epoch=epoch,method='fixed',removal='top',k=k,
            retained_dimensions=len(ids),alpha=fixed_alpha,inner_balanced_accuracy='',cv_selected_k=False,
            variance_removed=float(values[:k].sum()/values.sum()),prediction_key=key))
    np.testing.assert_array_equal(predictions['top_fixed_k0'],predictions['top_tuned_k0'])
    # Original automatic-shrinkage decoder on top-PC residuals in original axes.
    for k in KS:
        residual = residual_features(labeled, mean, vectors, k)
        head, predicted = fit_decoder(residual[train], labels[train], residual[~train])
        key = f'top_auto_k{k}'
        predictions[key] = predicted
        projector = np.eye(x.shape[1])-vectors[:, :k]@vectors[:, :k].T
        w = projector @ head.coef_[0]
        heads[key+'_coef'] = w
        heads[key+'_intercept'] = head.intercept_[0]+mean@(head.coef_[0]-w)
        if k == 0:
            with np.load(store.path('analyses',PARENT)/'all_regions'/entry['label']/'predictions.npz') as old:
                np.testing.assert_array_equal(predicted, old['predictions'])
                np.testing.assert_array_equal(labels[~train], old['labels'])
                np.testing.assert_array_equal(animals[~train], old['animal'])
                np.testing.assert_array_equal(np.array([r['unit_uid'] for r in cohort['records']])[~train], old['unit_uid'])
        metrics.append(dict(epoch=epoch, method='auto', removal='top', k=k,
            retained_dimensions=x.shape[1]-k, alpha='auto', inner_balanced_accuracy='', cv_selected_k=False,
            variance_removed=float(values[:k].sum()/values.sum()), prediction_key=key))
    intervals, differences = bootstrap_scores(labels[~train], animals[~train], predictions)
    baseline = float(balanced(labels[~train], predictions['top_auto_k0']))
    for record in metrics:
        key = record['prediction_key']; predicted = predictions[key]
        record.update(balanced_accuracy=float(balanced(labels[~train], predicted)),
                      bootstrap_low=intervals[key][0], bootstrap_high=intervals[key][1],
                      sst_recall=float(np.mean(predicted[labels[~train]=='Sst']=='Sst')),
                      vip_recall=float(np.mean(predicted[labels[~train]=='Vip']=='Vip')),
                      delta_original=float(balanced(labels[~train], predicted))-baseline)
        np.testing.assert_array_equal(np.array(TYPES)[(labeled[~train]@heads[key+'_coef']+heads[key+'_intercept']>0).astype(int)],predicted)
    np.savez_compressed(folder/'predictions.npz', labels=labels[~train], animal=animals[~train],
        unit_uid=np.array([r['unit_uid'] for r in cohort['records']])[~train], **predictions)
    np.savez_compressed(folder/'heads.npz', pca_mean=mean, pca_vectors=vectors, pca_eigenvalues=values, **heads)
    np.savez_compressed(folder/'inner_oof.npz', labels=labels[train], animals=animals[train], folds=folds,
                        **{f'{direction}_k{k}':p for (direction,k),p in oof.items()})
    write_json(folder/'provenance.json', dict(entry=entry, payloads=payloads, selected_k=selected_k))
    for record in cv: record['epoch'] = epoch
    differences = [dict(epoch=epoch, **record) for record in differences]
    print(f'COMPLETED E{epoch}: selected k {selected_k}', flush=True)
    return metrics, cv, differences


def render(stage, metrics):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharex=True, sharey=True)
    for ax, epoch in zip(axes.flat, EPOCHS):
        for method, removal, label, color in (('auto','top','Remove top PCs: original auto LDA','#999999'),
                ('tuned','top','Remove top PCs: tuned shrinkage','#2878b5'),
                ('fixed','top','Remove top PCs: fixed k=0 shrinkage','#7b5ca5'),
                ('tuned','bottom','Remove bottom PCs: tuned shrinkage','#d88b25')):
            rs = sorted([r for r in metrics if r['epoch']==epoch and r['method']==method and r['removal']==removal],key=lambda r:r['k'])
            ax.plot(KS, [100*r['balanced_accuracy'] for r in rs], marker='o',ls='--' if method=='fixed' else '-', color=color, label=label, markersize=4)
            chosen = [r for r in rs if r['cv_selected_k']]
            for r in chosen:
                ax.scatter(r['k'], 100*r['balanced_accuracy'], marker='*', s=200, color=color, edgecolor='black', zorder=4)
        ax.axhline(50, color='#bbbbbb', ls=':')
        ax.set(title=f'Epoch {epoch}', xscale='symlog', xlim=(-.1,210), ylim=(30,100), xticks=(0,2,8,32,128))
        ax.set_xticklabels(('0','2','8','32','128'))
        ax.grid(axis='y', alpha=.2); ax.spines[['top','right']].set_visible(False)
    for ax in axes[:,0]: ax.set_ylabel('Eval balanced accuracy (%)')
    for ax in axes[-1]: ax.set_xlabel('Number of principal components removed')
    fig.suptitle('VB-only embeddings: does removing dominant directions help cell-type decoding?', fontsize=15)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.055),ncols=2,fontsize=9)
    fig.text(.5,.018,'All regions; same 212 eval neurons / 5 animals. Stars: k selected using pretrain animal CV only.\n'
             'PCA refit within each validation fold; final PCA uses pretrain neurons only. Curves are exploratory; no eval-label tuning.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.11,1,.95))
    for ext in ('png','pdf','svg'): fig.savefig(stage/f'pca_ablation.{ext}',dpi=180)
    plt.close(fig)


def run(args):
    start = time.monotonic(); store = ArtifactStore(args.store)
    parent = store.read('analyses', PARENT, verify=True)
    entries = [e for e in parent['recipe']['models'] if e['variant']=='VB-only 10.5M']
    if sorted(e['epoch'] for e in entries) != list(EPOCHS): raise ValueError('Missing checkpoints')
    recipe = dict(operation='vb_cell_type_pc_ablation_v2', parent=PARENT, models=entries, k=KS, alphas=ALPHAS,
        pca='Unscaled centered embeddings; all pretrain neurons. Inner PCA excludes all neurons from held-out validation animals.',
        selection='4 stratified animal folds in pretrain; pooled OOF balanced accuracy. Strongest alpha then smallest k break ties. Fixed external eval split.',
        decoder='Equal-prior LDA with numeric isotropic shrinkage in retained PC coordinates. Original auto LDA on top-PC residuals in original coordinates is a separate baseline.',
        controls='Remove bottom PCs at matched dimensionality; hold k=0 numeric shrinkage fixed across top removal; exact original k=0 prediction reproduction.',
        uncertainty='2000 paired eval-animal bootstrap draws within cell type, conditional on fitted heads; curves exploratory, no multiplicity adjustment.',
        runner_sha256=file_digest(__file__), implementation=implementation_stamp())
    with store.build('analyses',recipe,'VB-only PCA ablation with pretrain-animal-validated LDA',[dict(kind='analyses',id=PARENT)]) as (stage, aid):
        if stage is not None:
            shutil.copyfile(__file__,stage/'runner.py')
            metrics, cv, differences = [], [], []
            with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
                futures = [pool.submit(evaluate,(str(store.root),e,parent['recipe']['reference'],str(stage))) for e in entries]
                for count, future in enumerate(as_completed(futures),1):
                    m,c,d = future.result(); metrics.extend(m); cv.extend(c); differences.extend(d)
                    write_json(args.work/'status.json',dict(state='running',completed_epochs=count,total_epochs=6))
            metrics.sort(key=lambda r:(r['epoch'],r['method'],r['removal'],r['k']))
            write_csv(stage/'metrics.csv',metrics); write_csv(stage/'inner_cv.csv',cv)
            write_csv(stage/'paired_differences.csv',differences)
            render(stage,metrics)
            write_json(stage/'index.json',dict(epochs=EPOCHS,cohort='all_regions',eval_neurons=212,eval_animals=5,
                caveats=['Post-hoc analysis of an already inspected eval set; not an untouched confirmatory test.',
                         'Only 30 VIP pretrain neurons across eight animals; 14 VIP eval neurons across two animals.',
                         'Top PCs describe variance, not cell-type importance. Improvement cannot establish additional information.',
                         'Automatic shrinkage and numeric isotropic shrinkage have different covariance targets.',
                         'Encoder pretraining included inner validation animals without labels; encoder is frozen for this probe analysis.']))
    store.read('analyses',aid,verify=True)
    shutil.copytree(store.path('analyses',aid),args.export,dirs_exist_ok=True)
    result=dict(state='completed',analysis_id=aid,elapsed_seconds=time.monotonic()-start,export=str(args.export))
    for path in (args.work/'status.json',args.work/'completed.json',args.export/'completed.json'): write_json(path,result)
    print(json.dumps(result),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('store','work','export'): parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'): parser.error('Authorized compute step required')
    if not 1<=args.workers<=int(os.environ.get('SLURM_CPUS_PER_TASK','1')): parser.error('CPU budget exceeded')
    args.work.mkdir(parents=True,exist_ok=True)
    write_json(args.work/'status.json',dict(state='running',completed_epochs=0,total_epochs=6))
    try: run(args)
    except Exception as error:
        write_json(args.work/'status.json',dict(state='failed',error=f'{type(error).__name__}: {error}'))
        raise


if __name__ == '__main__': main()
