"""E10 VC: three-source shared linear structure and held-out joint remainder."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
from src.artifacts.lifecycle import resolve_path
import shutil
import time

import numpy as np
from scipy import linalg

from scripts.compare_e10_visual_regions import read_dataset
from scripts.compare_vc_embedding_similarity import linear_cka, write_csv
from scripts.residualize_joint_vc_embeddings import group_folds, ridge_path, variance_metrics, bootstrap_metrics
from src.artifacts.store import ArtifactStore, digest, file_digest, write_json

NAMES = ('VB-only', 'VC-only', 'IBL-only', 'Joint')
DATASET = 'allen_visual_coding'
THRESHOLDS = (.8, .9, .95)
CCA_RIDGE = .001
MAP_RIDGE = .01
PAIRS = ((0, 1), (0, 2), (1, 2))


def fit_shared(views):
    """Regularized SUMCOR directions; joint target is deliberately not an input.

    Solve a symmetric block cross-covariance eigenproblem in whitened coordinates.
    Normalize each view's corresponding scores to unit training variance.
    """
    if len(views) != 3 or len({x.shape for x in views}) != 1:
        raise ValueError('Expected three equally shaped matched views')
    means = [x.mean(0) for x in views]
    centered = [x - m for x, m in zip(views, means)]
    n, p = centered[0].shape
    covs = [x.T @ x / n for x in centered]
    whiteners = []
    for cov in covs:
        values, vectors = linalg.eigh(cov)
        penalty = CCA_RIDGE * np.trace(cov) / p
        if penalty <= 0:
            raise ValueError('Degenerate view')
        whiteners.append((vectors / np.sqrt(np.maximum(values, 0) + penalty)) @ vectors.T)
    block = np.zeros((3*p, 3*p))
    for i, j in PAIRS:
        cross = whiteners[i] @ (centered[i].T @ centered[j] / n) @ whiteners[j]
        block[i*p:(i+1)*p, j*p:(j+1)*p] = cross
        block[j*p:(j+1)*p, i*p:(i+1)*p] = cross.T
    vals, vectors = linalg.eigh(block, subset_by_index=(2*p, 3*p-1))
    vectors, vals = vectors[:, ::-1], vals[::-1]
    maps = []
    for i in range(3):
        w = whiteners[i] @ vectors[i*p:(i+1)*p]
        w /= np.sqrt(np.maximum(np.sum(w * (covs[i] @ w), axis=0), 1e-30))
        maps.append(w)
    return dict(means=np.array(means), maps=np.array(maps), eigenvalues=vals)


def scores(model, views, k=None):
    return [(x-m) @ w[:, :k] for x, m, w in zip(views, model['means'], model['maps'])]


def correlations(x, y):
    x, y = x-x.mean(0), y-y.mean(0)
    den = np.sqrt(np.sum(x*x, axis=0) * np.sum(y*y, axis=0))
    return np.divide(np.sum(x*y, axis=0), den, out=np.zeros(x.shape[1]), where=den > 1e-20)


def rank_curves(views, animals):
    folds = group_folds(animals, 3, 123)
    curves = []
    for f in range(3):
        train, val = folds != f, folds == f
        model = fit_shared([x[train] for x in views])
        z = scores(model, [x[val] for x in views])
        curves.append([correlations(z[i], z[j]) for i, j in PAIRS])
    return np.asarray(curves)


def choose_rank(curves, threshold):
    # Every source pair must agree; two-view-only axes do not qualify.
    minimum = curves.mean(axis=0).min(axis=0)
    below = np.flatnonzero(minimum < threshold)
    return int(below[0]) if len(below) else len(minimum)


def fit_map(z, target):
    if z.shape[1] == 0:
        return np.zeros((0, target.shape[1])), target.mean(0)
    _, w, b = next(ridge_path(z, target, alphas=(MAP_RIDGE,)))
    return w, b


def fold_task(task):
    cache, output, fold = task
    cache, output = Path(cache), Path(output)
    views = [np.load(cache / f'{i}.npy') for i in range(3)]
    joint = np.load(cache / '3.npy')
    animals, folds = np.load(cache / 'animals.npy'), np.load(cache / 'folds.npy')
    train, test = folds != fold, folds == fold
    assert not set(animals[train]) & set(animals[test])
    a, b = [x[train].astype(float) for x in views], [x[test].astype(float) for x in views]
    curves = rank_curves(a, animals[train])
    model = fit_shared(a)
    za, zb = scores(model, a), scores(model, b)
    folder = output / f'fold_{fold}'
    folder.mkdir()
    np.savez(folder / 'shared_model.npz', **model, rank_validation=curves,
             test_indices=np.flatnonzero(test), train_indices=np.flatnonzero(train))
    records = []
    for threshold in THRESHOLDS:
        k = choose_rank(curves, threshold)
        source = sum(z[:, :k] for z in za) / 3
        query = sum(z[:, :k] for z in zb) / 3
        w, bias = fit_map(source, joint[train].astype(float))
        pred = query @ w + bias
        np.savez(folder / f'rho_{threshold}.npz', rank=k, w=w, bias=bias, prediction=pred)
        records.append(dict(fold=fold, threshold=threshold, rank=k,
                            train_animals=len(set(animals[train])), test_animals=len(set(animals[test])),
                            test_neurons=int(test.sum()), **variance_metrics(joint[test], joint[test]-pred)))
        print(f'FOLD {fold} threshold={threshold} shared_rank={k}', flush=True)
    # Unrestricted union is a ceiling comparison, not the shared-space definition.
    w, bias = fit_map(np.column_stack(a), joint[train].astype(float))
    np.savez(folder / 'union.npz', w=w, bias=bias, prediction=np.column_stack(b) @ w+bias)
    return records


def render(folder, matrix, records, n, animals):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10.5, 'pdf.fonttype':42, 'svg.fonttype':'none'})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), gridspec_kw={'width_ratios':[1.2, 1.3]})
    ax = axes[0]
    im = ax.imshow(matrix, vmin=0, vmax=1, cmap='Blues')
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f'{matrix[i,j]:.2f}', ha='center', va='center',
                    color='white' if matrix[i,j] > .65 else '#222222')
    ax.set_xticks(range(4), NAMES, fontsize=10); ax.set_yticks(range(4), NAMES)
    ax.set_title('A   Similarity across encoders', loc='left', fontweight='bold', pad=15, fontsize=12)
    fig.colorbar(im, ax=ax, shrink=.78, label='Linear CKA')
    ax = axes[1]
    for i, r in enumerate(records):
        val = 100*r['residual_variance_fraction']
        low, high = 100*r['residual_variance_fraction_ci_low'], 100*r['residual_variance_fraction_ci_high']
        ax.bar(i, val, color='#2879B9' if r['threshold'] == .9 else '#9CBBD4', width=.6)
        ax.vlines(i, low, high, color='#333333'); ax.hlines([low,high], i-.06, i+.06, color='#333333')
        ax.text(i, max(high,val)+2, f'{val:.1f}%', ha='center', fontweight='bold')
        ax.text(i, 3, f'{min(r["ranks"])}–{max(r["ranks"])} axes', ha='center', fontsize=9)
    ax.set_xticks(range(3), ['0.80', '0.90\n(primary)', '0.95'])
    ax.set(xlabel='Required correlation for shared axes\n(all three source pairs)', ylabel='Joint variance remaining (%)')
    ax.set_ylim(0, max(105, max(100*r['residual_variance_fraction_ci_high']+10 for r in records)))
    ax.set_title('B   After removing shared structure', loc='left', fontweight='bold', pad=15, fontsize=12)
    ax.spines[['top','right']].set_visible(False); ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
    fig.suptitle('VC neurons · E10 · Joint 10.5M', fontsize=15, fontweight='bold')
    fig.text(.5, .025, f'{n:,} matched positive-rate neurons · {animals} animals · five animal-held-out mapping folds\n'
             'Shared space excludes joint; rank selected within training animals. VC-only and joint pretrained on VC.\n'
             '95% animal-bootstrap intervals conditional on fitted maps. Linear sharing; CKA is not a fraction of information.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0,.15,1,.94))
    for ext in ('png','pdf','svg'):
        fig.savefig(folder / f'vc_three_view_shared.{ext}', dpi=190, facecolor='white')
    plt.close(fig)


def run(args):
    start = time.monotonic(); store = ArtifactStore(args.store)
    project = args.store.resolve().parent
    all_entries = json.loads(resolve_path(args.store / '.working/extraction/pretrain-three-variants-all-epochs-20261202/collections.json', root=args.store).read_text())
    joint_entries = json.loads(resolve_path(args.store / '.working/extraction/joint10m-pretrain537-all-epochs-20261203/collections.json', root=args.store).read_text())
    entries = [next(e for e in all_entries if e['label']=='NuCLR-VB-pretrain88-10M-E10'),
               dict(label='NuCLR-VC-only-E10',epoch=10,collection_id='913e2fb43dedd68d566ccdc989c65444cfa6c0fd8fc0feca486d17ec1864034f'),
               next(e for e in all_entries if e['label']=='NuCLR-IBL-pretrain391-10M-E10'),
               next(e for e in joint_entries if e['epoch']==10)]
    args.work.mkdir(parents=True, exist_ok=True)
    cache=args.work/'cache'; cache.mkdir(exist_ok=True)
    arrays, provenance, reference, pools = [], [], None, None
    for entry in entries:
        manifest=store.read('collections',entry['collection_id'],verify=False)
        rows,x,pooling,payloads=read_dataset(store,dict(entry,recipe=manifest['recipe']),DATASET)
        order=np.argsort([r['unit_uid'] for r in rows]); rows=[rows[i] for i in order]; x=x[order]
        semantic=[{k:v for k,v in row.items() if k!='split'} for row in rows]
        pooling=sorted(pooling,key=lambda p:p['session'])
        if reference is None: reference,pools=semantic,pooling
        elif semantic!=reference or pooling!=pools:
            raise ValueError('Models differ in neuron metadata or pooling windows (ignoring partition labels only)')
        if x.shape!=(len(rows),256):raise ValueError('Expected 10.5M encoders with 256D outputs')
        arrays.append(x)
        provenance.append(dict(collection_id=entry['collection_id'],payloads=payloads))
        print('LOADED '+entry['label'],flush=True)
    selected=np.array([i for i,r in enumerate(reference) if r['firing_rate_hz']>0])
    rows=[reference[i] for i in selected]; arrays=[x[selected] for x in arrays]
    animals=np.array([r['subject_uid'] for r in rows]); folds=group_folds(animals,5,42)
    for i,x in enumerate(arrays):np.save(cache/f'{i}.npy',x)
    np.save(cache/'animals.npy',animals);np.save(cache/'folds.npy',folds)
    matrix=np.array([[linear_cka(x,y) for y in arrays] for x in arrays])
    if not np.allclose(matrix,matrix.T) or not np.allclose(np.diag(matrix),1):raise ValueError('Invalid CKA matrix')
    recipe=dict(operation='vc_three_view_shared_e10_v1',models=entries,dataset=DATASET,
                reference=digest(reference),pooling=digest(pools),cohort='All paired positive-rate VC neurons, all regions',
                method='Three-view whitened block off-diagonal covariance eigenproblem (regularized SUMCOR); per-view unit-variance scores; joint excluded.',
                shared_rank='Leading prefix whose minimum across three mean inner-validation pairwise correlations reaches threshold.',
                thresholds=THRESHOLDS,primary_threshold=.9,cca_ridge=CCA_RIDGE,
                joint_map='Ridge from mean of three paired source scores; training intercept; fixed variance-relative penalty.',map_ridge=MAP_RIDGE,
                folds='Five animal outer folds; three training-animal inner folds select rank. Seed 42 outer, 123 inner.',
                uncertainty='10000 animal bootstrap resamples of out-of-fold predictions, conditional on fitted maps.',
                score='Pooled OOF centered residual variance / centered joint variance; also report SSE/TSS and R2.',
                caveats=['VC-only and joint saw VC during encoder training; heldout refers to mapping, not encoder.',
                         'VB-only and IBL-only did not pretrain on VC. Encoder exposure and training histories differ.',
                         'Linear operational definition, not information-theoretic intersection; residual includes noise, imperfect alignment and nonlinear shared structure.',
                         'Threshold changes retained axes; no biological labels used to select sharing.'],
                source_sha256=file_digest(__file__),helper_hashes={name:file_digest(project/'scripts'/name) for name in
                    ('compare_e10_visual_regions.py','compare_vc_embedding_similarity.py','residualize_joint_vc_embeddings.py')})
    with store.build('analyses',recipe,'VC E10 three-source shared structure',
        [dict(kind='collections',id=e['collection_id']) for e in entries]) as (stage,aid):
        if stage is not None:
            shutil.copyfile(__file__,stage/'runner.py'); write_json(stage/'provenance.json',provenance)
            write_csv(stage/'cohort.csv',[dict(r,outer_fold=int(f)) for r,f in zip(rows,folds)])
            np.save(stage/'cka.npy',matrix)
            write_csv(stage/'cka.csv',[dict(left=NAMES[i],right=NAMES[j],cka=float(matrix[i,j])) for i in range(4) for j in range(4)])
            tasks=[(str(cache),str(stage),f) for f in range(5)]
            with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
                fold_records=sum(list(pool.map(fold_task,tasks)),[])
            write_csv(stage/'fold_metrics.csv',fold_records)
            joint=arrays[3].astype(float); results=[]
            for threshold in THRESHOLDS:
                pred=np.empty_like(joint)
                for f in range(5):pred[folds==f]=np.load(stage/f'fold_{f}'/f'rho_{threshold}.npz')['prediction']
                residual=joint-pred
                rec=dict(threshold=threshold,ranks=[r['rank'] for r in fold_records if r['threshold']==threshold],
                         **variance_metrics(joint,residual),**bootstrap_metrics(joint,residual,animals))
                np.save(stage/f'joint_residual_rho_{threshold}.npy',residual.astype(np.float32))
                np.save(stage/f'joint_prediction_rho_{threshold}.npy',pred)
                results.append(rec)
            union_pred=np.empty_like(joint)
            for f in range(5):union_pred[folds==f]=np.load(stage/f'fold_{f}'/'union.npz')['prediction']
            union_metrics=variance_metrics(joint,joint-union_pred)
            np.save(stage/'union_prediction.npy',union_pred)
            result=dict(neurons=len(rows),animals=len(set(animals)),sessions=len({r['session_id'] for r in rows}),
                        results=results,union_control=union_metrics,cka=matrix.tolist())
            write_json(stage/'results.json',result);write_csv(stage/'metrics.csv',results)
            render(stage,matrix,results,len(rows),len(set(animals)))
    verified=store.read('analyses',aid,verify=True)
    shutil.copytree(store.path('analyses',aid),args.export,dirs_exist_ok=True)
    done=dict(state='completed',analysis_id=aid,path=str(store.path('analyses',aid)),export=str(args.export),
              files_verified=len(verified['files']),elapsed_seconds=time.monotonic()-start)
    write_json(args.work/'completed.json',done);print(json.dumps(done),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('store','work','export'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--workers',type=int,default=5)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        parser.error('Run in an authorized compute step')
    if args.workers>int(os.environ.get('SLURM_CPUS_PER_TASK','1')):parser.error('CPU budget exceeded')
    run(args)
