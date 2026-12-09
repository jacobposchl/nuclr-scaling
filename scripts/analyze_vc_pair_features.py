"""Matched feature probes and dimensionality for the saved VB/IBL E10 pair.

Numerical execution requires an authorized Slurm compute step. The existing
outer-fold common maps are reused; no pooled out-of-fold features are re-split.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import warnings

import numpy as np
from scipy.linalg import eigh
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score, roc_auc_score
from threadpoolctl import threadpool_limits

from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
from src.artifacts.tracking import tracked_execution, read_receipt

PAIR = '58fc1997f065c2771a98948575f68a5c03d8d3faf6b05194a5b7f0d2b71a85f6'
LABELS = 'a40d53f135fc8f99642d6bfa8de329fd7d188398f50ce3415a1797e373e912a7'
CACHE = 'eb4928558fc53e5a42b20f886d9ec82e4f9dbf791483155435a2d5225dd403c8'
NAMES = ('VB-only', 'IBL-only')
PARTS = ('Original', 'Shared', 'Residual')
COLORS = ('#596675', '#247C9C', '#D07A35')
PROBE = dict(C=1.0, class_weight=None, solver='newton-cg', max_iter=1000, tol=1e-4)
SIGNED = (10, 13, 15)
FIGURES = ('01_shared_structure', '02_dimensionality', '03_feature_decoding',
           '04_spiking_statistics', '05_rate_removal')


def write_csv(path, rows):
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_file(store, aid, relative):
    manifest = store.read('analyses', aid, verify=False)
    path = store.path('analyses', aid) / relative
    expected = manifest['files'][relative]
    actual = file_digest(path)
    if actual != expected:
        raise ValueError(f'Input checksum mismatch: {aid}/{relative}')
    return dict(artifact=aid, file=relative, sha256=actual)


def shared_view(x, saved, index):
    suffix = ('x', 'y')[index]
    k = int(saved['rank'])
    return ((x - saved['m' + suffix]) @ saved['a' + suffix][:, :k]) @ saved['w' + suffix] + saved['b' + suffix]


def spectrum(train, test):
    center = train - train.mean(0)
    values, basis = eigh(center.T @ center / len(center))
    values = np.maximum(values[::-1], 0.)
    basis = basis[:, ::-1]
    energy = np.sum(((test - test.mean(0)) @ basis) ** 2, axis=0)
    total = np.sum((test - test.mean(0)) ** 2)
    np.testing.assert_allclose(energy.sum(), total, rtol=1e-10)
    return values, basis, energy


def validate_math():
    x = np.vstack((np.eye(4), -np.eye(4)))
    values, _, energy = spectrum(x, x)
    np.testing.assert_allclose(values.sum() ** 2 / (values @ values), 4.)
    one = np.arange(-3., 4.)[:, None] * np.array([[1., 2., -1.]])
    v, _, e = spectrum(one, one)
    np.testing.assert_allclose(v.sum() ** 2 / (v @ v), 1.)
    np.testing.assert_allclose(e[0] / e.sum(), 1.)
    return dict(known_rank_one=True, isotropic_rank_four=True, heldout_energy_conserved=True)


def fold_task(task):
    root, stage, fold = task
    root, stage = Path(root), Path(stage)
    folder = stage / f'fold_{fold}'
    folder.mkdir()
    metadata = dict(np.load(root / LABELS / 'metadata.npz'))
    stats = np.load(root / LABELS / 'statistics/statistics.npz')['values'].copy()
    positive = [i for i in range(16) if i not in SIGNED]
    assert np.min(stats[:, positive]) >= 0
    stats[:, positive] = np.log1p(stats[:, positive])
    assert np.isfinite(stats).all()
    train = metadata['folds'] != fold
    test = ~train
    animals = metadata['animals']
    assert not set(animals[train]) & set(animals[test])
    mapping = dict(np.load(root / PAIR / f'fold_{fold}/common_map.npz'))
    old = np.load(root / PAIR / f'fold_{fold}/components.npz')
    np.testing.assert_array_equal(np.flatnonzero(train), mapping['train_indices'])
    np.testing.assert_array_equal(np.flatnonzero(test), mapping['test_indices'])
    np.testing.assert_array_equal(np.flatnonzero(test), old['test_indices'])
    audit = dict(fold=fold, train_animals=sorted(set(animals[train])), test_animals=sorted(set(animals[test])), fits=[])
    for i, name in enumerate(NAMES):
        full = np.load(root / CACHE / f'{i}.npy').astype(float)
        shared = shared_view(full, mapping, i)
        residual = full - shared
        np.testing.assert_allclose(shared[test], old[f'shared_{i}'], atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(residual[test], old[f'remainder_{i}'], atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(shared + residual, full, atol=1e-12)
        for part, x in zip(PARTS, (full, shared, residual)):
            prefix = f'{i}_{part.lower()}'
            values, basis, energy = spectrum(x[train], x[test])
            np.savez(folder / (prefix + '_pca.npz'), spectrum=values, basis=basis,
                     train_mean=x[train].mean(0), test_energy=energy)
            if part == 'Shared':
                reference = np.load(root / PAIR / f'fold_{fold}/pca_{i}.npz')['heldout_pc_energy']
                np.testing.assert_allclose(energy[:len(reference)], reference, rtol=1e-7, atol=1e-8)
                assert energy[len(reference):].sum() < 1e-8 * energy.sum()
            for target, maskkey in (('celltype', 'cell_supported'), ('region', 'region_supported')):
                y = metadata[target]
                mask = metadata[maskkey]
                a, b = train & mask, test & mask
                classes = np.unique(y[mask])
                np.testing.assert_array_equal(np.unique(y[a]), classes)
                model = LogisticRegression(**PROBE)
                with warnings.catch_warnings():
                    warnings.simplefilter('error', ConvergenceWarning)
                    model.fit(x[a], y[a])
                assert np.max(model.n_iter_) < PROBE['max_iter']
                np.savez_compressed(folder / (prefix + '_' + target + '.npz'),
                    indices=np.flatnonzero(b), truth=y[b], prediction=model.predict(x[b]),
                    probability=model.predict_proba(x[b]), classes=model.classes_,
                    coefficients=model.coef_, intercept=model.intercept_)
                audit['fits'].append(dict(model=name, part=part, target=target,
                                          train=int(a.sum()), test=int(b.sum()), iterations=int(np.max(model.n_iter_))))
            # A single untuned, fixed-alpha linear readout for all continuous targets.
            model = Ridge(alpha=1.0, fit_intercept=True, solver='cholesky')
            model.fit(x[train], stats[train])
            np.savez_compressed(folder / (prefix + '_stats.npz'), indices=np.flatnonzero(test),
                truth=stats[test], prediction=model.predict(x[test]),
                coefficients=model.coef_, intercept=model.intercept_)
        print(f'FOLD {fold} {name}: all component probes complete', flush=True)
    write_json(folder / 'audit.json', audit)
    return audit


def classification_bootstrap(y, animals, predictions, celltype, repeats=2000):
    subjects, inverse = np.unique(animals, return_inverse=True)
    classes = np.unique(y)
    counts = np.array([np.bincount(inverse, weights=(y == c), minlength=len(subjects)) for c in classes]).T
    correct = np.array([[np.bincount(inverse, weights=(y == c) & (p == y), minlength=len(subjects))
                         for c in classes] for p in predictions]).transpose(0, 2, 1)
    rng = np.random.default_rng(42)
    if celltype:
        labels = np.array([np.unique(y[animals == s]).item() for s in subjects])
        weights = np.zeros((repeats, len(subjects)))
        for c in classes:
            ids = np.flatnonzero(labels == c)
            weights[:, ids] = rng.multinomial(len(ids), np.ones(len(ids)) / len(ids), repeats)
    else:
        weights = rng.multinomial(len(subjects), np.ones(len(subjects)) / len(subjects), repeats)
    denominator = weights @ counts
    draws = []
    for p in correct:
        numerator = weights @ p
        per_class = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)
        draws.append(np.nanmean(per_class, axis=1))
    return np.asarray(draws).T


def summarize(stage, root):
    metadata = dict(np.load(root / LABELS / 'metadata.npz'))
    animals = metadata['animals']
    biological, differences, dimensions, curves, statistics = [], [], [], [], []
    names = np.load(root / LABELS / 'statistics/statistics.npz')['names']
    for i, name in enumerate(NAMES):
        for part in PARTS:
            saved = [np.load(stage / f'fold_{f}/{i}_{part.lower()}_pca.npz') for f in range(5)]
            energy = sum(s['test_energy'] for s in saved)
            cumulative = np.r_[0., np.cumsum(energy) / energy.sum()]
            record = dict(model=name, part=part,
                          effective_rank_mean=float(np.mean([s['spectrum'].sum() ** 2 / (s['spectrum'] @ s['spectrum']) for s in saved])))
            for t in (50, 90, 95):
                record[f'pcs{t}'] = int(np.searchsorted(cumulative, t / 100.))
            dimensions.append(record)
            curves.extend(dict(model=name, part=part, pcs=k, fraction=float(v)) for k, v in enumerate(cumulative))
        for target, maskkey in (('celltype', 'cell_supported'), ('region', 'region_supported')):
            mask = metadata[maskkey]
            y = metadata[target][mask]
            predicted = []
            local_rows = []
            for part in PARTS:
                p = np.full(len(mask), '', dtype=metadata[target].dtype)
                probability = np.full((len(mask), len(np.unique(y))), np.nan)
                covered = np.zeros(len(mask), dtype=int)
                for f in range(5):
                    s = np.load(stage / f'fold_{f}/{i}_{part.lower()}_{target}.npz')
                    np.testing.assert_array_equal(s['classes'], np.unique(y))
                    indices = s['indices']
                    np.testing.assert_array_equal(s['truth'], metadata[target][indices])
                    p[indices] = s['prediction']
                    probability[indices] = s['probability']
                    covered[indices] += 1
                np.testing.assert_array_equal(covered, mask.astype(int))
                predicted.append(p[mask])
                local_rows.append(dict(model=name, part=part, target=target, neurons=int(mask.sum()),
                    animals=len(set(animals[mask])), classes=len(np.unique(y)),
                    balanced_accuracy=float(balanced_accuracy_score(y, p[mask])),
                    macro_f1=float(f1_score(y, p[mask], average='macro')),
                    macro_ovr_auroc=float(roc_auc_score(y, probability[mask], multi_class='ovr', average='macro')),
                    recalls=json.dumps(dict(zip(np.unique(y), recall_score(y, p[mask], average=None).tolist())))))
            draws = classification_bootstrap(y, animals[mask], predicted, target == 'celltype')
            for j, row in enumerate(local_rows):
                row.update(low=float(np.quantile(draws[:, j], .025)), high=float(np.quantile(draws[:, j], .975)))
                biological.append(row)
            for j in (1, 2):
                delta = draws[:, j] - draws[:, 0]
                differences.append(dict(model=name, target=target, comparison=PARTS[j] + ' minus Original',
                    difference=local_rows[j]['balanced_accuracy'] - local_rows[0]['balanced_accuracy'],
                    low=float(np.quantile(delta, .025)), high=float(np.quantile(delta, .975))))
        for part in PARTS:
            prediction = np.full((len(animals), 16), np.nan)
            truth = prediction.copy()
            covered = np.zeros(len(animals), dtype=int)
            for f in range(5):
                s = np.load(stage / f'fold_{f}/{i}_{part.lower()}_stats.npz')
                prediction[s['indices']] = s['prediction']
                truth[s['indices']] = s['truth']
                covered[s['indices']] += 1
            assert np.isfinite(prediction).all()
            np.testing.assert_array_equal(covered, 1)
            score = 1. - np.sum((truth - prediction) ** 2, axis=0) / np.sum((truth - truth.mean(0)) ** 2, axis=0)
            for k, stat in enumerate(names):
                statistics.append(dict(model=name, part=part, statistic=str(stat), r2=float(score[k]),
                                       target_transform='identity' if k in SIGNED else 'log1p'))
    for filename, rows in (('biological_decoding', biological), ('paired_differences', differences),
                           ('dimensionality', dimensions), ('pca_curves', curves), ('statistics_decoding', statistics)):
        write_csv(stage / (filename + '.csv'), rows)
    result = dict(biological=biological, paired_differences=differences, dimensionality=dimensions,
                  statistics=statistics, neurons=len(animals), animals=len(set(animals)))
    write_json(stage / 'summary.json', result)
    return result, curves


def render(stage, result, curves, existing, rates):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({'font.size':12, 'axes.titlesize':13, 'axes.labelsize':12,
                         'pdf.fonttype':42, 'svg.fonttype':'none'})

    def finish(fig, basename):
        for ax in fig.axes:
            ax.spines[['top', 'right']].set_visible(False)
        for extension in ('png', 'pdf', 'svg'):
            fig.savefig(stage / f'{basename}.{extension}', dpi=190, facecolor='white')
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout='constrained')
    values = [existing['raw_cka']] + [m['full_cross_prediction_r2']['value'] for m in existing['models']]
    axes[0].bar(range(3), values, color=['#596675', '#2459A6', '#11867C'], width=.6)
    axes[0].set(xticks=range(3), xticklabels=['CKA', 'IBL → VB\nR²', 'VB → IBL\nR²'], ylim=(0,1.04), title='Similar original geometry', ylabel='Similarity / predictability')
    for j,v in enumerate(values): axes[0].text(j,v+.025,f'{v:.2f}',ha='center')
    values = [m['remainder_fraction']['value'] * 100 for m in existing['models']]
    axes[1].bar(range(2), values, color=['#2459A6', '#11867C'], width=.5)
    for j,(v,m) in enumerate(zip(values, existing['models'])):
        axes[1].plot([j,j],[m['remainder_fraction']['low']*100,m['remainder_fraction']['high']*100],color='black')
        axes[1].text(j,m['remainder_fraction']['high']*100+2,f'{v:.1f}%',ha='center')
    axes[1].set(xticks=range(2),xticklabels=NAMES,ylim=(0,100),ylabel='Original variance remaining (%)',title='Residual after shared reconstruction')
    finish(fig,FIGURES[0])

    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for ax,name in zip(axes,NAMES):
        for part,color in zip(PARTS,COLORS):
            rows=[r for r in curves if r['model']==name and r['part']==part]
            dim=next(r for r in result['dimensionality'] if r['model']==name and r['part']==part)
            ax.plot([r['pcs'] for r in rows],[100*r['fraction'] for r in rows],color=color,lw=2,label=f'{part}: {dim["pcs90"]} PCs')
        ax.axhline(90,color='#999999',ls=':',lw=1)
        ax.set(title=name,xlabel='Number of principal components',ylabel='Component variance captured (%)',ylim=(0,103),xlim=(0,100))
        ax.legend(frameon=False,fontsize=10,loc='lower right')
    finish(fig,FIGURES[1])

    fig,axes=plt.subplots(1,2,figsize=(10,4.1),layout='constrained')
    for ax,target,title in zip(axes,('celltype','region'),('Cell type · 3 classes','Brain region · 26 classes')):
        for j,part in enumerate(PARTS):
            rows=[next(r for r in result['biological'] if r['model']==name and r['part']==part and r['target']==target) for name in NAMES]
            xpos=np.arange(2)+(j-1)*.24
            ax.bar(xpos,[r['balanced_accuracy']*100 for r in rows],width=.22,color=COLORS[j],label=part)
            for x,r in zip(xpos,rows):
                ax.plot([x,x],[r['low']*100,r['high']*100],color='#303030',lw=1)
        ax.axhline(100/(3 if target=='celltype' else 26),color='#999999',ls=':',label='Chance')
        ax.set(title=title,xticks=range(2),xticklabels=NAMES,ylabel='Held-out balanced accuracy (%)',ylim=(0,100))
    axes[0].legend(frameon=False,fontsize=10,ncol=2,loc='upper left')
    finish(fig,FIGURES[2])

    labels=['Firing rate','Mean ISI','Median ISI','ISI CV','CV2','Local variation','ISI <10 ms','ISI <2 ms',
            'Fano factor (1 s)','Silent bins','Lag-1 count correlation','Population mean rate','Population temporal SD',
            'Neuron–population correlation','Same-probe population rate','Same-probe correlation']
    fig,axes=plt.subplots(1,2,figsize=(10,6.4),layout='constrained',sharey=True)
    stat_names=list(dict.fromkeys(r['statistic'] for r in result['statistics']))
    for ax,name in zip(axes,NAMES):
        matrix=np.array([[next(r['r2'] for r in result['statistics'] if r['model']==name and r['part']==part and r['statistic']==stat) for part in PARTS] for stat in stat_names])
        im=ax.imshow(matrix,vmin=-.1,vmax=1,cmap='YlGnBu',aspect='auto')
        ax.set(title=name,xticks=range(3),xticklabels=PARTS,yticks=range(16),yticklabels=labels)
        ax.tick_params(axis='y',labelsize=10)
        for (y,x),v in np.ndenumerate(matrix):ax.text(x,y,f'{v:.2f}',ha='center',va='center',fontsize=9,color='white' if v>.6 else 'black')
    fig.colorbar(im,ax=axes,label='Held-out R²',shrink=.65)
    finish(fig,FIGURES[3])

    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for name,color in zip(NAMES,('#2459A6','#11867C')):
        rows=[r for r in rates if r['model']==name and r['target']=='raw_hz']
        steps=[int(r['directions_budget']) for r in rows]
        axes[0].plot(steps,[float(r['heldout_rate_r2']) for r in rows],color=color,lw=2,marker='o',ms=3,label=name)
        axes[1].plot(steps,[float(r['remaining_shared_variance'])*100 for r in rows],color=color,lw=2,marker='o',ms=3)
    axes[0].set(title='Firing rate becomes hard to read out',ylabel='Held-out firing-rate R²',ylim=(-.03,1.03))
    axes[1].set(title='Most shared variance remains',ylabel='Shared variance remaining (%)',ylim=(0,103))
    axes[0].legend(frameon=False)
    for ax in axes:
        ax.set_xlabel('Rate directions removed')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis='y',alpha=.15)
    finish(fig,FIGURES[4])


def run(args):
    store=ArtifactStore(args.store)
    root=store.root/'analyses'
    recipe=dict(operation='vc_pair_matched_features_v1',shared_parent=PAIR,labels_and_statistics=LABELS,
        embedding_cache=CACHE,models=list(NAMES),epoch=10,probe=PROBE,input_scaling='none',
        continuous_probe=dict(model='Ridge',alpha=1.,target='log1p of nonnegative statistics; three signed correlations unchanged'),
        validation='Original five animal-held-out folds. Each saved outer-training-only common map transforms both training and held-out rows; probes fit on training animals only. No pooled OOF representation re-splitting.',
        dimensionality='Training PCA, held-out variance capture; effective rank = participation ratio of training covariance.',
        uncertainty='2000 paired animal bootstrap draws of fixed OOF predictions; cell-type stratified by genotype, regions averaged over classes present in each draw.',
        source_sha256=file_digest(__file__),implementation=implementation_stamp())
    write_json(args.work/'recipe.json',recipe)
    checks=[]
    needed={PAIR:['metadata.npz','cohort.csv','results.json','rate_removal_curves.csv']+
        [f'fold_{f}/{n}' for f in range(5) for n in ('common_map.npz','components.npz','pca_0.npz','pca_1.npz')],
        LABELS:['metadata.npz','cohort.csv','statistics/statistics.npz'],CACHE:['metadata.npz','0.npy','1.npy']}
    for aid,names in needed.items():
        checks.extend(verify_file(store,aid,name) for name in names)
    metadata=dict(np.load(root/PAIR/'metadata.npz'))
    cached=dict(np.load(root/CACHE/'metadata.npz'))
    rich=dict(np.load(root/LABELS/'metadata.npz'))
    for k,v in metadata.items():np.testing.assert_array_equal(v,cached[k])
    for k in ('animals','folds'):np.testing.assert_array_equal(metadata[k],rich[k])
    # The older label metadata stores log1p Hz; the pair cache stores raw Hz.
    np.testing.assert_allclose(np.log1p(metadata['rates']),rich['rates'],rtol=1e-12)
    np.testing.assert_allclose(metadata['rates'],np.load(root/LABELS/'statistics/statistics.npz')['values'][:,0],rtol=1e-12)
    np.testing.assert_array_equal(metadata['uids'],np.load(root/LABELS/'statistics/statistics.npz')['uids'])
    assert (root/PAIR/'cohort.csv').read_bytes()==(root/LABELS/'cohort.csv').read_bytes()
    validation=validate_math()
    with tracked_execution(store,'vc_pair_features',recipe,name='VC E10 · matched VB/IBL shared and residual features',group='vc-pair-20261208') as tracking:
        with store.build('analyses',recipe,'VC E10 VB/IBL: matched shared/residual dimensionality and plain feature probes',
                         [dict(kind='analyses',id=aid) for aid in (PAIR,LABELS,CACHE)]) as (stage,aid):
            if stage is not None:
                write_json(args.work/'status.json',dict(state='running',artifact_id=aid,stage=str(stage)))
                tasks=[(str(root),str(stage),fold) for fold in range(5)]
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    audits=list(pool.map(fold_task,tasks))
                result,curves=summarize(stage,root)
                existing=json.loads((root/PAIR/'results.json').read_text())
                with (root/PAIR/'rate_removal_curves.csv').open() as f:rates=list(csv.DictReader(f))
                render(stage,result,curves,existing,rates)
                validation.update(input_hashes_verified=True,cohort_alignment_exact=True,train_test_animals_disjoint=True,
                    heldout_components_reproduced=True,shared_pca_reproduced=True,all_probe_fits_converged=True,
                    all_heldout_rows_predicted_once=True,raw_equals_shared_plus_residual=True)
                write_json(stage/'validation.json',validation)
                write_json(stage/'verified_inputs.json',checks)
                write_json(stage/'execution.json',dict(host=socket.gethostname(),command=sys.argv,
                    allocation=os.environ.get('SLURM_JOB_ID'),step=os.environ.get('SLURM_STEP_ID'),workers=args.workers))
                shutil.copy2(__file__,stage/'runner.py')
                for n in ('launch.sh','authorization.json','git_status_before.txt','git_head.txt'):
                    if (args.work/n).is_file():shutil.copy2(args.work/n,stage/n)
                shutil.copy2(root/PAIR/'cohort.csv',stage/'cohort.csv')
                shutil.copy2(root/PAIR/'results.json',stage/'previous_structural_results.json')
                shutil.copy2(root/PAIR/'rate_removal_curves.csv',stage/'previous_rate_removal_curves.csv')
                print('COMPUTATION COMPLETE '+aid,flush=True)
        store.read('analyses',aid,verify=True)
        write_json(args.work/'status.json',dict(state='completed',artifact_id=aid,output=str(store.path('analyses',aid)),
                                               synchronization=read_receipt(store,'analyses',aid)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store',type=Path,default=Path('artifacts'))
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        parser.error('Run only in an authorized Slurm compute step')
    args.work.mkdir(parents=True,exist_ok=True)
    try:
        with threadpool_limits(limits=1):run(args)
    except BaseException as exc:
        write_json(args.work/'status.json',dict(state='failed',error=f'{type(exc).__name__}: {exc}'))
        raise
