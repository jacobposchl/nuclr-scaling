"""Shared-boundary geometry and training-animal sensitivity of frozen VB encoders.

All numerical work must run inside an authorized Slurm step. No encoder training,
evaluation-set threshold selection, feature scaling, or hyperparameter search.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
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
from sklearn.metrics import average_precision_score, roc_auc_score
from src.artifacts.store import ArtifactStore, file_digest, write_json
from src.artifacts.tracking import tracked_execution, read_receipt

CACHE = 'a2b18d7c39d595dbb94ba86cb1c478e1089234f9766775efc6fdbc1717c94358'
HEADS = 'cb6f30934456246b229f97353589d40a9d351f1235b9dde7ddeae31dc337ff3a'
EPOCHS = (5, 10, 15, 20, 25, 30)
CLASSES = ('Sst', 'Vip')
LEVELS = ((1, 1), (5, 2), (10, 4), (19, 8))
PARAMETERS = dict(C=1., solver='newton-cg', max_iter=1000, tol=1e-4)
WORKER_DATA = None


def csv_write(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_inputs(store, verify=True):
    cache, heads = store.path('analyses', CACHE), store.path('analyses', HEADS)
    cm, hm = store.read('analyses', CACHE, verify=False), store.read('analyses', HEADS, verify=False)
    data, hashes, original = {}, {}, None
    for epoch in EPOCHS:
        files = ((cache, cm, f'E{epoch}/data.npz'), (cache, cm, f'E{epoch}/cohort.csv'),
                 (heads, hm, f'readouts/E{epoch}_head.npz'),
                 (heads, hm, f'readouts/E{epoch}_predictions.npz'))
        if verify:
            for folder, manifest, rel in files:
                checksum = file_digest(folder / rel)
                if checksum != manifest['files'][rel]:
                    raise ValueError('Input checksum mismatch: ' + rel)
                hashes[f'{manifest["id"]}/{rel}'] = checksum
        with np.load(cache / f'E{epoch}/data.npz', allow_pickle=False) as z:
            d = {k: z[k] for k in ('train_features', 'eval_features', 'labels', 'animals', 'splits', 'unit_uid')}
        cohort = list(csv.DictReader((cache / f'E{epoch}/cohort.csv').open()))
        if original is None:
            original = cohort
        elif original != cohort:
            raise ValueError('Cohorts differ across epochs')
        for key, field in (('labels', 'cell_type'), ('animals', 'subject_uid'),
                           ('splits', 'split'), ('unit_uid', 'unit_uid')):
            np.testing.assert_array_equal(d[key], [row[field] for row in cohort])
        tr, te = d['splits'] == 'pretrain', d['splits'] == 'eval'
        if set(d['animals'][tr]) & set(d['animals'][te]):
            raise ValueError('Animal leakage')
        d.update(x=np.asarray(d['train_features'], dtype=float), query=np.asarray(d['eval_features'], dtype=float),
                 y=d['labels'][tr], truth=d['labels'][te], train_animals=d['animals'][tr],
                 test_animals=d['animals'][te], train_ids=d['unit_uid'][tr], test_ids=d['unit_uid'][te])
        assert d['x'].shape == (1190, 256) and d['query'].shape == (212, 256)
        assert Counter(d['y']) == {'Sst': 1160, 'Vip': 30} and Counter(d['truth']) == {'Sst': 198, 'Vip': 14}
        with np.load(heads / f'readouts/E{epoch}_head.npz', allow_pickle=False) as z:
            np.testing.assert_array_equal(z['classes'], CLASSES)
            d.update(w=z['coef'][0], b=float(z['intercept'][0]))
        score = d['query'] @ d['w'] + d['b']
        with np.load(heads / f'readouts/E{epoch}_predictions.npz', allow_pickle=False) as z:
            np.testing.assert_array_equal(z['unit_uid'], d['test_ids'])
            np.testing.assert_allclose(score, z['refit_scores'], atol=1e-10)
            np.testing.assert_array_equal(np.where(score > 0, 'Vip', 'Sst'), z['refit'])
        data[epoch] = d
    return data, hashes, original


def fit(x, y, balanced=False):
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model = LogisticRegression(**PARAMETERS, class_weight='balanced' if balanced else None).fit(x, y)
    np.testing.assert_array_equal(model.classes_, CLASSES)
    if model.n_iter_.max() >= PARAMETERS['max_iter']:
        raise RuntimeError('Nonconverged fit')
    return model


def metrics(y, score, threshold=0.):
    pred = score > threshold
    vip, sst = y == 'Vip', y == 'Sst'
    rs, rv = float(np.mean(~pred[sst])), float(np.mean(pred[vip]))
    return dict(balanced_accuracy=(rs + rv) / 2, sst_recall=rs, vip_recall=rv,
                roc_auc=float(roc_auc_score(vip, score)), average_precision=float(average_precision_score(vip, score)),
                sst_correct=int(np.sum(~pred[sst])), vip_correct=int(np.sum(pred[vip])))


def geometry_analysis(data, folder):
    folder.mkdir()
    stats, points, heads = [], [], []
    for epoch, d in data.items():
        for decoder, head in (('refit', d), ('frozen_E5', data[5])):
            w, b = head['w'], head['b']
            norm = np.linalg.norm(w)
            u, threshold = w / norm, -b / norm
            heads.append(dict(epoch=epoch, decoder=decoder, weight_norm=float(norm),
                              boundary_projection=float(threshold),
                              cosine_to_E5=float(u @ (data[5]['w'] / np.linalg.norm(data[5]['w'])))))
            for split, x, y, animals, ids in (
                    ('pretrain', d['x'], d['y'], d['train_animals'], d['train_ids']),
                    ('eval', d['query'], d['truth'], d['test_animals'], d['test_ids'])):
                projection, margin = x @ u, (x @ w + b) / norm
                np.testing.assert_allclose(margin, projection - threshold, atol=1e-10)
                for i in range(len(x)):
                    points.append(dict(epoch=epoch, decoder=decoder, split=split, cell_type=str(y[i]),
                                       animal=str(animals[i]), unit_uid=str(ids[i]), projection=float(projection[i]),
                                       signed_distance=float(margin[i])))
                for label in CLASSES:
                    mask = y == label
                    centered = x[mask] - x[mask].mean(0)
                    total = float(np.mean(np.sum(centered ** 2, axis=1)))
                    parallel = float(np.var(projection[mask]))
                    independent = float(np.mean((centered @ u) ** 2))
                    np.testing.assert_allclose(parallel, independent, atol=1e-9)
                    assert parallel <= total + 1e-8
                    q = np.quantile(margin[mask], [.1, .5, .9])
                    stats.append(dict(epoch=epoch, decoder=decoder, split=split, cell_type=label,
                                      neurons=int(mask.sum()), animals=len(set(animals[mask])),
                                      centroid_projection=float(np.mean(projection[mask])),
                                      mean_signed_distance=float(np.mean(margin[mask])),
                                      distance_q10=float(q[0]), distance_median=float(q[1]), distance_q90=float(q[2]),
                                      parallel_variance=parallel, total_variance=total,
                                      perpendicular_variance=total-parallel, parallel_fraction=parallel/total,
                                      recall=float(np.mean((margin[mask] > 0) == (label == 'Vip')))))
    csv_write(folder / 'geometry.csv', stats)
    csv_write(folder / 'neuron_distances.csv', points)
    csv_write(folder / 'boundaries.csv', heads)
    return stats, points, heads


def training_threshold_analysis(data, folder):
    """Four stratified animal folds; select threshold from training OOF scores only."""
    folder.mkdir()
    d = data[5]
    rng = np.random.default_rng(1401)
    fold_by_animal = {}
    for label in CLASSES:
        animals = np.array(sorted(set(d['train_animals'][d['y'] == label])))
        for j, animal in enumerate(rng.permutation(animals)):
            fold_by_animal[str(animal)] = j % 4
    fold = np.array([fold_by_animal[str(a)] for a in d['train_animals']])
    write_json(folder / 'training_animal_folds.json', fold_by_animal)
    records, thresholds = [], {}
    for epoch, d in data.items():
        oof = np.full(len(d['y']), np.nan)
        for k in range(4):
            train, valid = fold != k, fold == k
            assert not set(d['train_animals'][train]) & set(d['train_animals'][valid])
            model = fit(d['x'][train], d['y'][train])
            oof[valid] = model.decision_function(d['x'][valid])
        assert np.isfinite(oof).all()
        unique = np.unique(oof)
        candidates = np.r_[np.nextafter(unique[0], -np.inf), (unique[:-1]+unique[1:])/2, unique[-1], 0.]
        vip, sst = d['y']=='Vip', d['y']=='Sst'
        values = np.array([.5*(np.mean(oof[sst]<=t)+np.mean(oof[vip]>t)) for t in candidates])
        best = np.flatnonzero(np.isclose(values, values.max(), atol=1e-12, rtol=0))
        threshold = float(candidates[best[np.argmin(np.abs(candidates[best]))]])
        thresholds[epoch] = threshold
        score = d['query'] @ d['w'] + d['b']
        for name, t in (('default', 0.), ('training_animal_cv', threshold)):
            records.append(dict(epoch=epoch, threshold_method=name, logit_threshold=t,
                                training_oof_balanced_accuracy=metrics(d['y'], oof, t)['balanced_accuracy'],
                                **metrics(d['truth'], score, t)))
        np.savez_compressed(folder / f'E{epoch}_oof.npz', scores=oof, labels=d['y'],
                            animals=d['train_animals'], unit_uid=d['train_ids'], fold=fold)
        print('THRESHOLD', epoch, threshold, flush=True)
    csv_write(folder / 'metrics.csv', records)
    return records


def worker_init(root):
    global WORKER_DATA
    WORKER_DATA = read_inputs(ArtifactStore(root), verify=False)[0]


def run_case(case):
    d = WORKER_DATA[case['epoch']]
    counts = Counter(case['selected_animals'])
    indices = np.repeat(np.arange(len(d['y'])), [counts[str(a)] for a in d['train_animals']])
    assert set(d['y'][indices]) == set(CLASSES)
    assert not set(d['train_animals'][indices]) & set(d['test_animals'])
    model = fit(d['x'][indices], d['y'][indices], balanced=case['weighting']=='balanced')
    w, b = model.coef_[0], float(model.intercept_[0])
    scores = model.decision_function(d['query'])
    u, full = w/np.linalg.norm(w), d['w']/np.linalg.norm(d['w'])
    record = {k:v for k,v in case.items() if k != 'selected_animals'}
    record.update(train_neurons=len(indices), train_sst=int(np.sum(d['y'][indices]=='Sst')),
                  train_vip=int(np.sum(d['y'][indices]=='Vip')), unique_train_animals=len(counts),
                  cosine_to_full=float(u @ full), angle_to_full_degrees=float(np.degrees(np.arccos(np.clip(u @ full,-1,1)))),
                  boundary_projection=float(-b/np.linalg.norm(w)), weight_norm=float(np.linalg.norm(w)),
                  iterations=int(model.n_iter_.max()), **metrics(d['truth'], scores))
    return record, dict(coef=w, intercept=np.array([b]), eval_scores=scores,
                        eval_labels=d['truth'], eval_unit_uid=d['test_ids'],
                        training_indices=indices, selected_animals=np.array(case['selected_animals']))


def make_cases(data, bootstraps, repetitions):
    d = data[5]
    animals = {label:np.array(sorted(set(d['train_animals'][d['y']==label]))) for label in CLASSES}
    assert len(animals['Sst'])==19 and len(animals['Vip'])==8
    cases=[]
    for rep in range(bootstraps):
        rng=np.random.default_rng(91000+rep)
        chosen=np.concatenate([rng.choice(animals[c],len(animals[c]),replace=True) for c in CLASSES]).tolist()
        for epoch in EPOCHS:
            cases.append(dict(case_id=f'bootstrap-E{epoch}-r{rep:03d}', analysis='bootstrap',epoch=epoch,
                              repeat=rep,weighting='plain',sst_animals_drawn=19,vip_animals_drawn=8,
                              animals_drawn=27,selected_animals=chosen))
    for rep in range(repetitions):
        rng=np.random.default_rng(81000+rep)
        ordering={c:rng.permutation(animals[c]) for c in CLASSES}
        for ns,nv in LEVELS:
            if ns==19 and nv==8 and rep>0:
                continue  # The deterministic full-cohort model is a reference, not 50 replicates.
            chosen=np.concatenate([ordering['Sst'][:ns],ordering['Vip'][:nv]]).tolist()
            for epoch in (5,30):
                for weighting in ('plain','balanced'):
                    cases.append(dict(case_id=f'learning-E{epoch}-{weighting}-n{ns+nv:02d}-r{rep:03d}',
                                      analysis='learning',epoch=epoch,repeat=rep,weighting=weighting,
                                      sst_animals_drawn=ns,vip_animals_drawn=nv,animals_drawn=ns+nv,
                                      selected_animals=chosen))
    return cases


def case_summary(records):
    rows=[]
    keys=sorted({(r['analysis'],r['epoch'],r['weighting'],r['animals_drawn']) for r in records})
    for analysis,epoch,weighting,n in keys:
        group=[r for r in records if (r['analysis'],r['epoch'],r['weighting'],r['animals_drawn'])==(analysis,epoch,weighting,n)]
        row=dict(analysis=analysis,epoch=epoch,weighting=weighting,animals_drawn=n,repetitions=len(group))
        for key in ('balanced_accuracy','roc_auc','average_precision','sst_recall','vip_recall',
                    'cosine_to_full','angle_to_full_degrees','boundary_projection','train_neurons','train_vip','unique_train_animals'):
            values=np.array([r[key] for r in group])
            row.update({key+'_median':float(np.median(values)),key+'_q10':float(np.quantile(values,.1)),
                        key+'_q90':float(np.quantile(values,.9)),key+'_mean':float(np.mean(values))})
        rows.append(row)
    return rows


def render(folder, geometry, points, summaries, thresholds):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'svg.fonttype':'none'})
    colors={'Sst':'#2878b5','Vip':'#d27820'}
    def save(fig,name,rect=(0,.06,1,.92)):
        fig.tight_layout(rect=rect)
        for ext in ('png','pdf','svg'):
            fig.savefig(folder/f'{name}.{ext}',dpi=180)
        plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    for row,decoder in enumerate(('refit','frozen_E5')):
        for col,split in enumerate(('pretrain','eval')):
            ax=axes[row,col]
            for label in CLASSES:
                g=[r for r in geometry if r['decoder']==decoder and r['split']==split and r['cell_type']==label]
                ax.fill_between(EPOCHS,[r['distance_q10'] for r in g],[r['distance_q90'] for r in g],color=colors[label],alpha=.13)
                ax.plot(EPOCHS,[r['distance_median'] for r in g],'-o',color=colors[label],lw=2,label=label+' median; band = neuron 10–90%')
            vip=[r for r in points if r['decoder']==decoder and r['split']==split and r['cell_type']=='Vip']
            animals=sorted({r['animal'] for r in vip})
            for uid in sorted({r['unit_uid'] for r in vip}):
                p=sorted([r for r in vip if r['unit_uid']==uid],key=lambda r:r['epoch'])
                animal=animals.index(p[0]['animal'])
                ax.plot(EPOCHS,[r['signed_distance'] for r in p],color=colors['Vip'],alpha=.35,lw=.8,
                        marker=('o','s','^','v','D','P','X','*')[animal],ms=3)
            ax.axhline(0,color='#333333',ls=':',lw=1.2)
            ax.set(title=f'{"Refitted probe" if decoder=="refit" else "Frozen E5 probe"} · {split}',
                   xlabel='Encoder epoch',ylabel='Signed distance (positive = VIP side)',xticks=EPOCHS)
            ax.grid(axis='y',alpha=.15)
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Shared decision boundary: class margins and individual VIP neurons',fontsize=15)
    fig.text(.5,.018,'VB-only 10.5M · raw embeddings · normalized probe direction · each thin line is one VIP neuron; marker identifies animal',ha='center',fontsize=9)
    save(fig,'01_class_margins')
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for row,split in enumerate(('pretrain','eval')):
        for col,(key,title) in enumerate((('parallel_variance','Within-class variance along probe'),('parallel_fraction','Fraction of total within-class variance'))):
            ax=axes[row,col]
            for label in CLASSES:
                for decoder,style in (('refit','-'),('frozen_E5','--')):
                    g=[r for r in geometry if r['decoder']==decoder and r['split']==split and r['cell_type']==label]
                    ax.plot(EPOCHS,[r[key] for r in g],style+'o',color=colors[label],label=f'{label}, {decoder}',lw=2)
            ax.set(title=f'{title} · {split}',xlabel='Encoder epoch',xticks=EPOCHS,ylabel='Variance' if col==0 else 'Fraction')
            ax.grid(alpha=.15)
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Class-specific spread along fixed and refitted readout directions',fontsize=15)
    save(fig,'02_directional_variance')
    fig,axes=plt.subplots(1,3,figsize=(15,4.7))
    boot=[r for r in summaries if r['analysis']=='bootstrap']
    for ax,key,title,scale in zip(axes,('cosine_to_full','balanced_accuracy','roc_auc'),
                                ('Direction similarity to full-cohort probe','Held-out balanced accuracy','Held-out AUROC'),(1,100,1)):
        ax.plot(EPOCHS,[scale*r[key+'_median'] for r in boot],'-o',color='#2878b5')
        ax.fill_between(EPOCHS,[scale*r[key+'_q10'] for r in boot],[scale*r[key+'_q90'] for r in boot],color='#2878b5',alpha=.2)
        ax.set(title=title,xlabel='Encoder epoch',xticks=EPOCHS)
        ax.grid(alpha=.15)
    fig.suptitle('Sensitivity to which training animals are sampled',fontsize=15)
    fig.text(.5,.015,'100 paired, class-stratified animal bootstrap refits per epoch · median and 10–90% across training resamples · fixed evaluation animals',ha='center',fontsize=9)
    save(fig,'03_training_animal_sensitivity',rect=(0,.1,1,.92))
    fig,axes=plt.subplots(2,3,figsize=(15,8.5))
    for row,epoch in enumerate((5,30)):
        for ax,key,title,scale in zip(axes[row],('balanced_accuracy','roc_auc','cosine_to_full'),
                                    ('Held-out balanced accuracy','Held-out AUROC','Similarity to full plain-probe direction'),(100,1,1)):
            for weighting,color in (('plain','#2878b5'),('balanced','#b05a9c')):
                group=sorted([r for r in summaries if r['analysis']=='learning' and r['epoch']==epoch and r['weighting']==weighting],key=lambda r:r['animals_drawn'])
                x=[r['animals_drawn'] for r in group]
                ax.plot(x,[scale*r[key+'_median'] for r in group],'-o',color=color,label=weighting)
                ax.fill_between(x,[scale*r[key+'_q10'] for r in group],[scale*r[key+'_q90'] for r in group],color=color,alpha=.15)
            ax.set(title=f'E{epoch} · {title}',xlabel='Probe-training animals',xticks=[2,7,14,27])
            ax.grid(alpha=.15)
    axes[0,0].legend()
    fig.suptitle('Fixed encoder: increasing the number of labeled training animals',fontsize=15)
    fig.text(.5,.015,'Nested animal subsets: SST/VIP = 1/1, 5/2, 10/4, 19/8 · 50 draws below full cohort · bands = 10–90% across subsets, not population confidence intervals',ha='center',fontsize=9)
    save(fig,'04_decoder_learning_curve',rect=(0,.07,1,.93))
    fig,axes=plt.subplots(1,3,figsize=(14,4.5))
    for ax,key,title in zip(axes,('balanced_accuracy','sst_recall','vip_recall'),('Balanced accuracy','SST recall','VIP recall')):
        for method,color in (('default','#2878b5'),('training_animal_cv','#d27820')):
            g=[r for r in thresholds if r['threshold_method']==method]
            ax.plot(EPOCHS,[100*r[key] for r in g],'-o',color=color,label=method)
        ax.set(title=title+' (%)',xlabel='Encoder epoch',xticks=EPOCHS)
        ax.grid(alpha=.15)
    axes[0].legend(fontsize=8)
    fig.suptitle('Same fitted direction: default versus training-validated threshold',fontsize=15)
    fig.text(.5,.015,'Threshold selected only from four-fold, animal-held-out training predictions; evaluation animals never select the threshold',ha='center',fontsize=9)
    save(fig,'05_training_selected_threshold',rect=(0,.1,1,.92))


def run(args):
    store=ArtifactStore(ROOT/'artifacts')
    args.work.mkdir(parents=True,exist_ok=True)
    data,hashes,cohort=read_inputs(store)
    import sklearn
    recipe=dict(operation='vb_shared_boundary_training_animal_sensitivity_v1',embedding_cache=CACHE,
                saved_readouts=HEADS,epochs=list(EPOCHS),classifier=PARAMETERS,scaling='none',
                bootstrap=dict(repeats=args.bootstraps,unit='animal',stratify='cell_type',paired_across_epochs=True,seed=91000),
                learning=dict(epochs=[5,30],sst_vip_animals=LEVELS,repeats=args.repetitions,seed=81000,nested=True,
                              weightings=['plain','balanced'],full_cohort_repeated=False),
                threshold='4 training-animal folds stratified by class; maximize pooled OOF BA; tie closest to zero; no eval tuning',
                geometry='raw coordinates, unit-normalized readout; default signed distance; population within-class variance',
                source_sha256=file_digest(__file__),inputs_sha256=hashes,sklearn=sklearn.__version__)
    cases=make_cases(data,args.bootstraps,args.repetitions)
    cache=args.work/'cases'; cache.mkdir(exist_ok=True)
    write_json(args.work/'recipe.json',recipe)
    write_json(args.work/'case_plan.json',cases)
    # Cases are valid only for this exact recipe; avoid mixing a changed implementation on resume.
    recipe_id=store.identity('analyses',recipe)
    marker=cache/'recipe_id.txt'
    if marker.exists() and marker.read_text().strip()!=recipe_id:
        raise ValueError('Case cache belongs to a different recipe')
    marker.write_text(recipe_id+'\n')
    status=dict(computation='running',wandb='pending',started_at=datetime.now(timezone.utc).isoformat(),
                expected_fits=len(cases),artifact_id=recipe_id)
    write_json(args.work/'status.json',status)
    with tracked_execution(store,'decoder_sampling_analysis',recipe,name='VB decoder geometry and training-animal sensitivity') as tracking:
        with store.build('analyses',recipe,'VB shared boundary and probe training-animal sensitivity',
                         parents=[dict(kind='analyses',id=CACHE),dict(kind='analyses',id=HEADS)]) as (stage,aid):
            if stage is not None:
                geometry,points,boundaries=geometry_analysis(data,stage/'geometry')
                thresholds=training_threshold_analysis(data,stage/'thresholds')
                records=[]
                pending=[]
                for case in cases:
                    path=cache/(case['case_id']+'.json')
                    if path.is_file() and (cache/(case['case_id']+'.npz')).is_file():
                        records.append(json.loads(path.read_text()))
                    else:
                        pending.append(case)
                print('FITS',len(cases),'CACHED',len(records),'PENDING',len(pending),flush=True)
                with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn'),
                                         initializer=worker_init,initargs=(str(store.root),)) as pool:
                    futures={pool.submit(run_case,c):c['case_id'] for c in pending}
                    for future in as_completed(futures):
                        record,arrays=future.result()
                        np.savez_compressed(cache/(record['case_id']+'.npz'),**arrays)
                        write_json(cache/(record['case_id']+'.json'),record)
                        records.append(record)
                        if len(records)%25==0 or len(records)==len(cases):
                            print('FIT_PROGRESS',len(records),'/',len(cases),flush=True)
                            write_json(args.work/'progress.json',dict(completed=len(records),expected=len(cases)))
                records.sort(key=lambda r:r['case_id'])
                assert len(records)==len(cases)
                for epoch in (5,30):
                    full=next(r for r in records if r['analysis']=='learning' and r['epoch']==epoch and r['weighting']=='plain' and r['animals_drawn']==27)
                    with np.load(cache/(full['case_id']+'.npz'),allow_pickle=False) as z:
                        np.testing.assert_allclose(z['coef'],data[epoch]['w'],atol=1e-8,rtol=1e-7)
                        np.testing.assert_array_equal(z['eval_scores']>0,data[epoch]['query']@data[epoch]['w']+data[epoch]['b']>0)
                summaries=case_summary(records)
                csv_write(stage/'sampling_metrics.csv',records)
                csv_write(stage/'sampling_summary.csv',summaries)
                write_json(stage/'sampling_summary.json',summaries)
                write_json(stage/'case_plan.json',cases)
                write_json(stage/'inputs.json',dict(cache=CACHE,heads=HEADS,consumed_file_sha256=hashes))
                csv_write(stage/'cohort.csv',cohort)
                models=stage/'models'; models.mkdir()
                for case in cases:
                    shutil.copy2(cache/(case['case_id']+'.npz'),models/(case['case_id']+'.npz'))
                render(stage,geometry,points,summaries,thresholds)
                write_json(stage/'validation.json',dict(input_hashes_verified=True,unchanged_cohort_all_epochs=True,
                    saved_predictions_reproduced=True,full_cohort_refits_reproduce_saved_heads=True,
                    projection_and_margin_identity=True,parallel_variance_independently_verified=True,
                    training_animal_leakage=False,evaluation_selected_thresholds=False,
                    all_fits_converged=True,sampling_fits=len(records),training_cv_fits=24,
                    pretrained_encoder_changed=False))
                write_json(stage/'execution.json',dict(host=socket.gethostname(),command=sys.argv,python=sys.version,
                    resources={k:os.environ.get(k) for k in ('SLURM_JOB_ID','SLURM_STEP_ID','SLURM_CPUS_PER_TASK','OMP_NUM_THREADS')},
                    started_at=status['started_at'],finished_computation_at=datetime.now(timezone.utc).isoformat()))
                shutil.copy2(__file__,stage/'runner.py')
                for name in ('launch.sh','git_status_before.txt','authorization.json'):
                    if (args.work/name).is_file():shutil.copy2(args.work/name,stage/name)
                print('COMPUTATION COMPLETE',aid,flush=True)
        store.read('analyses',aid,verify=True)
        receipt=read_receipt(store,'analyses',aid) or {}
        status.update(computation='completed',wandb=receipt.get('state','pending'),
                      wandb_payload_complete=receipt.get('remote_payload_complete',False),
                      output=str(store.path('analyses',aid)),run_url=tracking.url if tracking else None)
        if tracking is not None:
            try:
                import wandb
                tracking.log({p.stem:wandb.Image(str(p)) for p in store.path('analyses',aid).glob('*.png')})
                status['media']='logged'
            except Exception as exc:
                status['media']='failed: '+str(exc)
    status['finished_at']=datetime.now(timezone.utc).isoformat()
    write_json(args.work/'status.json',status)
    print(json.dumps(status),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--bootstraps',type=int,default=100)
    parser.add_argument('--repetitions',type=int,default=50)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        parser.error('Use an authorized Slurm compute step')
    try:
        run(args)
    except BaseException as exc:
        args.work.mkdir(parents=True,exist_ok=True)
        write_json(args.work/'failure.json',dict(error=type(exc).__name__+': '+str(exc),time=datetime.now(timezone.utc).isoformat()))
        raise
