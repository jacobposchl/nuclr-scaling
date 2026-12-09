"""Separate VB-on-VB and IBL-on-IBL subtraction from the joint 42M encoder."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time
import numpy as np

from scripts.compare_e10_visual_regions import read_dataset
from scripts.compare_vc_embedding_similarity import active_indices,linear_cka,write_csv,VARIANTS
from scripts.residualize_joint_vc_embeddings import (
    EPOCHS,SOURCES,ALPHAS,group_folds,ridge_path,select_alpha,variance_metrics,bootstrap_metrics,
)
from src.artifacts.store import ArtifactStore,digest,file_digest,write_json

DATASETS={'VB-only 10.5M':'allen_visual_behavior','IBL-only 10.5M':'ibl_brain_wide_bench_2026'}


def load_dataset(store,entry,dataset,embeddings=True):
    manifest=store.read('collections',entry['collection_id'],verify=False)
    folder=store.path('collections',entry['collection_id'])
    if embeddings:
        for session in json.loads((folder/'index.json').read_text())['sessions']:
            if session['dataset_id']==dataset:
                relative=session['shard']+'/embeddings.h5'
                assert file_digest(folder/relative)==manifest['files'][relative]
    rows,x,pooling,payloads=read_dataset(store,dict(entry,recipe=manifest['recipe']),dataset,with_embeddings=embeddings)
    selected=active_indices(rows)
    coverage=dict(source_neurons=len(rows),included_neurons=len(selected),excluded_zero_rate_neurons=len(rows)-len(selected))
    rows=[rows[i] for i in selected]
    return rows,x[selected] if x is not None else None,pooling,payloads,coverage


def analyze(task):
    root,source,target,dataset,reference,destination,expected_folds=task
    store=ArtifactStore(root)
    rows,x,pooling,px,coverage=load_dataset(store,source,dataset)
    other,y,ypooling,py,_=load_dataset(store,target,dataset)
    assert dict(rows=digest(rows),pooling=digest(pooling))==reference
    assert dict(rows=digest(other),pooling=digest(ypooling))==reference
    x,y=x.astype(np.float64),y.astype(np.float64)
    assert x.shape==(len(rows),256) and y.shape==(len(rows),512)
    groups=np.array([r['subject_uid'] for r in rows])
    assert all(isinstance(g,str) and g for g in groups)
    folds=group_folds(groups)
    assert digest(folds.tolist())==expected_folds
    slug='vb' if source['variant'].startswith('VB') else 'ibl'
    folder=Path(destination)/slug/f'E{target["epoch"]}'
    folder.mkdir(parents=True)
    predicted=np.empty_like(y);baseline=np.empty_like(y)
    fold_records,inner_records=[],[]
    for f in range(5):
        train=folds!=f;test=~train
        assert not set(groups[train])&set(groups[test])
        alpha,losses=select_alpha(x[train],y[train],groups[train],42+f)
        _,w,b=next(ridge_path(x[train],y[train],(alpha,)))
        predicted[test]=x[test]@w+b;baseline[test]=y[train].mean(0)
        residual=y[test]-predicted[test]
        fold_records.append(dict(fold=f,alpha=alpha,training_animals=len(set(groups[train])),test_animals=len(set(groups[test])),
            test_neurons=int(test.sum()),residual_original_cka=linear_cka(y[test],residual),
            prediction_original_cka=linear_cka(y[test],predicted[test]),**variance_metrics(y[test],residual)))
        inner_records.extend(dict(outer_fold=f,alpha=a,validation_mse=float(loss)) for a,loss in zip(ALPHAS,losses))
        np.savez_compressed(folder/f'fold_{f}_map.npz',weights=w,intercept=b,alpha=alpha,
            train_mean_x=x[train].mean(0),train_mean_y=y[train].mean(0),
            train_animals=np.unique(groups[train]),test_animals=np.unique(groups[test]))
    residual=y-predicted
    per_animal=[]
    for group in np.unique(groups):
        mask=groups==group
        per_animal.append(dict(animal=group,fold=int(folds[mask][0]),neurons=int(mask.sum()),
            residual_original_cka=linear_cka(y[mask],residual[mask]),**variance_metrics(y[mask],residual[mask])))
    np.save(folder/'residual_embeddings.npy',residual.astype(np.float32));np.save(folder/'folds.npy',folds)
    write_csv(folder/'fold_metrics.csv',fold_records);write_csv(folder/'inner_validation.csv',inner_records)
    write_csv(folder/'per_animal.csv',per_animal)
    record=dict(epoch=target['epoch'],dataset=dataset,source=source['variant'],target='Joint 42M',neurons=len(y),animals=len(set(groups)),
        **variance_metrics(y,residual),**bootstrap_metrics(y,residual,groups),
        shared_r2_vs_training_mean=float(1-np.sum(residual**2)/np.sum((y-baseline)**2)),
        residual_original_cka=linear_cka(y,residual),prediction_original_cka=linear_cka(y,predicted),
        mean_within_animal_residual_original_cka=float(np.mean([r['residual_original_cka'] for r in per_animal])),
        residual_prediction_cross_term_fraction=float(2*np.sum((residual-residual.mean(0))*(predicted-predicted.mean(0)))/np.sum((y-y.mean(0))**2)))
    write_json(folder/'metrics.json',record)
    write_json(folder/'provenance.json',dict(source=source,target=target,dataset=dataset,source_payloads=px,target_payloads=py,reference=reference,coverage=coverage))
    print(f'{slug.upper()} E{target["epoch"]}: {100*record["residual_variance_fraction"]:.2f}% remaining',flush=True)
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store',type=Path,required=True)
    parser.add_argument('--collections',type=Path,required=True)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('SLURM_STEP_ID')
    assert 1<=args.workers<=int(os.environ['SLURM_CPUS_PER_TASK'])
    started=time.monotonic();store=ArtifactStore(args.store)
    entries=[e for e in json.loads(args.collections.read_text()) if e['epoch'] in EPOCHS]
    for e in entries:e['variant'],e['dimension']=VARIANTS[e['label'].rsplit('-E',1)[0]]
    assert len(entries)==9
    references,cohorts,coverage,fold_hashes={},{},{},{}
    for name,dataset in DATASETS.items():
        entry=next(e for e in entries if e['epoch']==5 and e['variant']=='Joint 42M')
        rows,_,pooling,_,counts=load_dataset(store,entry,dataset,embeddings=False)
        folds=group_folds(np.array([r['subject_uid'] for r in rows]))
        references[dataset]=dict(rows=digest(rows),pooling=digest(pooling))
        fold_hashes[dataset]=digest(folds.tolist())
        cohorts[dataset]=[dict(unit_uid=r['unit_uid'],animal=r['subject_uid'],session=r['session_uid'],
            original_split=r['split'],outer_fold=int(f)) for r,f in zip(rows,folds)]
        coverage[dataset]=dict(**counts,animals=len({r['subject_uid'] for r in rows}),sessions=len({r['session_uid'] for r in rows}),
            pretrain_neurons=sum(r['split']=='pretrain' for r in rows),eval_neurons=sum(r['split']=='eval' for r in rows))
    recipe=dict(operation='joint_source_matched_crossfitted_subtraction_v1',models=entries,epochs=EPOCHS,
        source_datasets=DATASETS,references=references,fold_hashes=fold_hashes,alphas=ALPHAS,
        runner_sha256=file_digest(__file__),helper_sha256=file_digest(Path(__file__).with_name('residualize_joint_vc_embeddings.py')),
        reader_sha256=file_digest(Path(__file__).with_name('compare_e10_visual_regions.py')),
        method='VB-only to joint on VB neurons; IBL-only to joint on IBL neurons; independent matched-epoch ridge maps with intercept; penalty relative to mean source feature variance',
        cohort='All positive-rate neurons in each available extraction, including original pretrain and eval sessions; grouped by animal',
        validation='Five outer animal folds, three inner animal folds select ridge by neuron-weighted MSE; seed42; stronger penalty breaks ties',
        uncertainty='10000 bootstrap animal resamples of fixed cross-fitted residuals; no refitting; seed42',
        caveats=['Descriptive cross-fitted analysis across all available neurons; not a dedicated external eval analysis.',
                 'Encoder pretraining includes original pretrain animals; holdout applies only to mappings.',
                 'Residual variance is not unique biological information and may include nonlinear shared signal, mapping error, and noise.',
                 'Joint has 42M parameters/512 dimensions; single-dataset encoders have 10.5M/256.',
                 'No VC neurons, no VC-only encoder, no sequential subtraction.'])
    args.work.mkdir(parents=True,exist_ok=True)
    with store.build('analyses',recipe,'Joint VB and IBL residuals after respective single-dataset prediction',
                     [dict(kind='collections',id=e['collection_id']) for e in entries]) as (stage,aid):
        if stage is not None:
            shutil.copyfile(__file__,stage/'runner.py')
            write_json(stage/'coverage.json',coverage)
            for dataset,rows in cohorts.items():
                slug='vb' if dataset=='allen_visual_behavior' else 'ibl'
                write_csv(stage/f'{slug}_cohort.csv',rows)
            tasks=[]
            for epoch in EPOCHS:
                target=next(e for e in entries if e['epoch']==epoch and e['variant']=='Joint 42M')
                for name,dataset in DATASETS.items():
                    source=next(e for e in entries if e['epoch']==epoch and e['variant']==name)
                    tasks.append((str(store.root),source,target,dataset,references[dataset],str(stage),fold_hashes[dataset]))
            metrics=[]
            with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
                for future in as_completed([pool.submit(analyze,t) for t in tasks]):metrics.append(future.result())
            metrics.sort(key=lambda r:(r['source'],r['epoch']))
            write_csv(stage/'metrics.csv',metrics)
            write_json(stage/'index.json',dict(comparisons=6,epochs=EPOCHS,coverage=coverage,caveats=recipe['caveats']))
    result=dict(state='completed',analysis_id=aid,path=str(store.path('analyses',aid)),elapsed_seconds=time.monotonic()-started)
    write_json(args.work/'completed.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
