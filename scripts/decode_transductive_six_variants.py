"""Fresh matched animal-fold LDA fits and minimal plots for six transductive encoders."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time
import zipfile

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score

from scripts.compare_e10_visual_regions import read_dataset
from scripts.plot_cell_type_probe_epochs import cell_type_folds
from scripts.decode_pretrain_eval_cell_types import write_csv
from scripts.decoding_plot_style import label_peaks, zoom_decoding_axis
from src.artifacts.brain_region_decoding import animal_folds, beryl_gray_mapping, region_cohorts
from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json

DATASETS = {'VB':'allen_visual_behavior','IBL':'ibl_brain_wide_bench_2026'}
STYLES = {
    'VB-only 10M':('#D88B25','D'), 'IBL-only 10M':('#7B5CA5','s'),
    'Joint 10M':('#249C83','o'), 'Joint 42M wide':('#2878B5','o'),
    'Joint 42M deep':('#C45E5E','^'), 'Joint 95M standard':('#8C6D31','s'),
}
SPECS = [
    ('VB-only 10M',256,'NuCLR','nuclr-vb-only-e10-all-datasets','NuCLR-VB-only-E',(10,)),
    ('IBL-only 10M',256,'NuCLR','single-e10-ibl-both','NuCLR-IBL-only-E',(10,)),
    ('Joint 10M',256,'NuCLR','nuclr-and-rd-all-checkpoints','NuCLR-E',(5,10,15,20,25,30)),
    ('Joint 42M wide',512,'NuCLR','nuclr-42m-retained-epochs','NuCLR-42M-E',(5,15,20,25,30)),
    ('Joint 42M wide',512,'NuCLR','nuclr-42m-e10-all-datasets','NuCLR-42M-E',(10,)),
    ('Joint 42M deep',256,'NuCLR-42M-deep-standard','nuclr-42m-deep-e5-fused-means','NuCLR-42M-deep-E',(5,)),
    ('Joint 42M deep',256,'NuCLR-42M-deep-standard','nuclr-42m-deep-e10-fused-means','NuCLR-42M-deep-E',(10,)),
    ('Joint 95M standard',768,'NuCLR-95M-standard','nuclr-95m-standard-e5-e10-e20-fused-means','NuCLR-95M-standard-E',(5,10,20)),
]


def entries_from_extractions(store, root):
    entries=[]
    for variant,dimension,family,work,prefix,epochs in SPECS:
        folder=root/work
        listed=json.loads((folder/'collections.json').read_text())
        completed=json.loads((folder/'completed.json').read_text())
        published={e['collection_id'] for e in completed['collections']}
        for epoch in epochs:
            candidates=[e for e in listed if e['label']==f'{prefix}{epoch}']
            if len(candidates)!=1 or candidates[0]['collection_id'] not in published:
                raise ValueError('Missing completed collection')
            entry=dict(candidates[0],variant=variant,dimension=dimension,epoch=epoch)
            manifest=store.read('collections',entry['collection_id'],verify=False)
            recipe=manifest['recipe']; checkpoint=store.read('checkpoints',recipe['checkpoint_id'],verify=False)
            training=checkpoint['recipe']['training']
            if training['family']!=family or training['completed_epochs']!=epoch or 'embedding_layout' in recipe:
                raise ValueError('Wrong encoder family or epoch')
            index_path=store.path('collections',entry['collection_id'])/'index.json'
            if file_digest(index_path)!=manifest['files']['index.json']: raise ValueError('Corrupt index')
            index=json.loads(index_path.read_text())
            if index['dimension']!=dimension: raise ValueError('Wrong feature dimension')
            available={s['dataset_id'] for s in index['sessions']}
            entry.update(recipe=recipe,datasets=[short for short,d in DATASETS.items() if d in available],
                         checkpoint_id=recipe['checkpoint_id'],training=training)
            entries.append(entry)
    if len(entries)!=19 or len({e['label'] for e in entries})!=19: raise ValueError('Unexpected checkpoint inventory')
    return entries


def cell_indices(rows):
    selected=[]
    for i,row in enumerate(rows):
        if row.get('cell_type') not in ('Sst','Vip') or row['firing_rate_hz']<=0: continue
        if row.get('optotagging_cre_positive')!='True' or row.get('optotagged_cell_type')!=row['cell_type']:
            raise ValueError('Cell-type label lacks verified positive optotagging')
        selected.append(i)
    return np.array(selected,dtype=int)


def validate_folds(labels, animals, folds):
    seen=np.zeros(len(labels),dtype=int); assignment=np.full(len(labels),-1,dtype=int)
    for number,(train,test) in enumerate(folds):
        if set(animals[train]) & set(animals[test]): raise ValueError('Animal leakage')
        if set(train)&set(test) or len(train)+len(test)!=len(labels): raise ValueError('Invalid fold partition')
        if set(labels[train])!=set(labels): raise ValueError('Training fold lacks a class')
        seen[test]+=1; assignment[test]=number
    if np.any(seen!=1): raise ValueError('Incomplete or repeated held-out predictions')
    return assignment


def prepare_cohort(rows, dataset, task, mapping):
    if not rows or len({r['unit_uid'] for r in rows})!=len(rows): raise ValueError('Missing or duplicate units')
    if any(r['dataset_id']!=DATASETS[dataset] or not r['subject_uid'] for r in rows): raise ValueError('Invalid dataset/animal identity')
    if task=='vb_cell_type':
        indices=cell_indices(rows)
        labels=np.array([rows[i]['cell_type'] for i in indices])
    else:
        cohorts,_=region_cohorts(rows,mapping,min_neurons=50,min_animals=5)
        indices=cohorts[DATASETS[dataset]]
        labels=np.array([mapping[rows[i]['brain_region']] for i in indices])
    animals=np.array([rows[i]['subject_uid'] for i in indices])
    folds=cell_type_folds(labels,animals) if task=='vb_cell_type' else animal_folds(labels,animals)
    assignment=validate_folds(labels,animals,folds)
    return dict(indices=indices,labels=labels,animal=animals,folds=assignment,
        unit_uid=np.array([rows[i]['unit_uid'] for i in indices]),
        rates=np.array([rows[i]['firing_rate_hz'] for i in indices]),
        source_region=np.array([rows[i]['brain_region'] for i in indices]))


def fit_oof(x, labels, animals, assignment):
    classes=np.unique(labels); folds=[(np.flatnonzero(assignment!=f),np.flatnonzero(assignment==f)) for f in range(5)]
    validate_folds(labels,animals,folds)
    predicted=np.empty(len(labels),dtype=labels.dtype); heads={}; statistics=[]
    for fold,(train,test) in enumerate(folds):
        model=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto',priors=np.full(len(classes),1/len(classes)))
        model.fit(np.asarray(x[train],dtype=np.float64),labels[train])
        np.testing.assert_array_equal(model.classes_,classes)
        predicted[test]=model.predict(np.asarray(x[test],dtype=np.float64))
        heads[f'fold{fold}_coef']=model.coef_; heads[f'fold{fold}_intercept']=model.intercept_
        statistics.append(dict(fold=fold,train_neurons=len(train),test_neurons=len(test),
            train_animals=len(set(animals[train])),test_animals=len(set(animals[test]))))
    return predicted,heads,statistics


def score(x, cohort, folder, entry, task, dataset):
    folder.mkdir(parents=True)
    labels,animals=cohort['labels'],cohort['animal']
    predicted,heads,folds=fit_oof(x,labels,animals,cohort['folds'])
    classes=np.unique(labels)
    record=dict(task=task,dataset=dataset,variant=entry['variant'],model=entry['label'],epoch=entry['epoch'],
        dimensions=x.shape[1],neurons=len(labels),animals=len(set(animals)),classes=len(classes),
        balanced_accuracy=float(balanced_accuracy_score(labels,predicted)),
        macro_f1=float(f1_score(labels,predicted,average='macro',zero_division=0)),
        encoder_exposure=('unseen_dataset' if entry['variant']=='VB-only 10M' and dataset=='IBL'
                          else 'not_applicable' if entry['variant']=='Rate' else 'pretrained_on_dataset'))
    np.savez_compressed(folder/'predictions.npz',unit_uid=cohort['unit_uid'],labels=labels,animal=animals,
        folds=cohort['folds'],predictions=predicted,classes=classes,
        confusion_counts=confusion_matrix(labels,predicted,labels=classes))
    np.savez_compressed(folder/'heads.npz',classes=classes,**heads)
    write_csv(folder/'folds.csv',folds)
    recalls=recall_score(labels,predicted,labels=classes,average=None,zero_division=0)
    write_csv(folder/'class_recall.csv',[dict(label=c,recall=float(r),neurons=int(np.sum(labels==c)),
        animals=len(set(animals[labels==c]))) for c,r in zip(classes,recalls)])
    write_json(folder/'metrics.json',record)
    return record


def evaluate(task_args):
    root,entry,dataset,reference,stage_path=task_args
    store=ArtifactStore(root); stage=Path(stage_path)
    # read_dataset verifies the index and metadata checksums, validates neuron
    # means and observation counts, and records hashes of consumed arrays.
    # Per-window tensors are not used by the probes and are not read here.
    rows,x,pooling,payloads=read_dataset(store,entry,DATASETS[dataset])
    if dict(rows=digest(rows),pooling=digest(pooling))!=reference: raise ValueError('Mismatched neurons, metadata, or windows')
    if x.shape[1]!=entry['dimension']: raise ValueError('Embedding width mismatch')
    records=[]
    tasks=['vb_cell_type','vb_regions'] if dataset=='VB' else ['ibl_regions']
    for task in tasks:
        with np.load(stage/'cohorts'/f'{task}.npz',allow_pickle=False) as data:
            cohort={k:data[k].copy() for k in data.files}
        np.testing.assert_array_equal(np.array([rows[i]['unit_uid'] for i in cohort['indices']]),cohort['unit_uid'])
        result=score(x[cohort['indices']],cohort,stage/task/entry['label'],entry,task,dataset)
        records.append(result)
        print(f'FIT_COMPLETE {task} {entry["label"]} BA={result["balanced_accuracy"]:.4f}',flush=True)
    destination=stage/'provenance'/f'{entry["label"]}-{dataset}.json'
    write_json(destination,dict(entry=entry,payloads=payloads,reference=reference))
    return records


def render(stage,metrics):
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,
        'text.color':'#222222','axes.labelcolor':'#333333','xtick.color':'#444444','ytick.color':'#444444',
        'pdf.fonttype':42,'svg.fonttype':'none'})
    titles={'vb_cell_type':'VB cell type · SST / VIP','vb_regions':'VB regions','ibl_regions':'IBL regions'}
    folder=stage/'figures'; folder.mkdir()
    def draw(ax,task):
        curves=[]
        for variant,(color,marker) in STYLES.items():
            rows=sorted([r for r in metrics if r['task']==task and r['variant']==variant],key=lambda r:r['epoch'])
            if not rows: continue
            curves.append(dict(x=[r['epoch'] for r in rows],y=[100*r['balanced_accuracy'] for r in rows],color=color))
            ax.plot([r['epoch'] for r in rows],[100*r['balanced_accuracy'] for r in rows],
                color=color,marker=marker,ms=6 if len(rows)==1 else 4.8,lw=2.1,mec='white',mew=.6,
                ls='-' if len(rows)>1 else 'None',label=variant,zorder=4 if len(rows)==1 else 3)
        rate=next(r for r in metrics if r['task']==task and r['variant']=='Rate')
        ax.set(title=titles[task],xlabel='Pretraining epoch',xlim=(4,31),xticks=(5,10,15,20,25,30))
        zoom_decoding_axis(ax,curves,100*rate['balanced_accuracy'])
        ax.set_axisbelow(True); ax.grid(axis='y',color='#E8E8E8',lw=.7)
        ax.spines[['top','right']].set_visible(False)
        for edge in ('left','bottom'): ax.spines[edge].set_color('#AAAAAA'); ax.spines[edge].set_linewidth(.7)
        ax.tick_params(length=3,width=.7,color='#AAAAAA',pad=5)
        ax.title.set_fontsize(12); ax.title.set_y(1.02)
        label_peaks(ax,curves)
    def save(fig,name):
        for ext in ('png','pdf','svg'): fig.savefig(folder/f'{name}.{ext}',dpi=240,facecolor='white')
        plt.close(fig)
    for task in titles:
        fig,ax=plt.subplots(figsize=(5.8,4.9)); fig.subplots_adjust(left=.15,right=.96,bottom=.35,top=.88)
        draw(ax,task); ax.set_ylabel('Balanced accuracy (%)',labelpad=9)
        fig.legend(*ax.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.54,.015),
                   ncols=2,frameon=False,fontsize=9,columnspacing=1.6,handlelength=2.1)
        save(fig,task)


def run(args):
    started=time.monotonic(); store=ArtifactStore(args.store)
    entries=entries_from_extractions(store,args.extractions)
    mapping=beryl_gray_mapping(args.atlas)
    references={}; cohorts={}; availability=[]
    for dataset in DATASETS:
        reference=next(e for e in entries if e['variant']=='Joint 10M' and e['epoch']==5)
        rows,_,pooling,_=read_dataset(store,reference,DATASETS[dataset],with_embeddings=False)
        references[dataset]=dict(rows=digest(rows),pooling=digest(pooling))
        for task in (['vb_cell_type','vb_regions'] if dataset=='VB' else ['ibl_regions']):
            cohorts[task]=prepare_cohort(rows,dataset,task,mapping)
        for entry in entries:
            availability.append(dict(variant=entry['variant'],epoch=entry['epoch'],dataset=dataset,
                available=dataset in entry['datasets'],collection_id=entry['collection_id']))
    coverage=[dict(task=task,neurons=len(c['labels']),animals=len(set(c['animal'])),classes=len(set(c['labels'])))
              for task,c in cohorts.items()]
    recipe=dict(operation='fresh_transductive_six_variants_all_regions_v1',fresh_run_utc=datetime.now(timezone.utc).isoformat(),
        models=entries,references=references,cohorts={task:digest({k:v.tolist() for k,v in c.items()}) for task,c in cohorts.items()},
        decoder='Fresh LDA lsqr, automatic covariance shrinkage, equal class priors; full raw embeddings; no hyperparameter tuning',
        validation='Five fixed animal-held-out folds; stratified by genotype for SST/VIP and stratified group folds for regions; pooled OOF balanced accuracy',
        regions='Beryl gray matter, positive rate, >=50 neurons and >=5 animals per region across the transductive dataset',
        cell_types='All VB regions; positive-rate verified optotagged SST/VIP; no visual-cortex restriction',
        controls='Fresh raw-firing-rate LDA on exactly the same animal folds for each task',
        old_decoding_results_used=False,atlas_files={name:file_digest(args.atlas/name) for name in ('beryl.npy','allen_structure_tree.csv')},
        input_validation='Index and metadata checksums verified; consumed unit means and observation counts validated and hashed. Full per-window HDF5 checksum not recomputed.',
        display='Three separate figures with zoomed y ranges and 2- or 5-point ticks; off-axis rate values shown in legend; color-matched peak labels.',
        plot_style_sha256=file_digest(Path(__file__).with_name('decoding_plot_style.py')),
        runner_sha256=file_digest(__file__),implementation=implementation_stamp())
    write_json(args.work/'preflight.json',dict(coverage=coverage,availability=availability,references=references))
    parents=[dict(kind='collections',id=e['collection_id']) for e in entries]
    with store.build('analyses',recipe,'Fresh transductive LDA for six encoder variants',parents) as (stage,aid):
        if stage is None: raise RuntimeError('Fresh run unexpectedly resolved to an existing analysis')
        (stage/'cohorts').mkdir(); (stage/'provenance').mkdir()
        shutil.copyfile(__file__,stage/'runner.py')
        shutil.copyfile(Path(__file__).with_name('decoding_plot_style.py'),stage/'decoding_plot_style.py')
        write_csv(stage/'coverage.csv',coverage); write_csv(stage/'availability.csv',availability)
        metrics=[]
        for task,cohort in cohorts.items():
            np.savez_compressed(stage/'cohorts'/f'{task}.npz',**cohort)
            write_csv(stage/'cohorts'/f'{task}.csv',[dict(unit_uid=cohort['unit_uid'][i],animal=cohort['animal'][i],
                label=cohort['labels'][i],fold=int(cohort['folds'][i]),source_region=cohort['source_region'][i]) for i in range(len(cohort['labels']))])
            dataset='IBL' if task=='ibl_regions' else 'VB'
            metrics.append(score(cohort['rates'][:,None],cohort,stage/task/'Rate',
                dict(variant='Rate',label='Rate',epoch=0),task,dataset))
        tasks=[(str(store.root),e,d,references[d],str(stage)) for e in entries for d in e['datasets']]
        print(f'PREFLIGHT {json.dumps(coverage)}; {len(tasks)} dataset/checkpoint jobs',flush=True)
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
            futures=[pool.submit(evaluate,task) for task in tasks]
            for count,future in enumerate(as_completed(futures),1):
                metrics.extend(future.result())
                write_json(args.work/'status.json',dict(state='running',completed_jobs=count,total_jobs=len(tasks),analysis_id=aid))
        if len(metrics)!=58: raise ValueError(f'Expected 55 fresh model evaluations and 3 rate controls, got {len(metrics)}')
        metrics.sort(key=lambda r:(r['task'],r['variant'],r['epoch']))
        write_csv(stage/'metrics.csv',metrics)
        render(stage,metrics)
        write_json(stage/'index.json',dict(coverage=coverage,checkpoint_count=19,model_evaluations=55,rate_controls=3,decoder_fits=290,
            old_decoding_results_used=False,
            caveats=['IBL-only E10 has no VB embeddings; omitted from the two VB panels.',
                     'VB-only on IBL is cross-dataset transfer: that encoder did not see IBL.',
                     'All other displayed encoders saw the evaluated dataset during pretraining; animal holdout is at decoder level.',
                     'Transductive region cohorts differ from the inductive figures; absolute scores are not directly comparable.',
                     'Only available epochs plotted; single-checkpoint variants are isolated markers.',
                     'Encoder seeds, widths, training schedules and data exposure differ. No uncertainty bars requested.']))
    store.read('analyses',aid,verify=True)
    shutil.copytree(store.path('analyses',aid),args.export,dirs_exist_ok=True)
    args.figures.mkdir(parents=True,exist_ok=True)
    for p in (store.path('analyses',aid)/'figures').iterdir(): shutil.copy2(p,args.figures/p.name)
    for filename in ('metrics.csv','coverage.csv','availability.csv','index.json'):
        shutil.copy2(store.path('analyses',aid)/filename,args.figures/filename)
    write_json(args.figures/'provenance.json',dict(analysis_id=aid,recipe=recipe))
    with zipfile.ZipFile(args.figures/'transductive_figures.zip','w',compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(args.figures.iterdir()):
            if path.suffix in ('.png','.pdf','.svg','.csv','.json'): archive.write(path,arcname=path.name)
    result=dict(state='completed',analysis_id=aid,elapsed_seconds=time.monotonic()-started,decoder_fits=290,
        model_evaluations=55,rate_controls=3,figures=str(args.figures))
    for p in (args.work/'completed.json',args.work/'status.json',args.export/'completed.json'): write_json(p,result)
    print(json.dumps(result),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('store','extractions','atlas','work','export','figures'): parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'): parser.error('Authorized existing compute allocation required')
    if not 1<=args.workers<=int(os.environ.get('SLURM_CPUS_PER_TASK','1')): parser.error('CPU budget exceeded')
    args.work.mkdir(parents=True,exist_ok=True)
    write_json(args.work/'status.json',dict(state='preflight'))
    try: run(args)
    except Exception as error:
        write_json(args.work/'status.json',dict(state='failed',error=f'{type(error).__name__}: {error}')); raise


if __name__=='__main__': main()
