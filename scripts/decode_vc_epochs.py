"""Fresh animal-held-out VC cell-type and region probes across three encoders."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time
import zipfile

import numpy as np
from sklearn.model_selection import StratifiedKFold

from scripts.compare_e10_visual_regions import read_dataset
from scripts.compare_vc_embedding_similarity import DATASET, VARIANTS, EPOCHS
from scripts.decode_pretrain_eval_cell_types import write_csv
from scripts.decode_transductive_six_variants import score, validate_folds
from scripts.decoding_plot_style import label_peaks, zoom_decoding_axis
from src.artifacts.brain_region_decoding import animal_folds, beryl_gray_mapping, region_cohorts
from src.artifacts.embedding_overview import add_coding_labels
from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json

STYLES={'Joint 42M':('#2878B5','Joint 42M'),
        'VB-only 10.5M':('#D88B25','VB-only 10M'),
        'IBL-only 10.5M':('#7B5CA5','IBL-only 10M')}


def genotype_folds(labels, animals):
    subjects=np.unique(animals)
    genotypes=[]
    for subject in subjects:
        unique=np.unique(labels[animals==subject])
        if len(unique)!=1: raise ValueError('Animal has conflicting optotagged genotypes')
        genotypes.append(unique[0])
    genotypes=np.array(genotypes)
    if min(np.sum(genotypes==c) for c in np.unique(labels))<5:
        raise ValueError('Five-fold evaluation requires five animals per cell type')
    folds=[]
    for train,test in StratifiedKFold(5,shuffle=True,random_state=42).split(subjects,genotypes):
        folds.append((np.flatnonzero(np.isin(animals,subjects[train])),np.flatnonzero(np.isin(animals,subjects[test]))))
    return folds


def select_cells(rows, lookup, types):
    indices=[]
    for i,row in enumerate(rows):
        if row['cell_type'] not in types or row['firing_rate_hz']<=0: continue
        annotation=lookup[(row['session_id'],row['unit_id'].split('/')[-1])]
        if annotation['optotagging_cre_positive']!='True' or annotation['optotagging_genotype']!=row['cell_type']:
            raise ValueError('Cell type lacks matching positive optotagging evidence')
        indices.append(i)
    return np.array(indices,dtype=int)


def prepare(args):
    store=ArtifactStore(args.store)
    entries=json.loads(args.collections.read_text())
    keys=[]
    for entry in entries:
        prefix,epoch=entry['label'].rsplit('-E',1)
        if prefix not in VARIANTS or int(epoch)!=entry['epoch']: raise ValueError('Unexpected checkpoint')
        entry['variant'],entry['dimension']=VARIANTS[prefix]
        manifest=store.read('collections',entry['collection_id'],verify=False)
        entry['recipe']=manifest['recipe']
        ckpt=store.read('checkpoints',entry['recipe']['checkpoint_id'],verify=False)
        if ckpt['recipe']['training']['completed_epochs']!=entry['epoch']: raise ValueError('Checkpoint epoch mismatch')
        index_path=store.path('collections',entry['collection_id'])/'index.json'
        if file_digest(index_path)!=manifest['files']['index.json']: raise ValueError('Invalid collection index')
        index=json.loads(index_path.read_text())
        if index['dimension']!=entry['dimension'] or not any(s['dataset_id']==DATASET for s in index['sessions']):
            raise ValueError('Wrong dimension or missing VC embeddings')
        keys.append((prefix,entry['epoch']))
    if len(keys)!=18 or set(keys)!={(v,e) for v in VARIANTS for e in EPOCHS}: raise ValueError('Expected 18 checkpoints')
    source=json.loads(args.labels.with_name('source.json').read_text())
    if file_digest(args.labels)!=source['sha256']: raise ValueError('Annotation source checksum mismatch')
    rows,_,pooling,_=read_dataset(store,entries[0],DATASET,with_embeddings=False)
    reference=dict(rows=digest(rows),pooling=digest(pooling))
    annotated=add_coding_labels(rows,args.labels)
    with args.labels.open(newline='') as stream:
        lookup={(r['session_id'],r['unit_id']):r for r in csv.DictReader(stream)}
    mapping=beryl_gray_mapping(args.atlas)
    region_indices,region_coverage=region_cohorts(rows,mapping,min_neurons=50,min_animals=5)
    cohorts={}; coverage=[]
    selections={'vc_cell_type':select_cells(annotated,lookup,args.types),'vc_regions':region_indices[DATASET]}
    for task,indices in selections.items():
        labels=np.array([annotated[i]['cell_type'] if task=='vc_cell_type' else mapping[rows[i]['brain_region']] for i in indices])
        animals=np.array([rows[i]['subject_uid'] for i in indices])
        if task=='vc_cell_type' and set(labels)!=set(args.types): raise ValueError('Missing requested cell types')
        folds=genotype_folds(labels,animals) if task=='vc_cell_type' else animal_folds(labels,animals)
        assignment=validate_folds(labels,animals,folds)
        cohorts[task]=dict(indices=indices,labels=labels,animal=animals,folds=assignment,
            unit_uid=np.array([rows[i]['unit_uid'] for i in indices]),
            rates=np.array([rows[i]['firing_rate_hz'] for i in indices]),
            source_region=np.array([rows[i]['brain_region'] for i in indices]))
        for label in np.unique(labels):
            mask=labels==label
            coverage.append(dict(task=task,label=label,neurons=int(mask.sum()),animals=len(set(animals[mask]))))
    summary=[dict(task=t,neurons=len(c['labels']),animals=len(set(c['animal'])),classes=len(set(c['labels']))) for t,c in cohorts.items()]
    write_json(args.work/'preflight.json',dict(checkpoints=len(entries),coverage=summary,class_coverage=coverage,
        variants=list(STYLES),epochs=EPOCHS,annotation_source=source))
    print('PREFLIGHT '+json.dumps(summary),flush=True)
    return entries,reference,cohorts,coverage,region_coverage


def fit_checkpoint(arguments):
    root,entry,reference,stage_path=arguments
    stage=Path(stage_path); store=ArtifactStore(root)
    rows,x,pooling,payloads=read_dataset(store,entry,DATASET)
    if dict(rows=digest(rows),pooling=digest(pooling))!=reference: raise ValueError('Unmatched neuron rows or windows')
    if x.shape[1]!=entry['dimension']: raise ValueError('Embedding width mismatch')
    metrics=[]
    for task in ('vc_cell_type','vc_regions'):
        with np.load(stage/'cohorts'/f'{task}.npz',allow_pickle=False) as data:
            cohort={k:data[k].copy() for k in data.files}
        np.testing.assert_array_equal(np.array([rows[i]['unit_uid'] for i in cohort['indices']]),cohort['unit_uid'])
        folder=stage/task/entry['label']
        record=score(x[cohort['indices']],cohort,folder,entry,task,'VC')
        record['encoder_exposure']='pretrained_on_dataset' if entry['variant']=='Joint 42M' else 'unseen_dataset'
        write_json(folder/'metrics.json',record)
        metrics.append(record)
    write_json(stage/'provenance'/f'{entry["label"]}.json',dict(entry=entry,consumed_payloads=payloads))
    print('FIT_COMPLETE '+entry['label']+' '+json.dumps({m['task']:m['balanced_accuracy'] for m in metrics}),flush=True)
    return metrics


def render(folder,metrics,types):
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,
        'pdf.fonttype':42,'svg.fonttype':'none','text.color':'#222222'})
    folder.mkdir()
    titles={'vc_cell_type':'VC cell type · '+' / '.join({'Sst':'SST','Vip':'VIP','Pvalb':'Pvalb'}[c] for c in types),
            'vc_regions':'VC regions'}
    for task,title in titles.items():
        fig,ax=plt.subplots(figsize=(5.8,4.6)); fig.subplots_adjust(left=.15,right=.96,bottom=.28,top=.87)
        curves=[]
        for variant,(color,label) in STYLES.items():
            selected=sorted([r for r in metrics if r['task']==task and r['variant']==variant],key=lambda r:r['epoch'])
            x=[r['epoch'] for r in selected]; y=[100*r['balanced_accuracy'] for r in selected]
            if tuple(x)!=EPOCHS: raise ValueError('Missing plot epochs')
            curves.append(dict(x=x,y=y,color=color))
            ax.plot(x,y,color=color,label=label,lw=2.2,marker='o',ms=4.8,mec='white',mew=.65,zorder=3)
        rate=next(r for r in metrics if r['task']==task and r['variant']=='Rate')
        ax.set(title=title,xlabel='Pretraining epoch',ylabel='Balanced accuracy (%)',xlim=(4,31),xticks=EPOCHS)
        zoom_decoding_axis(ax,curves,100*rate['balanced_accuracy'])
        ax.set_axisbelow(True); ax.grid(axis='y',color='#E8E8E8',lw=.7)
        ax.spines[['top','right']].set_visible(False)
        for side in ('left','bottom'): ax.spines[side].set_color('#AAAAAA'); ax.spines[side].set_linewidth(.7)
        ax.tick_params(length=3,width=.7,color='#AAAAAA',pad=5)
        ax.title.set_fontsize(12); ax.title.set_y(1.02)
        label_peaks(ax,curves)
        fig.legend(*ax.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.54,.015),
                   ncols=2,frameon=False,fontsize=9,columnspacing=1.6,handlelength=2.1)
        for ext in ('png','pdf','svg'): fig.savefig(folder/f'{task}.{ext}',dpi=240,facecolor='white')
        plt.close(fig)


def run(args):
    started=time.monotonic()
    entries,reference,cohorts,coverage,region_coverage=prepare(args)
    if args.preflight_only: return
    store=ArtifactStore(args.store)
    scripts=Path(__file__).parent
    dependencies=['decode_vc_epochs.py','decode_transductive_six_variants.py','compare_e10_visual_regions.py','decoding_plot_style.py']
    recipe=dict(operation='fresh_vc_three_variant_epoch_decoding_v1',fresh_run_utc=datetime.now(timezone.utc).isoformat(),
        entries=entries,reference=reference,cell_types=args.types,labels_sha256=file_digest(args.labels),
        decoder='LDA lsqr automatic covariance shrinkage, equal class priors, raw full embeddings',
        evaluation='Five fixed animal-held-out folds, pooled OOF balanced accuracy; cell types stratified at animal level; regions stratified group folds; seed 42',
        selection='All VC regions for verified positive optotagged cell types. Beryl gray regions with positive firing rate, >=50 neurons and >=5 animals.',
        encoder_exposure='Joint 42M saw VC in pretraining; VB-only and IBL-only did not. Animal holdout is at decoder level.',
        inputs='Index and metadata checksums verified; consumed means and observation counts validated and hashed; unused per-window tensors not rehashed',
        cohorts={t:digest({k:v.tolist() for k,v in c.items()}) for t,c in cohorts.items()},
        scripts={name:file_digest(scripts/name) for name in dependencies},implementation=implementation_stamp())
    with store.build('analyses',recipe,'VC cell-type and brain-region decoding across three encoders and six epochs',
                     [dict(kind='collections',id=e['collection_id']) for e in entries]) as (stage,aid):
        if stage is None: raise ValueError('Fresh run unexpectedly cached')
        (stage/'cohorts').mkdir(); (stage/'provenance').mkdir(); (stage/'scripts').mkdir()
        for name in dependencies: shutil.copy2(scripts/name,stage/'scripts'/name)
        write_csv(stage/'class_coverage.csv',coverage); write_csv(stage/'region_eligibility.csv',region_coverage)
        shutil.copy2(args.work/'preflight.json',stage/'preflight.json')
        metrics=[]
        for task,cohort in cohorts.items():
            np.savez_compressed(stage/'cohorts'/f'{task}.npz',**cohort)
            metrics.append(score(cohort['rates'][:,None],cohort,stage/task/'Rate',dict(variant='Rate',label='Rate',epoch=0),task,'VC'))
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
            futures=[pool.submit(fit_checkpoint,(str(store.root),e,reference,str(stage))) for e in entries]
            for count,future in enumerate(as_completed(futures),1):
                metrics.extend(future.result())
                write_json(args.work/'status.json',dict(state='running',completed=count,total=18,analysis_id=aid))
        if len(metrics)!=38: raise ValueError('Incomplete decoding results')
        metrics.sort(key=lambda r:(r['task'],r['variant'],r['epoch']))
        write_csv(stage/'metrics.csv',metrics)
        render(stage/'figures',metrics,args.types)
        write_json(stage/'index.json',dict(decoder_fits=190,model_evaluations=36,rate_controls=2,
            cell_types=args.types,old_decoding_results_used=False,encoder_exposure=recipe['encoder_exposure']))
    store.read('analyses',aid,verify=True)
    args.output.mkdir(parents=True,exist_ok=True)
    for path in (store.path('analyses',aid)/'figures').iterdir(): shutil.copy2(path,args.output/path.name)
    for name in ('metrics.csv','class_coverage.csv','region_eligibility.csv','preflight.json','index.json'):
        shutil.copy2(store.path('analyses',aid)/name,args.output/name)
    write_json(args.output/'provenance.json',dict(analysis_id=aid,recipe=recipe))
    with zipfile.ZipFile(args.output/'vc_decoding_figures.zip','w',compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(args.output.iterdir()):
            if path.suffix in ('.png','.pdf','.svg','.csv','.json'): archive.write(path,path.name)
    result=dict(state='completed',analysis_id=aid,elapsed_seconds=time.monotonic()-started,decoder_fits=190,figures=str(args.output))
    write_json(args.work/'completed.json',result); write_json(args.work/'status.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('store','collections','labels','atlas','work','output'): parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--types',nargs='+',choices=['Pvalb','Sst','Vip'],default=['Pvalb','Sst','Vip'])
    parser.add_argument('--preflight-only',action='store_true')
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'): parser.error('Existing authorized compute allocation required')
    if not 1<=args.workers<=int(os.environ.get('SLURM_CPUS_PER_TASK','1')): parser.error('CPU budget exceeded')
    args.work.mkdir(parents=True,exist_ok=True)
    try: run(args)
    except Exception as error:
        write_json(args.work/'status.json',dict(state='failed',error=f'{type(error).__name__}: {error}')); raise
