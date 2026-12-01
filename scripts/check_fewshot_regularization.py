"""Sensitivity check prompted by the 42M VB few-shot decline at later epochs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
from pathlib import Path
import json

from scripts.analyze_region_transfer_alignment_fewshot import (
    VARIANTS, DATASETS, NAMES, KS, REPEATS, tag, load_cohort, ridge_head, source_scale,
    bootstrap_plan, correct_counts, summarize_counts)
from scripts.analyze_42m_rates_centroids import verified_file
from scripts.plot_visual_region_decoding_epochs import write_csv

PARENT='44ff08006744686e9f1c2be24b1e60cce6121789434ec20ff09aaabcd517ba61'
ALPHAS=(.001,.01,.1)


def evaluate(task):
    import numpy as np
    from src.artifacts.store import ArtifactStore, write_json
    variant,dataset,cache,root,output=task
    cache,output=Path(cache)/tag(variant,dataset),Path(output)/tag(variant,dataset)
    output.mkdir()
    store=ArtifactStore(root)
    c=load_cohort(cache)
    with np.load(verified_file(store,'analyses',PARENT,'cohorts/'+tag(variant,dataset)+'/cohort.npz'),allow_pickle=False) as old:
        for key in c:
            np.testing.assert_array_equal(c[key],old[key])
    with np.load(verified_file(store,'analyses',PARENT,'cohorts/'+tag(variant,dataset)+'/fewshot_sample_indices.npz'),allow_pickle=False) as old:
        sampled=old['indices'].copy()
    ids,counts,weights,denominator=bootstrap_plan(c['labels'],c['animal'])
    saved,metrics,corrects,heads={},{},{},{}
    for epoch in (10,30):
        x=np.load(cache/f'E{epoch}.npy',mmap_mode='r')
        predicted=np.empty((len(ALPHAS),len(KS),REPEATS,len(x)),dtype=np.uint8)
        for fold in range(5):
            train,test=c['folds']!=fold,c['folds']==fold
            scale=source_scale(x[train])
            ws,bs=[],[]
            for alpha in ALPHAS:
                for k in KS:
                    for repeat in range(REPEATS):
                        selected=sampled[fold,repeat,:,:k].reshape(-1)
                        w,b=ridge_head(x[selected]/scale,c['labels'][selected],alpha=alpha)
                        ws.append(w/scale)
                        bs.append(b)
            scores=x[test]@np.concatenate(ws,axis=1)+np.concatenate(bs)
            predicted[:,:,:,test]=scores.reshape(test.sum(),len(ALPHAS),len(KS),REPEATS,6).argmax(axis=4).transpose(1,2,3,0)
            heads[f'E{epoch}_fold{fold}_weights']=np.stack(ws)
            heads[f'E{epoch}_fold{fold}_intercepts']=np.stack(bs)
        with np.load(verified_file(store,'analyses',PARENT,
            f'transfer_fewshot/{variant.replace(" ","-")}-E{epoch}/predictions.npz'),allow_pickle=False) as old:
            for ki,k in enumerate(KS):
                np.testing.assert_array_equal(predicted[1,ki],old[f'{NAMES[dataset]}_to_{NAMES[dataset]}_Ridge-few_k{k}'])
        for ai,alpha in enumerate(ALPHAS):
            for ki,k in enumerate(KS):
                key=f'E{epoch}_alpha{alpha}_k{k}'
                saved[key]=predicted[ai,ki]
                correct=correct_counts(c['labels'],predicted[ai,ki],ids,len(counts))
                corrects[epoch,alpha,k]=correct
                metrics[key]=dict(variant=variant,dataset=dataset,epoch=epoch,alpha=alpha,k=k,
                    **summarize_counts(correct,counts,weights,denominator))
    differences=[]
    for alpha in ALPHAS:
        for k in KS:
            delta=corrects[30,alpha,k]-corrects[10,alpha,k]
            draws=np.random.default_rng(137).integers(REPEATS,size=len(weights))
            boot=(np.einsum('ba,bac->bc',weights,delta[draws])/denominator).mean(axis=1)
            low,high=np.quantile(boot,[.025,.975])
            differences.append(dict(variant=variant,dataset=dataset,alpha=alpha,k=k,
                difference=float(np.mean(delta.sum(axis=1)/counts.sum(axis=0))),bootstrap_low=float(low),bootstrap_high=float(high)))
    np.savez_compressed(output/'predictions.npz',**saved)
    np.savez_compressed(output/'heads.npz',**heads)
    write_csv(output/'metrics.csv',list(metrics.values()))
    write_csv(output/'epoch_differences.csv',differences)
    result=dict(variant=variant,dataset=dataset,metrics=list(metrics.values()),differences=differences)
    write_json(output/'index.json',result)
    print('CHECKED '+tag(variant,dataset),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(__doc__)
    for name in ('store','cache','work'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Existing allocation required')
    from src.artifacts.store import ArtifactStore,file_digest,write_json,implementation_stamp
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    store=ArtifactStore(args.store)
    # Retain exact identities of the prepared matrices used by this follow-up.
    inputs={str(p.relative_to(args.cache)):file_digest(p) for p in args.cache.glob('*/E*.npy') if p.stem in ('E10','E30')}
    recipe=dict(operation='fewshot_regularization_sensitivity_v1',parent=PARENT,epochs=(10,30),alphas=ALPHAS,
        input_matrix_sha256=inputs,script_sha256=file_digest(__file__),implementation=implementation_stamp(),
        helper_sha256=file_digest(Path(__file__).with_name('analyze_region_transfer_alignment_fewshot.py')),
        reason='post-hoc sensitivity check of observed 42M VB decline; no hyperparameter selected from target performance',
        design='same label draws and animal folds; all other settings inherited; primary alpha=.01 predictions must reproduce exactly')
    with store.build('analyses',recipe,'Few-shot regularization sensitivity',[dict(kind='analyses',id=PARENT)]) as (stage,aid):
        if stage is not None:
            tasks=[(v,d,str(args.cache),str(args.store),str(stage)) for v in VARIANTS for d in DATASETS]
            with ProcessPoolExecutor(max_workers=6,mp_context=mp.get_context('spawn')) as pool:
                results=list(pool.map(evaluate,tasks))
            metrics=[r for s in results for r in s['metrics']]
            differences=[r for s in results for r in s['differences']]
            write_csv(stage/'metrics.csv',metrics)
            write_csv(stage/'epoch_differences.csv',differences)
            write_json(stage/'results.json',results)
            fig,axes=plt.subplots(3,3,figsize=(13,11),sharex=True,sharey=True)
            fig.subplots_adjust(top=.82,bottom=.14,left=.09,right=.98,hspace=.22,wspace=.12)
            for i,k in enumerate(KS):
                for j,dataset in enumerate(DATASETS):
                    ax=axes[i,j]
                    for variant,color in zip(VARIANTS,('#3476b5','#d07830')):
                        for epoch in (10,30):
                            rows=sorted([r for r in metrics if r['variant']==variant and r['dataset']==dataset and r['k']==k and r['epoch']==epoch],key=lambda r:r['alpha'])
                            ax.plot(ALPHAS,[100*r['balanced_accuracy'] for r in rows],label=f'{variant} E{epoch}',
                                color=color,ls='--' if epoch==10 else '-',marker='o')
                    ax.set(xscale='log',xticks=ALPHAS,ylim=(0,102))
                    ax.spines[['top','right']].set_visible(False)
                    ax.grid(axis='y',alpha=.2)
                    if i==0: ax.set_title(NAMES[dataset])
                    if j==0: ax.set_ylabel(f'{k} labels per region\nBalanced accuracy (%)')
                    if i==2: ax.set_xlabel('Ridge regularization')
            fig.suptitle('Does the few-shot comparison depend on decoder regularization?\nSame labeled neurons and held-out animals',fontsize=16,y=.97)
            fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.89),ncols=4,frameon=False)
            fig.text(.5,.035,'Post-hoc sensitivity check. Primary regularization: 0.01. Means over the same 20 label draws.\n'
                     'No regularization value selected using target performance. Paired animal/draw intervals saved in epoch_differences.csv.',ha='center',fontsize=9)
            for ext in ('png','pdf','svg'):
                fig.savefig(stage/f'fewshot_regularization.{ext}',dpi=190,facecolor='white')
            plt.close(fig)
    value=dict(analysis_id=aid,directory=str(store.path('analyses',aid)),state='complete')
    write_json(args.work/'regularization_completed.json',value)
    print(json.dumps(value),flush=True)


if __name__=='__main__':
    main()
