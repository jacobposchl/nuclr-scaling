"""Animal/session variance decomposition and neighborhood enrichment in E30 residuals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time
import numpy as np
from src.artifacts.store import ArtifactStore, file_digest, write_json

RESIDUAL='32535dbe6b84a42e6ea9a64235d7f622d3ad245d7e53ee03c1bf61b7801134f1'
METADATA='4559a40d528fbb108f7894e729c5f394745e3964bcf622599fb884d5042e0689'
UMAP='9b1235b72240147b115ca4f6b131b997b7d7913964690a75522de8e94563d203'


def read_csv(path):
    with Path(path).open() as stream:return list(csv.DictReader(stream))


def write_csv(path,rows):
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def group_projection(y,labels):
    unique,groups=np.unique(labels,return_inverse=True)
    counts=np.bincount(groups)
    sums=np.zeros((len(unique),y.shape[1]));np.add.at(sums,groups,y)
    means=sums/counts[:,None]
    fitted=means[groups]
    total=np.sum((y-y.mean(0))**2)
    between=np.sum(counts[:,None]*(means-y.mean(0))**2)
    within=np.sum((y-fitted)**2)
    np.testing.assert_allclose(between+within,total,rtol=1e-10)
    return dict(explained_fraction=float(between/total),
                shuffle_expected_fraction=float((len(unique)-1)/(len(y)-1)),
                groups=len(unique),total_variance_sum=float(total)),fitted


def categorical_r2(y,*labels):
    columns=[]
    for values in labels:
        unique,index=np.unique(values,return_inverse=True)
        columns.append(np.eye(len(unique))[index])
    design=np.column_stack(columns)
    coefficients,_,rank,_=np.linalg.lstsq(design,y,rcond=None)
    error=np.sum((y-design@coefficients)**2)
    total=np.sum((y-y.mean(0))**2)
    return dict(r2=float(1-error/total),design_rank=int(rank))


def centroid_crossvalidation(y,animals,sessions):
    """Held-out neurons within existing sessions; not generalization to unseen animals."""
    rng=np.random.default_rng(42);folds=np.empty(len(y),dtype=int)
    for session in np.unique(sessions):
        selected=np.flatnonzero(sessions==session)
        assert len(selected)>=5
        folds[rng.permutation(selected)]=np.arange(len(selected))%5
    predictions={k:np.empty_like(y) for k in ('animal','session','baseline')}
    for fold in range(5):
        train=folds!=fold;test=~train
        predictions['baseline'][test]=y[train].mean(0)
        for name,labels in (('animal',animals),('session',sessions)):
            for label in np.unique(labels[test]):
                selected=train&(labels==label)
                assert selected.any()
                predictions[name][test&(labels==label)]=y[selected].mean(0)
    total=np.sum((y-y.mean(0))**2)
    baseline=np.sum((y-predictions['baseline'])**2)
    result={}
    for name in ('animal','session'):
        error=np.sum((y-predictions[name])**2)
        result[name]=dict(r2=float(1-error/total),increment_vs_training_mean=float((baseline-error)/total))
    return result,folds


def neighborhood_scores(values,animals,sessions,queries,k=15):
    """Exact Euclidean neighbors in the full cohort for fixed random query neurons."""
    norms=np.sum(values*values,axis=1)
    neighbors=[]
    for start in range(0,len(queries),128):
        q=queries[start:start+128]
        distance=norms[q,None]+norms[None,:]-2*values[q]@values.T
        distance[np.arange(len(q)),q]=np.inf
        neighbors.append(np.argpartition(distance,k-1,axis=1)[:,:k])
    neighbors=np.concatenate(neighbors)
    result={}
    for name,labels in (('animal',animals),('session',sessions)):
        _,group,counts=np.unique(labels,return_inverse=True,return_counts=True)
        observed=float(np.mean(labels[neighbors]==labels[queries,None]))
        baseline=float(np.mean((counts[group[queries]]-1)/(len(labels)-1)))
        result[name]=dict(neighbor_agreement=observed,random_neighbor_expectation=baseline,
                          enrichment=observed/baseline,queries=len(queries),k=k)
    return result,neighbors


def analyze(task):
    root,slug,destination=task;store=ArtifactStore(root)
    metadata=read_csv(store.path('analyses',METADATA)/f'{slug}_metadata.csv')
    folder=store.path('analyses',RESIDUAL)/slug/'E30'
    original=read_csv(folder/'mapping_cohort.csv');lookup={r['unit_uid']:i for i,r in enumerate(original)}
    indices=np.array([lookup[r['unit_uid']] for r in metadata])
    assert all(original[i]['split']=='eval' and original[i]['animal']==r['animal'] for i,r in zip(indices,metadata))
    y=np.asarray(np.load(folder/'residual_embeddings.npy',mmap_mode='r')[indices],dtype=np.float64)
    animals=np.array([r['animal'] for r in metadata]);sessions=np.array([r['session'] for r in metadata])
    regions=np.array([r['region'] for r in metadata])
    assert all(len(set(animals[sessions==s]))==1 for s in set(sessions))
    animal,_=group_projection(y,animals);session,_=group_projection(y,sessions)
    region=categorical_r2(y,regions)
    region_animal=categorical_r2(y,regions,animals)
    region_session=categorical_r2(y,regions,sessions)
    increment=session['explained_fraction']-animal['explained_fraction']
    assert increment>=-1e-10
    region_adjusted=dict(region_r2=region['r2'],region_animal_r2=region_animal['r2'],region_session_r2=region_session['r2'],
        animal_increment_total_fraction=region_animal['r2']-region['r2'],
        session_increment_total_fraction=region_session['r2']-region['r2'],
        session_beyond_region_animal_total_fraction=region_session['r2']-region_animal['r2'],
        animal_fraction_of_region_residual=(region_animal['r2']-region['r2'])/(1-region['r2']),
        session_fraction_of_region_residual=(region_session['r2']-region['r2'])/(1-region['r2']),
        ranks=dict(region=region['design_rank'],region_animal=region_animal['design_rank'],region_session=region_session['design_rank']))
    crossvalidation,folds=centroid_crossvalidation(y,animals,sessions)
    xy=np.load(store.path('analyses',UMAP)/slug/'coordinates.npy')
    np.testing.assert_allclose(xy,[[float(r['umap_1']),float(r['umap_2'])] for r in metadata],rtol=0,atol=0)
    queries=np.sort(np.random.default_rng(42).choice(len(y),min(1024,len(y)),replace=False))
    neighborhoods,neighbor_arrays={},{}
    for name,values in (('embedding_512d',y),('umap_2d',xy.astype(np.float64))):
        neighborhoods[name],neighbor_arrays[name]=neighborhood_scores(values,animals,sessions,queries)
    result=dict(dataset=slug,epoch=30,neurons=len(y),animal=animal,session=session,
        session_beyond_animal_fraction=float(increment),within_session_fraction=1-session['explained_fraction'],
        region_adjusted=region_adjusted,crossvalidation=crossvalidation,neighborhoods=neighborhoods)
    out=Path(destination)/slug;out.mkdir()
    write_json(out/'metrics.json',result)
    write_csv(out/'cohort.csv',metadata)
    np.savez_compressed(out/'validation_and_neighbors.npz',neuron_folds=folds,query_indices=queries,**neighbor_arrays)
    print(json.dumps(result),flush=True)
    return result


def render(folder,results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(10,5.4),sharey=True)
    for ax,result in zip(axes,results):
        values=np.array([result['animal']['explained_fraction'],result['session_beyond_animal_fraction'],result['within_session_fraction']])*100
        bottom=0
        for value,color,label in zip(values,('#3366AA','#7B5AA6','#D8DDE3'),('Between animals','Between sessions within animal','Within sessions')):
            ax.bar(0,value,bottom=bottom,width=.55,color=color,label=label)
            if value>=3:ax.text(0,bottom+value/2,f'{value:.1f}%',ha='center',va='center',fontweight='bold',color='white' if color!='#D8DDE3' else '#303944')
            bottom+=value
        ax.set(title=f'{result["dataset"].upper()} residuals · E30',xticks=[],ylim=(0,100),xlim=(-.65,.65))
        ax.spines[['top','right','bottom']].set_visible(False)
    axes[0].set_ylabel('Residual embedding variance (%)')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.08),ncol=3,frameon=False,fontsize=9)
    fig.suptitle('Animal and session structure in the residual embeddings',fontsize=15,fontweight='bold')
    fig.text(.5,.025,'Descriptive decomposition of 512D residuals on fixed eval neurons; association includes anatomy and recording context.',ha='center',fontsize=8.5,color='#555555')
    fig.tight_layout(rect=(0,.17,1,.92))
    for ext in ('png','pdf','svg'):fig.savefig(folder/f'recording_variance.{ext}',dpi=220,facecolor='white')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store',type=Path,required=True);parser.add_argument('--work',type=Path,required=True)
    args=parser.parse_args()
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('SLURM_STEP_ID')
    assert int(os.environ.get('SLURM_CPUS_PER_TASK','1'))>=2
    store=ArtifactStore(args.store);started=time.monotonic()
    for parent in (RESIDUAL,METADATA,UMAP):store.read('analyses',parent,verify=True)
    recipe=dict(operation='residual_recording_structure_v1',residual=RESIDUAL,metadata=METADATA,umap=UMAP,
        runner_sha256=file_digest(__file__),cohort='Exact E30 supported-region eval neurons shown in the UMAPs',
        primary='Neuron-weighted centered sum-of-squares decomposition by animal, nested sessions, and within-session residuals; 512D original embeddings',
        null='Exact expected between-group fraction under random label permutation preserving group sizes: (number_groups-1)/(number_neurons-1)',
        region_adjustment='OLS categorical region means plus animal/session effects; incremental explained variance normalized by original residual total; descriptive additive adjustment, no causal interpretation',
        validation='Five seeded within-session neuron folds predict held-out neurons with training animal/session centroids; known-session prediction, not new-animal generalization',
        neighborhoods='15 exact Euclidean neighbors in full cohort, 1024 fixed random queries, seed42; original 512D and fixed 2D UMAP separately',
        caveats=['Animals and sessions are nested; their explained fractions overlap and must not be added.',
                 'Group-mean variance does not capture all nonlinear/local identity information.',
                 'Differences can include biological composition, recording effects, and confounding; region adjustment only removes additive measured-region means.',
                 'Descriptive fixed-cohort estimates; no causal attribution or population uncertainty intervals.'])
    with store.build('analyses',recipe,'Animal and session structure of E30 joint residuals',[dict(kind='analyses',id=p) for p in (RESIDUAL,METADATA,UMAP)]) as (stage,aid):
        if stage is not None:
            shutil.copyfile(__file__,stage/'runner.py')
            with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
                results=list(pool.map(analyze,[(str(store.root),s,str(stage)) for s in ('vb','ibl')]))
            write_json(stage/'results.json',results);render(stage,results)
            write_csv(stage/'summary.csv',[dict(dataset=r['dataset'],neurons=r['neurons'],animals=r['animal']['groups'],sessions=r['session']['groups'],
                animal_fraction=r['animal']['explained_fraction'],session_fraction=r['session']['explained_fraction'],
                session_beyond_animal_fraction=r['session_beyond_animal_fraction'],within_session_fraction=r['within_session_fraction'],
                animal_cv_r2=r['crossvalidation']['animal']['r2'],session_cv_r2=r['crossvalidation']['session']['r2'],
                animal_increment_after_region=r['region_adjusted']['animal_increment_total_fraction'],
                session_increment_after_region=r['region_adjusted']['session_increment_total_fraction']) for r in results])
    manifest=store.read('analyses',aid,verify=True);args.work.mkdir(parents=True,exist_ok=True)
    result=dict(state='completed',analysis_id=aid,path=str(store.path('analyses',aid)),files_verified=len(manifest['files']),elapsed_seconds=time.monotonic()-started)
    write_json(args.work/'completed.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
