"""Independent UMAPs of held-out VB and IBL residuals, colored by Beryl region."""
import argparse
import colorsys
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time

import numpy as np
from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

PARENT = '32535dbe6b84a42e6ea9a64235d7f622d3ad245d7e53ee03c1bf61b7801134f1'
OPTIONS = dict(n_components=2, n_neighbors=15, min_dist=.1, metric='euclidean',
               random_state=42, transform_seed=42, n_jobs=1)


def read_csv(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def fit_panel(task):
    parent, epoch, slug, destination = task
    from umap import UMAP
    source = Path(parent)/slug/f'E{epoch}'
    original = read_csv(source/'mapping_cohort.csv')
    cohort = [r for r in read_csv(source/'region/cohort.csv') if r['split']=='eval']
    lookup = {r['unit_uid']:i for i,r in enumerate(original)}
    assert len(lookup)==len(original)
    indices = np.array([lookup[r['unit_uid']] for r in cohort])
    assert all(original[i]['split']=='eval' and original[i]['animal']==r['animal'] for i,r in zip(indices,cohort))
    all_residuals = np.load(source/'residual_embeddings.npy', mmap_mode='r')
    assert all_residuals.shape==(len(original),512)
    values = np.array(all_residuals[indices],dtype=np.float32)
    assert np.isfinite(values).all() and len(set(r['unit_uid'] for r in cohort))==len(cohort)
    print(f'Fitting {slug.upper()}: {len(cohort):,} eval neurons, {len(set(r["label"] for r in cohort))} regions',flush=True)
    xy = UMAP(**OPTIONS).fit_transform(values)
    assert xy.shape==(len(cohort),2) and np.isfinite(xy).all()
    folder = Path(destination)/slug; folder.mkdir()
    np.save(folder/'coordinates.npy',xy)
    with (folder/'coordinates.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['unit_uid','animal','region','umap_1','umap_2'])
        writer.writeheader()
        for r,point in zip(cohort,xy):
            writer.writerow(dict(unit_uid=r['unit_uid'],animal=r['animal'],region=r['label'],umap_1=float(point[0]),umap_2=float(point[1])))
    info=dict(dataset=slug,epoch=epoch,neurons=len(cohort),animals=len(set(r['animal'] for r in cohort)),
              regions=len(set(r['label'] for r in cohort)),source_indices=indices.tolist(),
              input_residual_sha256=file_digest(source/'residual_embeddings.npy'),
              mapping_cohort_sha256=file_digest(source/'mapping_cohort.csv'),
              decoder_cohort_sha256=file_digest(source/'region/cohort.csv'))
    write_json(folder/'provenance.json',info)
    print(f'Completed {slug.upper()} UMAP',flush=True)
    return {k:v for k,v in info.items() if k!='source_indices'}


def render(folder,epoch):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none','font.size':11})
    data={slug:read_csv(folder/slug/'coordinates.csv') for slug in ('vb','ibl')}
    regions=sorted({r['region'] for rows in data.values() for r in rows})
    palette={r:to_hex(colorsys.hsv_to_rgb((i*.618033988749895)%1,
                [.72,.90,.57,.82][i%4],[.80,.63,.96,.91][(i//4)%4])) for i,r in enumerate(regions)}
    write_json(folder/'region_colors.json',palette)
    fig,axes=plt.subplots(1,2,figsize=(14,11.5))
    for ax,slug,letter in zip(axes,('vb','ibl'),('A','B')):
        rows=data[slug]; xy=np.load(folder/slug/'coordinates.npy')
        np.testing.assert_allclose(xy,np.array([[float(r['umap_1']),float(r['umap_2'])] for r in rows]))
        labels=np.array([r['region'] for r in rows]); order=np.random.default_rng(42).permutation(len(rows))
        ax.scatter(xy[order,0],xy[order,1],c=[palette[r] for r in labels[order]],
                   s=3 if slug=='vb' else 7,alpha=.75,linewidths=0,rasterized=True)
        ax.set_title(f'Joint − predicted from {slug.upper()}-only\n{len(rows):,} {slug.upper()} eval neurons · {len(set(labels))} Beryl regions',fontsize=12,pad=14)
        ax.text(-.04,1.09,letter,transform=ax.transAxes,fontsize=17,fontweight='bold')
        ax.set(xticks=[],yticks=[],xlabel='UMAP 1',ylabel='UMAP 2')
        ax.set_aspect('equal',adjustable='datalim'); ax.spines[['top','right']].set_visible(False)
        ax.margins(.04)
        handles=[Line2D([],[],marker='o',ls='none',color=palette[r],markersize=4,
                        label=f'{r} ({np.sum(labels==r):,})') for r in sorted(set(labels))]
        ax.legend(handles=handles,ncol=4,loc='upper center',bbox_to_anchor=(.5,-.09),
                  frameon=False,fontsize=7.5,columnspacing=1,handletextpad=.3,labelspacing=.55)
    fig.suptitle(f'Joint residual embeddings · E{epoch}',fontsize=18,fontweight='bold',y=.975)
    fig.text(.5,.935,'Brain-region colors are consistent across panels; UMAPs are fitted independently.',ha='center',fontsize=11,color='#555555')
    fig.text(.5,.035,'512D residuals; no PCA, feature scaling, or rate subtraction. UMAP: Euclidean, 15 neighbors, min_dist 0.1, seed 42.',ha='center',fontsize=9,color='#555555')
    fig.text(.5,.015,'Subtraction maps fit on pretrain animals only. Displayed neurons match supported-region decoding eval cohorts.',ha='center',fontsize=9,color='#555555')
    fig.subplots_adjust(left=.06,right=.98,bottom=.40,top=.85,wspace=.18)
    for ext in ('png','pdf','svg'):fig.savefig(folder/f'residual_umaps_E{epoch}.{ext}',dpi=220,facecolor='white')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store',type=Path,required=True)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--epoch',type=int,choices=(5,15,30),default=30)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        parser.error('An authorized compute step is required; never run on a login node')
    if int(os.environ.get('SLURM_CPUS_PER_TASK','1'))<2:parser.error('Two allocated CPUs required')
    started=time.monotonic();store=ArtifactStore(args.store)
    store.read('analyses',PARENT,verify=True);parent=store.path('analyses',PARENT)
    recipe=dict(operation='residual_eval_umaps_v1',parent=PARENT,epoch=args.epoch,options=OPTIONS,
        cohort='Exact supported-region eval neurons from preceding decoding analysis; no subsampling',
        features='Raw 512D residuals after respective VB-only or IBL-only pretrain-fitted maps; no PCA/scaling/rate subtraction',
        colors='Beryl regions, same color for same region across panels; labels used only after projection',
        runner_sha256=file_digest(__file__),implementation=implementation_stamp())
    args.work.mkdir(parents=True,exist_ok=True)
    with store.build('analyses',recipe,'E30 residual UMAPs colored by brain region',[dict(kind='analyses',id=PARENT)]) as (stage,aid):
        if stage is not None:
            shutil.copyfile(__file__,stage/'runner.py')
            write_json(args.work/'status.json',dict(state='fitting',analysis_id=aid))
            tasks=[(str(parent),args.epoch,slug,str(stage)) for slug in ('vb','ibl')]
            with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
                panels=list(pool.map(fit_panel,tasks))
            render(stage,args.epoch)
            write_json(stage/'index.json',dict(panels=panels,caveats=[
                'Separate UMAP axes have no common alignment; distances and cluster sizes are not calibrated information measures.',
                'Region labels do not enter UMAP fitting. Animal/session effects can contribute to visible clusters.',
                'IBL has many regions; consult saved coordinates and region-color table for exact labels.']))
    manifest=store.read('analyses',aid,verify=True)
    result=dict(state='completed',analysis_id=aid,path=str(store.path('analyses',aid)),
                files_verified=len(manifest['files']),elapsed_seconds=time.monotonic()-started)
    for name in ('status.json','completed.json'):write_json(args.work/name,result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
