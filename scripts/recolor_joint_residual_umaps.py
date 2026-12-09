"""Recolor frozen E30 residual UMAPs by animal, session, and firing rate."""
import argparse
import colorsys
from collections import Counter
import csv
import json
import os
from pathlib import Path
import shutil
import numpy as np
from src.artifacts.store import ArtifactStore, file_digest, write_json

PARENT='9b1235b72240147b115ca4f6b131b997b7d7913964690a75522de8e94563d203'
METADATA='fa86f77d727ae9375b21f3c793897cd79402e039917cb377b6190a0a2b937f5f'


def read_csv(path):
    with Path(path).open() as stream:return list(csv.DictReader(stream))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store',type=Path,required=True)
    parser.add_argument('--work',type=Path,required=True)
    args=parser.parse_args()
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('SLURM_STEP_ID')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm,to_hex
    from matplotlib.lines import Line2D
    from matplotlib.cm import ScalarMappable
    store=ArtifactStore(args.store)
    store.read('analyses',PARENT,verify=True)
    metadata_manifest=store.read('analyses',METADATA,verify=False)
    metadata_path=store.path('analyses',METADATA)/'cohort.csv'
    assert file_digest(metadata_path)==metadata_manifest['files']['cohort.csv']
    raw=read_csv(metadata_path);lookup={r['unit_uid']:r for r in raw}
    assert len(lookup)==len(raw)
    data={};coordinates={};rate_values=[]
    for slug in ('vb','ibl'):
        source=store.path('analyses',PARENT)/slug
        rows=read_csv(source/'coordinates.csv');xy=np.load(source/'coordinates.npy')
        assert len({r['unit_uid'] for r in rows})==len(rows)
        for r in rows:
            meta=lookup[r['unit_uid']]
            assert meta['split']=='eval' and meta['animal']==r['animal'] and meta['beryl_region']==r['region']
            r.update(session=meta['session'],firing_rate_hz=float(meta['firing_rate_hz']))
            assert np.isfinite(r['firing_rate_hz']) and r['firing_rate_hz']>0
            rate_values.append(r['firing_rate_hz'])
        np.testing.assert_allclose(xy,[[float(r['umap_1']),float(r['umap_2'])] for r in rows],rtol=0,atol=0)
        data[slug]=rows;coordinates[slug]=xy
    # Same physical rate maps to the same color in both panels. Show the full range.
    low,high=float(min(rate_values)),float(max(rate_values))
    norm=LogNorm(vmin=low,vmax=high)
    recipe=dict(operation='recolor_residual_umaps_v1',parent=PARENT,metadata=METADATA,
                metadata_sha256=file_digest(metadata_path),runner_sha256=file_digest(__file__),
                geometry='Exact saved coordinates, neurons, and seeded draw order; no UMAP refitting',
                colorways=['animal','session','firing_rate'],rate_scale=dict(normalization='logarithmic',vmin_hz=low,vmax_hz=high,clipping=False))
    with store.build('analyses',recipe,'Residual UMAPs by animal, session, and firing rate',
                     [dict(kind='analyses',id=PARENT),dict(kind='analyses',id=METADATA)]) as (stage,aid):
        if stage is not None:
            shutil.copyfile(__file__,stage/'runner.py')
            plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none','font.size':10})
            palettes={};summaries={}
            for slug,rows in data.items():
                with (stage/f'{slug}_metadata.csv').open('w',newline='') as stream:
                    writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
                summaries[slug]=dict(neurons=len(rows),animals=len({r['animal'] for r in rows}),sessions=len({r['session'] for r in rows}))
            for field,title in (('animal','animal'),('session','recording session'),('firing_rate_hz','firing rate')):
                continuous=field=='firing_rate_hz'
                fig,axes=plt.subplots(1,2,figsize=(14,8.5))
                for ax,slug in zip(axes,('vb','ibl')):
                    rows=data[slug];xy=coordinates[slug];order=np.random.default_rng(42).permutation(len(rows))
                    if continuous:
                        colors=np.array([r[field] for r in rows]);options=dict(cmap='viridis',norm=norm)
                    else:
                        categories=sorted({r[field] for r in rows})
                        palette={c:to_hex(plt.get_cmap('tab20')(i) if len(categories)<=20 else
                                         colorsys.hsv_to_rgb((i*.618033988749895)%1,.75,.85)) for i,c in enumerate(categories)}
                        palettes[f'{slug}/{field}']=palette
                        colors=np.array([palette[r[field]] for r in rows]);options={}
                        counts=Counter(r[field] for r in rows)
                        labels={c:c.split('/')[-1] if field=='animal' else c for c in categories}
                        # UUID session labels use unique short prefixes; full IDs remain in metadata.
                        if field=='session':labels={c:c[:8] if '-' in c else c for c in categories}
                        assert len(set(labels.values()))==len(labels)
                        handles=[Line2D([],[],marker='o',ls='none',color=palette[c],markersize=5,
                                        label=f'{labels[c]} ({counts[c]:,})') for c in categories]
                        ax.legend(handles=handles,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.10),
                                  frameon=False,fontsize=8,columnspacing=1,handletextpad=.3)
                    ax.scatter(xy[order,0],xy[order,1],c=colors[order],s=3 if slug=='vb' else 7,
                               alpha=1 if continuous else .75,linewidths=0,rasterized=True,**options)
                    ax.set_title(f'Joint − predicted from {slug.upper()}-only\n{len(rows):,} {slug.upper()} eval neurons',fontsize=12,pad=12)
                    ax.set(xticks=[],yticks=[],xlabel='UMAP 1',ylabel='UMAP 2')
                    ax.set_aspect('equal',adjustable='datalim');ax.spines[['top','right']].set_visible(False);ax.margins(.04)
                fig.suptitle(f'E30 residual embeddings · colored by {title}',fontsize=17,fontweight='bold',y=.98)
                fig.text(.5,.93,'Same neurons, coordinates, and point order as the brain-region figure; no UMAP refitting.',ha='center',fontsize=10,color='#555555')
                if continuous:
                    fig.subplots_adjust(left=.06,right=.89,bottom=.12,top=.81,wspace=.18)
                    cax=fig.add_axes([.925,.22,.015,.48])
                    cb=fig.colorbar(ScalarMappable(norm=norm,cmap='viridis'),cax=cax)
                    cb.set_label('Firing rate (Hz; logarithmic scale)')
                    fig.text(.5,.025,f'Shared full-range rate scale: {low:.3g}–{high:.3g} Hz. Colors show original mean firing rate, not a rate residual.',ha='center',fontsize=9,color='#555555')
                else:
                    fig.subplots_adjust(left=.06,right=.98,bottom=.32,top=.81,wspace=.18)
                    fig.text(.5,.025,'Legend counts are neurons. Animal/session palettes are assigned separately within each dataset.',ha='center',fontsize=9,color='#555555')
                stem='residual_umaps_'+('firing_rate' if continuous else field)
                for ext in ('png','pdf','svg'):fig.savefig(stage/f'{stem}.{ext}',dpi=220,facecolor='white')
                plt.close(fig)
            write_json(stage/'color_scales.json',dict(palettes=palettes,firing_rate=recipe['rate_scale']))
            write_json(stage/'index.json',dict(cohorts=summaries,coordinates_unchanged=True,metadata_verified=True))
    manifest=store.read('analyses',aid,verify=True)
    args.work.mkdir(parents=True,exist_ok=True)
    result=dict(state='completed',analysis_id=aid,path=str(store.path('analyses',aid)),files_verified=len(manifest['files']))
    write_json(args.work/'completed.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
