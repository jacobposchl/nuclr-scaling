"""Two-panel figure showing only residual joint embedding variance."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts.lifecycle import resolve_path
from scripts.publish_output import publish_output
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--datasets',nargs=2,choices=['VB','IBL','VC'],required=True)
    args=parser.parse_args()
    args.metrics = resolve_path(args.metrics)
    metrics=list(csv.DictReader(args.metrics.open()))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(9.5,5.2),sharey=True)
    panels=[]
    ids={'VB':'allen_visual_behavior','IBL':'ibl_brain_wide_bench_2026','VC':'allen_visual_coding'}
    for i,(ax,source,dataset,color) in enumerate(zip(axes,['VB-only 10.5M','IBL-only 10.5M'],args.datasets,['#2459A6','#11867C'])):
        rows=sorted([r for r in metrics if r['source']==source],key=lambda r:int(r['epoch']))
        assert [int(r['epoch']) for r in rows]==[5,15,30]
        assert all(r.get('dataset',ids[dataset])==ids[dataset] for r in rows)
        values=np.array([float(r['residual_variance_fraction']) for r in rows])*100
        lo=np.array([float(r['residual_variance_fraction_ci_low']) for r in rows])*100
        hi=np.array([float(r['residual_variance_fraction_ci_high']) for r in rows])*100
        assert np.all((values>=0)&(values<=100))
        ax.bar(range(3),values,width=.62,color=color,zorder=3)
        ax.errorbar(range(3),values,yerr=[values-lo,hi-values],fmt='none',ecolor='#29323D',capsize=4,zorder=4)
        for j,(v,h) in enumerate(zip(values,hi)):
            ax.text(j,h+2,f'{v:.1f}%',ha='center',va='bottom',fontweight='bold',fontsize=12)
        ax.text(-.10,1.10,'AB'[i],transform=ax.transAxes,fontweight='bold',fontsize=15)
        ax.set_title(f'{dataset} structure · {source.split(" 10")[0]} → joint',loc='left',pad=29,fontsize=12,fontweight='bold')
        ax.text(0,1.035,f'Evaluated on {dataset} neurons',transform=ax.transAxes,color='#555555',fontsize=10)
        ax.set_xticks(range(3),['E5','E15','E30']);ax.set_xlabel('Pretraining checkpoint',labelpad=9)
        ax.set_ylim(0,100);ax.set_yticks(range(0,101,20));ax.grid(axis='y',color='#E5E8EB',zorder=0)
        ax.spines['left'].set_color('#AAAAAA');ax.spines['bottom'].set_color('#AAAAAA')
        panels.append(dict(dataset=dataset,source=source,neurons=int(rows[0]['neurons']),animals=int(rows[0]['animals'])))
    axes[0].set_ylabel('Joint embedding variance remaining (%)',labelpad=10)
    fig.suptitle('Joint structure remaining after linear subtraction',x=.085,y=.97,ha='left',fontsize=15,fontweight='bold')
    fig.text(.085,.083,'Each single-dataset encoder predicts the joint 42M embedding independently.',fontsize=9.5,color='#555555')
    fig.text(.085,.045,'Mappings evaluated on held-out animals; error bars show 95% animal-bootstrap intervals.',fontsize=9.5,color='#555555')
    fig.subplots_adjust(left=.085,right=.98,bottom=.23,top=.75,wspace=.18)
    args.output.mkdir(parents=True,exist_ok=True)
    for ext in ('png','pdf','svg'):
        fig.savefig(args.output/f'joint_residual_remaining.{ext}',dpi=240,facecolor='white')
    plt.close(fig)
    (args.output/'provenance.json').write_text(json.dumps(dict(source=str(args.metrics.resolve()),
        source_sha256=hashlib.sha256(args.metrics.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),panels=panels),indent=2)+'\n')
    args.output = publish_output(args.output, "plot_joint_residual_remaining", inputs=[args.metrics])
    print(json.dumps(dict(output=str(args.output),panels=panels)))


if __name__=='__main__':main()
