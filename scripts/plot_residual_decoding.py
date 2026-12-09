"""Presentation figures for the fixed-eval four-representation comparison."""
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
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.metrics = resolve_path(args.metrics)
    rows=list(csv.DictReader(args.metrics.open()))
    args.output.mkdir(parents=True,exist_ok=True)
    names=('single','residual','combined','joint')
    colors=('#D18A26','#8B60AA','#17877F','#2E65AA')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
    for task,slugs in (('cell_type',('vb',)),('region',('vb','ibl'))):
        fig,axes=plt.subplots(1,len(slugs),figsize=(8 if task=='cell_type' else 12,5.7),squeeze=False,sharey=True)
        for ax,slug in zip(axes[0],slugs):
            for j,(name,color) in enumerate(zip(names,colors)):
                data=sorted([r for r in rows if r['task']==task and r['dataset']==slug and r['representation']==name],key=lambda r:int(r['epoch']))
                assert [int(r['epoch']) for r in data]==[5,15,30]
                values=np.array([float(r['balanced_accuracy']) for r in data])*100
                lo=np.array([float(r['bootstrap_low']) for r in data])*100
                hi=np.array([float(r['bootstrap_high']) for r in data])*100
                pos=np.arange(3)+(j-1.5)*.19
                ax.bar(pos,values,width=.18,color=color,zorder=3)
                ax.errorbar(pos,values,yerr=[values-lo,hi-values],fmt='none',ecolor='#303944',capsize=2,lw=1,zorder=4)
            sample=data[0]
            chance=float(sample['chance'])*100
            ax.axhline(chance,color='#888888',ls=':',lw=1.2,zorder=2)
            title='VB SST vs VIP' if task=='cell_type' else slug.upper()+' regions'
            ax.set_title(f'{title} · {int(sample["eval_neurons"]):,} eval neurons / {sample["eval_animals"]} animals',fontsize=11,pad=12)
            ax.set(xticks=np.arange(3),xticklabels=['E5','E15','E30'],xlabel='Pretraining checkpoint',ylim=(0,105 if task=='cell_type' else 75))
            ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',color='#E6E9EC',zorder=0)
        axes[0,0].set_ylabel('Eval balanced accuracy (%)')
        labels=('VB-only' if task=='cell_type' else 'VB-/IBL-only','Residual only','Residual + single','Joint')
        handles=[Patch(facecolor=c,label=l) for c,l in zip(colors,labels)]+[Line2D([0],[0],color='#888888',ls=':',label='Chance')]
        fig.legend(handles=handles,ncol=5,loc='upper center',bbox_to_anchor=(.52,.91),frameon=False,fontsize=9)
        fig.suptitle('Cell-type decoding' if task=='cell_type' else 'Brain-region decoding',fontsize=16,fontweight='bold',y=.98)
        fig.text(.5,.075,'Subtraction and decoders fit on pretrain animals only; identical fixed eval neurons across representations.',ha='center',fontsize=8.5,color='#555555')
        fig.text(.5,.04,'Equal-prior shrinkage LDA. Error bars: 95% paired animal-bootstrap intervals, conditional on fitted models.',ha='center',fontsize=8.5,color='#555555')
        fig.subplots_adjust(left=.10 if task=='cell_type' else .075,right=.985,bottom=.20,top=.75,wspace=.13)
        for ext in ('png','pdf','svg'):fig.savefig(args.output/f'{task}_comparison.{ext}',dpi=230,facecolor='white')
        plt.close(fig)
    (args.output/'provenance.json').write_text(json.dumps(dict(source=str(args.metrics.resolve()),
        source_sha256=hashlib.sha256(args.metrics.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
    args.output = publish_output(args.output, "plot_residual_decoding", inputs=[args.metrics])


if __name__=='__main__':main()
