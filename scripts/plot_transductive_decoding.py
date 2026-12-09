"""Render separate zoomed figures from the freshly fitted transductive analysis."""
import argparse
import csv
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

from scripts.decode_transductive_six_variants import render
from scripts.publish_output import publish_output
from src.artifacts.store import ArtifactStore, file_digest, write_json

ANALYSIS='6e90c76a5a2e60206c5025670abf2cc4db67ef27b6043429fc856f6de1bb43b6'


def run(args):
    store=ArtifactStore(args.store)
    manifest=store.read('analyses',ANALYSIS,verify=False)
    source=store.path('analyses',ANALYSIS)
    for name in ('metrics.csv','coverage.csv','availability.csv','index.json'):
        if file_digest(source/name)!=manifest['files'][name]: raise ValueError('Source checksum mismatch')
    with (source/'metrics.csv').open(newline='') as stream:
        metrics=list(csv.DictReader(stream))
    for row in metrics:
        row['epoch']=int(row['epoch']); row['balanced_accuracy']=float(row['balanced_accuracy'])
    if len(metrics)!=58: raise ValueError('Incomplete source scores')
    args.output.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent,prefix='.transductive-render-') as scratch:
        render(Path(scratch),metrics)
        for path in (Path(scratch)/'figures').iterdir(): shutil.copy2(path,args.output/path.name)
    for name in ('metrics.csv','coverage.csv','availability.csv','index.json'):
        shutil.copy2(source/name,args.output/name)
    scripts=Path(__file__).parent
    for name in ('plot_transductive_decoding.py','decode_transductive_six_variants.py','decoding_plot_style.py'):
        shutil.copy2(scripts/name,args.output/name)
    write_json(args.output/'provenance.json',dict(source_analysis=ANALYSIS,
        metrics_sha256=manifest['files']['metrics.csv'],refitted=False,
        display='Three separate figures. Zoomed y ranges, ticks every 2 or 5 points, observed peak labels. Off-axis rate baselines are listed numerically in the legend.',
        scripts={name:file_digest(args.output/name) for name in ('plot_transductive_decoding.py','decode_transductive_six_variants.py','decoding_plot_style.py')}))
    with zipfile.ZipFile(args.output/'transductive_figures.zip','w',compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(args.output.iterdir()):
            if path.suffix in ('.png','.pdf','.svg','.csv','.json','.py'): archive.write(path,path.name)
    args.output = publish_output(args.output, 'plot_transductive_decoding', artifact_root=args.store,
                                 parents=[dict(kind='analyses', id=ANALYSIS)])
    print(f'Completed: {args.output}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        parser.error('Run in an authorized compute step')
    run(args)
