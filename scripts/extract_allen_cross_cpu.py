"""Matched CPU extraction of both final Allen encoders on both datasets."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch_brain.batching import collate
from src.artifacts.collections import expand_selection
from src.artifacts.inference import forward_windows, prepare_inference
from src.artifacts.parallel_extract import extract_many_parallel
from src.artifacts.inputs import add_input_args, extraction_path, parse_handoff
from src.artifacts.store import ArtifactStore, write_json
from src.artifacts.tracking import tracked_execution
from src.datasets.allen_sessions import AllenRegistry, windows
from src.models.unit_encoders.nuclr import NuCLR


def benchmark(config,work,store):
    registry=AllenRegistry(config['registry'])
    model=NuCLR.from_pretrained(extraction_path(store, config['checkpoints'][0])).float().eval()
    prepare_inference(model,'cpu',config.get('cpu_dtype','float32'))
    torch.set_num_interop_threads(1)
    records=[]
    for dataset in ['allen_visual_behavior','allen_visual_coding']:
        selected=next(s for s in expand_selection(registry,config['datasets']) if s['dataset_id']==dataset)
        desc=registry.describe(dataset,selected['session_id'])
        bounds=list(windows(desc['intervals'],model.ctx_duration,model.ctx_duration))[:2]
        prepared=[model.tokenize(registry.window(dataset,selected['session_id'],a,b,desc)) for a,b in bounds]
        reference=None
        for threads in [1,2,4]:
            torch.set_num_threads(threads)
            for batch in [1,2]:
                tokens=collate(prepared[:batch]);start=time.monotonic()
                values=forward_windows(model,tokens,batch,len(desc['rows']),'cpu')
                seconds=time.monotonic()-start
                if reference is None: reference=values[0]
                np.testing.assert_allclose(values[0],reference,atol=2e-4,rtol=2e-4)
                records.append(dict(dataset=dataset,units=len(desc['rows']),threads=threads,batch=batch,seconds=seconds,seconds_per_window=seconds/batch))
                print('BENCHMARK',json.dumps(records[-1]),flush=True)
    count=config.get('cpu_processes',5);batch=config.get('cpu_batch_windows',2);inputs=config.get('cpu_input_workers',2)
    per_window=np.mean([r['seconds_per_window'] for r in records if r['threads']==2 and r['batch']==batch])
    estimate=per_window*(43978+27175)*2/count
    result=dict(records=records,extraction_processes=count,inference_threads_each=2,input_workers_each=inputs,
                estimated_forward_seconds=estimate,estimated_forward_hours=estimate/3600,
                estimate_note='Two checkpoints, all 161 recordings; excludes preparation/I/O/publication and population-size variation',
                batch_thread_equivalence_verified=True)
    write_json(work/'cpu-benchmark.json',result)
    return result


def main(args):
    work=args.work.resolve();config=json.loads((work/'cross-extraction.json').read_text())
    inputs = parse_handoff(args.eden_inputs, args.host)
    store = ArtifactStore(config['store'], inputs=inputs)
    bench=benchmark(config,work,store)
    with tracked_execution(store,'embedding_extraction',dict(config=config,benchmark=bench),
                           name='VB + VC final encoders · matched CPU cross-dataset extraction',group='research-log-50k-20261209'):
        write_json(work/'cross-status.json',dict(state='extracting',benchmark=bench))
        products=extract_many_parallel(config,inputs=inputs,gpu_count=config.get('cpu_processes',5),workers=config.get('cpu_input_workers',2),
                                       batch_windows=config.get('cpu_batch_windows',2),max_batch_units=4000,device='cpu')
        assert len(products)==2
        for product in products:
            store.read('collections',product['collection_id'],verify=True)
        write_json(work/'cross-status.json',dict(state='completed',products=products,
                   validation='all session coverage, source fingerprints, observation counts and complete payload checksums verified',
                   tracking_status='disabled'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True)
    add_input_args(p)
    args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'): p.error('Authorized CPU allocation required')
    main(args)
