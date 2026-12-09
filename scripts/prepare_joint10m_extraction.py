"""Validate retained checkpoint identity and the matched extraction cohort."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re

from scripts.queue_extraction_after_training import atomic_json
from src.artifacts.checkpoint_discovery import checkpoint_records
from src.artifacts.lifecycle import resolve_path, working_path


def unique_checkpoints(records):
    selected=[]; aliases=[]; seen={}; used_labels=set()
    for record in sorted(records,key=lambda r:(r['epoch'],not Path(r.get('logical_path', r['path'])).stem.startswith('epoch_'),r['path'])):
        key=(record['epoch'],record['model_sha256'])
        if key in seen:
            aliases.append(dict(path=record['path'],same_encoder_as=seen[key]['path'],epoch=record['epoch']))
            continue
        item=dict(label=f'NuCLR-joint-pretrain537-10M-E{record["epoch"]}',family='NuCLR',
            epoch=record['epoch'],rate_separation=False,path=record['path'])
        if record.get('artifact_id'):
            item['checkpoint_id']=record['artifact_id']
        if item['label'] in used_labels: item['label']+='-'+Path(record['path']).stem
        used_labels.add(item['label']); selected.append(item); seen[key]=record
    return selected,aliases


def prepare(bundle, validate_current=False):
    bundle=working_path(bundle)
    import torch
    from src.artifacts.collections import expand_selection
    from src.datasets.allen_sessions import AllenRegistry, windows
    plan=json.loads((bundle/'plan.json').read_text())
    if os.environ.get('SLURM_JOB_ID')!=plan['job_id'] or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Expected the existing authorized compute allocation')
    artifact_root=plan.get('artifact_store', 'artifacts')
    status=json.loads(resolve_path(plan['training_status'], artifact_root).read_text())
    if status['run_id']!=plan['run_id'] or str(status['job_id'])!=plan['job_id']: raise ValueError('Wrong training identity')
    if not validate_current and (status['state']!='complete' or status['completed_epochs']!=30):
        raise ValueError('Pretraining has not completed')
    checkpoint_dir=Path(status['checkpoint_dir'])
    if resolve_path(checkpoint_dir, artifact_root)!=resolve_path(plan['checkpoint_dir'], artifact_root): raise ValueError('Checkpoint directory changed')
    # The rolling last.pt can change during training; audit immutable epoch files now.
    paths=checkpoint_records(checkpoint_dir, artifact_root, epochs_only=validate_current)
    records=[]
    for entry in paths:
        path=Path(entry['path'])
        raw=torch.load(path,map_location='cpu',weights_only=False)
        epoch=int(raw['epoch'])+1
        if raw['run_id']!=plan['run_id'] or not 1<=epoch<=30: raise ValueError('Wrong checkpoint run or epoch')
        match=re.fullmatch(r'epoch_(\d+)\.pt',Path(entry['logical_path']).name)
        if match and int(match[1])!=epoch: raise ValueError('Checkpoint filename and saved epoch disagree')
        state=raw['model_state_dict']; hasher=hashlib.sha256()
        for name,tensor in sorted(state.items()):
            tensor=tensor.detach().cpu().contiguous()
            hasher.update(name.encode()); hasher.update(str((str(tensor.dtype),tuple(tensor.shape))).encode())
            hasher.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        input_path = entry['logical_path'] if resolve_path(entry['logical_path'], artifact_root) == path else str(path)
        records.append(dict(path=input_path,logical_path=entry['logical_path'],epoch=epoch,
            artifact_id=entry.get('artifact_id'),model_sha256=hasher.hexdigest(),train_step=int(raw['train_step'])))
        del raw,state
    if not records or (not validate_current and max(r['epoch'] for r in records)!=30): raise ValueError('Missing final checkpoint')
    selected,aliases=unique_checkpoints(records)
    config=json.loads((bundle/'template.json').read_text())
    config.update(work_directory=plan['extraction_work'],checkpoints=selected,output='unit_mean')
    registry=AllenRegistry(config['registry']); selection=expand_selection(registry,config['datasets'])
    totals=defaultdict(lambda:dict(sessions=0,units=0,windows=0)); animals=defaultdict(set)
    for item in selection:
        dataset,session,split=item['dataset_id'],item['session_id'],item['split']
        desc=registry.describe(dataset,session)
        count=sum(1 for _ in windows(desc['intervals'],20.,20.))
        if len(desc['rows'])<2 or not count or any(r.get('qc_neural')=='FAIL' for r in desc['rows']):
            raise ValueError('Invalid or QC-failed extraction population')
        totals[dataset+'/'+split]['sessions']+=1
        totals[dataset+'/'+split]['units']+=len(desc['rows']); totals[dataset+'/'+split]['windows']+=count
        animals[(dataset,split)].update(r['subject_uid'] for r in desc['rows'])
    for dataset in {s['dataset_id'] for s in selection}:
        if animals[(dataset,'pretrain')] & animals[(dataset,'eval')]: raise ValueError('Pretrain/eval animal overlap')
    expected={'allen_visual_behavior/pretrain':88,'allen_visual_behavior/eval':15,
        'allen_visual_coding/pretrain':58,'ibl_brain_wide_bench_2026/pretrain':391,'ibl_brain_wide_bench_2026/eval':29}
    if {k:v['sessions'] for k,v in totals.items()}!=expected: raise ValueError('Unexpected session coverage')
    report=dict(state='passed',validation_mode='current' if validate_current else 'final',
        run_id=plan['run_id'],checkpoint_records=records,checkpoints=selected,aliases=aliases,
        sessions=len(selection),totals=dict(totals),windows=sum(v['windows'] for v in totals.values()))
    atomic_json(bundle/('preflight-current.json' if validate_current else 'preflight.json'),report)
    if not validate_current: atomic_json(bundle/'extraction.json',config)
    print(json.dumps(dict(state='passed',epochs=[r['epoch'] for r in selected],sessions=len(selection),totals=dict(totals))),flush=True)
    return config,report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--validate-current',action='store_true')
    args=parser.parse_args(); prepare(args.bundle,args.validate_current)
