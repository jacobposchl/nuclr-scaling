"""Pretrain one VC-only seed with six named areas and score the two LOLCAT cohorts.

All recordings and unit identifiers come from the existing local registry,
split and label artifact. No labels enter the training subprocess.
"""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

from scripts import evaluate_vc_lolcat as loso

DATASET = 'allen_visual_coding'
AREAS = ('VISp', 'VISal', 'VISam', 'VISl', 'VISpm', 'VISrl')
PRESET = 'train_nuclr_vc_six'
EXPECTED_COUNTS = {'released': (167, 293, 195), 'strict': (165, 270, 190)}


def read(path):
    return Path(path).read_text(encoding='utf-8')


def compiler_headers(path):
    """Point this job's compiler at an existing matching CPython header tree."""
    path = path.resolve(strict=True)
    if not (path / 'Python.h').is_file():
        raise FileNotFoundError(path / 'Python.h')
    version = read(path / 'patchlevel.h')
    for key, number in zip(('MAJOR', 'MINOR'), sys.version_info[:2]):
        if not re.search(rf'^#define\s+PY_{key}_VERSION\s+{number}\b', version, re.M):
            raise ValueError('CPython header version mismatch')
    os.environ['CPATH'] = os.pathsep.join(filter(None, (str(path), os.getenv('CPATH'))))


def registry_for(source, data_root, *, broad=False):
    spec = dict(source['datasets'][DATASET])
    if not spec.get('optotagging') or spec['region_key'] != 'area_name':
        raise ValueError('Expected VC anatomical labels and optotagging exclusion')
    spec.update(unit_regions=list(AREAS) + (['VIS'] if broad else []),
                unit_policy='exact VC acronyms in unit_regions before tokenization',
                notes='Exclude optotagging. Use generic VIS only for the released evaluation.')
    return dict(schema_version=1, root=str(data_root), datasets={DATASET: spec})


def cohort(tagged, key):
    if key not in EXPECTED_COUNTS:
        raise ValueError('Unknown VC cohort')
    members = {}
    for uid, row in tagged.items():
        region = row['ecephys_structure_acronym']
        if region not in (*AREAS, 'VIS'):
            raise ValueError('Unexpected region in the released labels')
        if key == 'released' or region in AREAS:
            members[uid] = row
    counts = Counter(r['old_lolcat_celltype'] for r in members.values())
    if (tuple(counts[c] for c in loso.CLASSES) != EXPECTED_COUNTS[key]
            or len({r['session_id'] for r in members.values()}) != 16):
        raise ValueError('Changed evaluation cohort')
    return members


def schedule(pairs, micro, batch, cadence):
    if batch % micro or pairs < micro or cadence < 1:
        raise ValueError('Invalid loader or checkpoint schedule')
    steps = math.ceil((pairs // micro) / (batch // micro))
    epochs = max(1, round(50_000 / steps))
    keep = sorted(set(range(cadence, epochs + 1, cadence)) | {epochs})
    return dict(pairs=pairs, steps=steps, epochs=epochs, updates=epochs * steps, keep=keep)


def audit(args, work, tagged):
    import torch
    from hydra import compose, initialize_config_dir
    from torch_brain.samplers import RandomFixedWindowSampler
    from src.artifacts.lifecycle import atomic_json
    from src.artifacts.store import file_digest
    from src.datasets.allen_multi import AllenMultiDataset

    with initialize_config_dir(config_dir=str(Path('configs').resolve()), version_base='1.2'):
        cfg = compose(config_name=PRESET)
    source = json.loads(read('configs/registries/allen_full_non_opto_ibl.json'))
    root = Path(source['root'])
    for name in EXPECTED_COUNTS:
        atomic_json(work / (name + '.json'), registry_for(source, root, broad=name == 'released'))
    dataset = AllenMultiDataset(root, 'pretrain', 'train+val', work / 'strict.json',
                                cfg.dataset.split_manifest)
    parts = dataset.provenance['split_manifest']['partitions']
    if any(len(p) != 1 or p[0]['dataset_id'] != DATASET for p in parts.values()):
        raise ValueError('Expected VC-only partitions')
    train, test = [set(parts[k][0]['sessions']) for k in ('pretrain', 'eval')]
    if (len(train) != 42 or len(test) != 16 or train & test
            or test != {r['session_id'] for r in tagged.values()}
            or args.repaired_session not in train):
        raise ValueError('Unexpected pretraining or held-out mice')
    repair = dataset.registry.path(DATASET, args.repaired_session)
    if file_digest(repair) != args.repair_sha:
        raise ValueError('Repaired VC recording checksum mismatch')
    counts = Counter()
    subjects = set()
    for sid in sorted(train | test):
        desc = dataset.registry.describe(DATASET, sid)
        subjects.add(desc['subject_uid'])
        if not desc['intervals'] or not desc['rows'] or any(
                u['brain_region'] not in AREAS for u in desc['rows']):
            raise ValueError('Invalid recording or region selection')
        if sid in train:
            counts.update(u['brain_region'] for u in desc['rows'])
    if (len(subjects) != 58 or set(counts) != set(AREAS)
            or sum(counts.values()) != 11681 or len(dataset.get_unit_ids()) != 11681):
        raise ValueError('Unexpected number of mice or training units')
    # Verify unit identities, recording assignment and areas before a long training run.
    from src.datasets.allen_sessions import AllenRegistry
    for key in EXPECTED_COUNTS:
        registry = AllenRegistry(work / (key + '.json'))
        observed = {}
        for sid in sorted(test):
            for u in registry.describe(DATASET, sid)['rows']:
                uid = u['unit_id'].split('/')[-1]
                if uid in tagged:
                    if uid in observed:
                        raise ValueError('Duplicate labeled neuron')
                    observed[uid] = (sid, u['probe_id'], u['brain_region'])
        want = {uid: (r['session_id'], r['probe_id'], r['ecephys_structure_acronym'])
                for uid, r in cohort(tagged, key).items()}
        if observed != want:
            raise ValueError('Cohort does not match VC registry')
    sampler = RandomFixedWindowSampler(sampling_intervals=dataset.get_sampling_intervals(),
                                      window_length=cfg.views.duration,
                                      generator=torch.Generator().manual_seed(cfg.seed))
    plan = schedule(len(sampler), cfg.micro_batch_size, cfg.batch_size, cfg.ckpt.every_n_epochs)
    plan.update(train_areas=dict(counts), train_mice=len(train), eval_mice=len(test),
                repair_sha=args.repair_sha, data_root=str(root), split=cfg.dataset.split_manifest)
    print('AUDIT', json.dumps(plan), flush=True)
    return plan


def train(args, work, plan):
    from src.utils.run_resources import check_free_storage
    # Budget retained optimizer states, rolling/atomic copies and both sets of means.
    check_free_storage(work, 1.5 + (len(plan['keep']) + 2) * 0.09)
    cmd = [sys.executable, '-m', 'scripts.run_allen_pretraining', '--local',
           '--require-idle-gpu', '--min-free-gib', '1.0',
           '--artifact-root', str(args.store), '--output', str(work / 'training'),
           '--config', PRESET, '--override', f"dataset.registry={work / 'strict.json'}",
           '--override', f"data_root={plan['data_root']}",
           '--override', f"num_epochs={plan['epochs']}"]
    subprocess.run(cmd, check=True)


def checkpoints(training, plan):
    status = json.loads(read(training / 'status.json'))
    if (status['state'] != 'complete' or status['completed_epochs'] != plan['epochs']
            or status['last_epoch']['train_step'] != plan['updates']
            or status['steps_per_epoch'] != plan['steps']
            or status['sessions'] != {DATASET: 42}):
        raise ValueError('Training output does not match the requested schedule')
    records = json.loads(read(status['checkpoint_inventory']))['checkpoints']
    items = []
    for epoch in plan['keep']:
        record = records.get(f'epoch:{epoch}')
        if record:
            if record['epoch'] != epoch or record['train_step'] != epoch * plan['steps']:
                raise ValueError('Incorrect checkpoint inventory')
            source = dict(path=record['path'], checkpoint_id=record['artifact_id'])
        elif epoch == plan['epochs']:
            source = dict(path=status['last_completed_checkpoint'])
        else:
            raise ValueError('Missing periodic checkpoint')
        items.append(dict(**source, label=f"VC-six-{status['run_id']}-E{epoch}",
                          family='NuCLR', epoch=epoch, rate_separation=False))
    return items

def score(args, work, plan, tagged, folds, store):
    from src.artifacts.store import file_digest, implementation_stamp, write_json
    from src.artifacts.multi_extract import extract_many
    from src.utils.run_resources import check_free_storage

    os.environ['WANDB_MODE'] = 'disabled'
    items = checkpoints(work / 'training', plan)
    selection = json.loads(read(plan['split']))['partitions']['eval']
    results = {}
    for key in EXPECTED_COUNTS:
        check_free_storage(work, 1.0)
        folder = work / key
        config = dict(store=str(args.store), work_directory=str(folder / 'means'),
                      registry=str(work / (key + '.json')), checkpoints=items,
                      datasets=[dict(x, split='eval') for x in selection],
                      output='unit_mean', step_seconds=5.0, cover_interval_end=True)
        published = extract_many(config, workers=6, batch_windows=16, max_batch_units=8000)
        if [p['epoch'] for p in published] != plan['keep']:
            raise ValueError('Incomplete evaluation collection list')
        entries = []
        for p in published:
            recipe = store.read('collections', p['collection_id'], verify=False)['recipe']
            entries.append(dict(epoch=p['epoch'], steps=p['epoch'] * plan['steps'],
                                collection_id=p['collection_id'], checkpoint_id=recipe['checkpoint_id']))
        recipe = dict(operation='vc_six_area_loso', cohort=key, labels=args.labels,
                      scripts={name: file_digest(Path(__file__).with_name(name)) for name in
                               ('run_vc_six.py', 'evaluate_vc_lolcat.py', 'decode_pretrain_eval_cosmos.py')},
                      classes=loso.CLASSES, published_split_sha256=loso.SPLIT_SHA,
                      folds=folds.tolist(), entries=entries, implementation=implementation_stamp(),
                      evaluation='Separate four-fold checkpoint selection for each outer mouse',
                      probe='StandardScaler on train, balanced logistic regression, C=1, newton-cg')
        parents = [dict(kind='analyses', id=args.labels)]
        parents.extend(dict(kind='collections', id=e['collection_id']) for e in entries)
        with store.build('analyses', recipe, f'VC six-area pretraining, {key} cells', parents) as (stage, aid):
            if stage is not None:
                loso.run(store, stage, entries, cohort(tagged, key), folds, 6, eval_only=True)
        store.read('analyses', aid, verify=True)
        outputs = store.path('analyses', aid)
        info = json.loads(read(outputs / 'summary.json'))
        results[key] = dict(analysis=aid, **info)
        print('RESULT', key, json.dumps(results[key]), flush=True)
        write_json(work / 'results.json', results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('store', 'work', 'repaired-session', 'repair-sha', 'labels', 'plan'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--stage', choices=['audit', 'train', 'evaluate', 'all'], required=True)
    parser.add_argument('--python-include', type=Path)
    args = parser.parse_args()
    if args.python_include:
        compiler_headers(args.python_include)
    os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '1')
    from src.artifacts.store import ArtifactStore, write_json
    from src.artifacts.lifecycle import working_path
    from src.utils.run_resources import require_idle_gpu

    args.store = Path(args.store).resolve()
    work = working_path(args.work, root=args.store)
    if not work.is_relative_to(args.store / '.working'):
        raise ValueError('Use a fresh working directory in the artifact store')
    if loso.checksum(args.plan) != loso.PLAN_SHA:
        raise ValueError('Different fold plan')
    folds = loso.parse_plan(args.plan)
    store = ArtifactStore(args.store)
    tagged = loso.read_labels(store, args.labels)
    if args.stage != 'audit':
        require_idle_gpu(os.environ.get('CUDA_VISIBLE_DEVICES', '0'))
    else:
        # Exercise the production loader's Linux worker and batching paths.
        subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests',
                        '-p', 'test_nuclr_batching.py', '-v'], check=True)
    if args.stage == 'evaluate':
        plan = json.loads(read(work / 'audit.json'))
        if plan['repair_sha'] != args.repair_sha:
            raise ValueError('Different pretraining inputs')
    else:
        work.mkdir(parents=True, exist_ok=False)
        plan = audit(args, work, tagged)
        write_json(work / 'audit.json', plan)
        if args.stage == 'audit':
            return
        train(args, work, plan)
    if args.stage in ('all', 'evaluate'):
        score(args, work, plan, tagged, folds, store)


if __name__ == '__main__':
    main()
