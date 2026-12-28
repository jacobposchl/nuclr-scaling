"""Audited VBN reward domains for frozen-neuron embedding extraction."""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from src.artifacts.lifecycle import working_path
from src.artifacts.store import ArtifactStore, write_json
from src.datasets.allen_sessions import AllenRegistry, text, windows
from src.decoding.vb_protocol import recording_splits


DATASET = 'allen_visual_behavior'
REWARD_START = -0.45
REWARD_END = 0.25
WINDOW = 20.0
STEP = 10.0
GUARD = 20.0


def reward_trials(path, reward_protocol='filtered_0.7s'):
    """Check stored filtered trials and chronological splits against raw metadata."""
    if reward_protocol == 'change_aligned':
        from src.decoding.vb_protocol import reward_metadata
        all_trials = reward_metadata(path, 'train', reward_protocol)
        held_out = reward_metadata(path, 'test', reward_protocol)
        return dict(session_id=all_trials['session'], subject_id=all_trials['subject'],
                    units=all_trials['source_units'], all_trials=len(all_trials['starts']),
                    all_rewarded=int(all_trials['labels'].sum()), test_trials=len(held_out['starts']),
                    test_rewarded=int(held_out['labels'].sum()),
                    first_test_start=float(held_out['starts'][0]),
                    trial_metadata_sha256=all_trials['trial_metadata_sha256'])
    if reward_protocol != 'filtered_0.7s':
        raise ValueError(f'Unknown reward protocol: {reward_protocol}')
    with h5py.File(path, 'r') as handle:
        session = text(handle['session'].attrs['id'])
        subject = text(handle['subject'].attrs['id'])
        if session != Path(path).stem or not subject or subject.lower() in {'none', 'nan'}:
            raise ValueError(f'Invalid recording identity: {path}')
        trials = handle['behavior/trials']
        fields = {key: trials[key][:] for key in
                  ('change_time', 'is_change', 'go', 'catch', 'aborted', 'auto_rewarded', 'hit', 'miss')}
        changes = fields['change_time']
        if changes.ndim != 1 or any(v.shape != changes.shape for v in fields.values()):
            raise ValueError(f'Misaligned reward trial metadata: {session}')
        flags = {k: v.astype(bool) for k, v in fields.items() if k != 'change_time'}
        eligible = (np.isfinite(changes) & flags['is_change'] & flags['go']
                    & ~flags['catch'] & ~flags['aborted'] & ~flags['auto_rewarded']
                    & (flags['hit'] ^ flags['miss']))
        starts, ends = changes + REWARD_START, changes + REWARD_END
        active_start = handle['intervals/blocks/active/start'][:]
        active_end = handle['intervals/blocks/active/end'][:]
        spike_start = float(handle['spikes/domain/start'][0])
        spike_end = float(handle['spikes/domain/end'][-1])
        contained = np.zeros(len(changes), dtype=bool)
        for a, b in zip(active_start, active_end):
            contained |= (starts >= max(a, spike_start)) & (ends <= min(b, spike_end))
        eligible &= contained
        retained, last_end = [], -np.inf
        for index in np.argsort(starts):
            if eligible[index] and starts[index] >= last_end:
                retained.append(index)
                last_end = ends[index]
        retained = np.asarray(retained, dtype=np.int64)
        if len(retained) < 3:
            raise ValueError(f'Too few filtered reward trials: {session}')
        raw_counts = len(retained) * np.array([.4, .2, .4])
        counts = np.floor(raw_counts).astype(int)
        for index in np.argsort(-(raw_counts - counts))[:len(retained) - counts.sum()]:
            counts[index] += 1
        boundaries = np.r_[0, np.cumsum(counts)]
        selections = {'all': retained}
        selections.update({name: retained[boundaries[i]:boundaries[i + 1]]
                           for i, name in enumerate(('train', 'val', 'test'))})
        checksum = hashlib.sha256()
        for key, values in sorted(fields.items()):
            checksum.update(key.encode())
            checksum.update(np.asarray(values, dtype='<f8').tobytes())
        for values in (active_start, active_end, [spike_start, spike_end]):
            checksum.update(np.asarray(values, dtype='<f8').tobytes())
        for name, indices in selections.items():
            group = handle[f'intervals/benchmark/reward/{name}']
            expected = {'start': starts[indices], 'end': ends[indices],
                        'target': flags['hit'][indices].astype(float), 'trial_index': indices,
                        'target_ts': np.full(len(indices), -REWARD_START)}
            for key, values in expected.items():
                actual = group[key][:]
                if actual.shape != values.shape or not np.allclose(actual, values, rtol=0, atol=1e-7):
                    raise ValueError(f'Stored reward {name}/{key} differs from filtered 0.7s protocol: {session}')
                checksum.update(f'{name}/{key}'.encode())
                checksum.update(np.asarray(actual, dtype='<f8').tobytes())
        test = selections['test']
        return {'session_id': session, 'subject_id': subject,
                'units': len(handle['units/id']), 'all_trials': len(retained),
                'all_rewarded': int(flags['hit'][retained].sum()),
                'test_trials': len(test), 'test_rewarded': int(flags['hit'][test].sum()),
                'first_test_start': float(starts[test[0]]),
                'trial_metadata_sha256': checksum.hexdigest()}


def check_encoder_split(partitions, splits, cohort='vb_only'):
    """Allow additional training datasets only for the pinned inductive joint split."""
    def sessions(key):
        return [(d['dataset_id'], str(s)) for d in partitions[key] for s in d['sessions']]

    source = sorted((DATASET, s) for s in splits['train'] + splits['val'])
    train = sessions('pretrain')
    if cohort == 'joint_inductive':
        manifest = (Path(__file__).resolve().parents[2] / 'configs' / 'splits'
                    / 'allen_ibl_inductive_pretrain_probe_qc.json')
        if partitions != json.loads(manifest.read_text())['partitions']:
            raise ValueError('Expected the pinned inductive VB, VC and IBL partitions')
        held_out = sorted(s for dataset, s in sessions('eval') if dataset == DATASET)
        if held_out != sorted(splits['test']):
            raise ValueError('Joint VB holdouts differ from the ZEN test recordings')
        train = [pair for pair in train if pair[0] == DATASET]
    elif cohort != 'vb_only':
        raise ValueError(f'Unknown encoder cohort: {cohort}')
    if sorted(train) != source:
        raise ValueError('Encoder pretraining must contain exactly the 88 source VBN sessions')


def prepare_extraction(config):
    """Create the complete, immutable sampling plan before loading the GPU model."""
    registry = AllenRegistry(config['registry'])
    if registry.spec(DATASET)['domain'] != 'intervals/blocks/active':
        raise ValueError('VBN reward extraction requires the active behavior domain')
    store = ArtifactStore(config.get('store', 'artifacts'))
    checkpoint = store.read('checkpoints', config['checkpoint_id'])
    training = checkpoint['recipe']['training']
    if training['completed_epochs'] != config['epoch']:
        raise ValueError('Requested encoder epoch does not match the fixed checkpoint')
    splits, split_hashes = recording_splits()
    partitions = training['config']['data_provenance']['split_manifest']['partitions']
    check_encoder_split(partitions, splits, config.get('encoder_cohort', 'vb_only'))
    mode = config.get('reward_protocol', 'filtered_0.7s')
    sessions, animals, units, total_windows = [], {}, 0, 0
    for split, ids in splits.items():
        animals[split] = set()
        for session in ids:
            metadata = reward_trials(registry.path(DATASET, session), mode)
            desc = registry.describe(DATASET, session)
            if len(desc['rows']) != metadata['units']:
                raise ValueError(f'Extraction must retain every source neuron: {session}')
            intervals = desc['intervals']
            cutoff = metadata['first_test_start'] - GUARD if split == 'test' else None
            if cutoff is not None:
                intervals = [(a, min(b, cutoff)) for a, b in intervals if a < cutoff]
            bounds = list(windows(intervals, WINDOW, STEP, cover_end=True))
            if not bounds:
                raise ValueError(f'No complete pre-test embedding windows: {session}')
            animals[split].add(metadata['subject_id'])
            units += metadata['units']
            total_windows += len(bounds)
            sessions.append(dict(metadata, dataset_id=DATASET, decoder_split=split,
                intervals=intervals, cutoff=cutoff, embedding_windows=len(bounds),
                last_embedding_end=bounds[-1][1]))
    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        if animals[a] & animals[b]:
            raise ValueError(f'Overlapping decoder animals: {a}/{b}')
    sessions.sort(key=lambda s: s['session_id'])
    protocol = {'name': 'zen_vbn_reward_0.7s_pretest_v1',
                'reward_window': [REWARD_START, REWARD_END],
                'reward_label': 'hit among non-catch non-aborted non-auto-rewarded go/change hit-or-miss trials',
                'trial_split': 'stored chronological 40/20/40; independently checked against raw trials',
                'window_seconds': WINDOW, 'step_seconds': STEP, 'guard_seconds': GUARD,
                'cover_interval_end': True,
                'source_domain': 'full active block intersected with spike domain',
                'held_out_domain': 'active prefix ending 20s before first filtered reward test window',
                'split_files_sha256': split_hashes, 'checkpoint_id': config['checkpoint_id'],
                'encoder_train_step': training['train_step'],
                'subject_counts': {k: len(v) for k, v in animals.items()}, 'sessions': sessions}
    if mode == 'change_aligned':
        protocol.update(name='zen_vbn_reward_change_aligned_pretest_v1',
                        reward_window=[0., .8], reward_label='finite_trial_reward_time',
                        trial_split='final floor(40 percent) of active finite-change trials',
                        held_out_domain='active prefix ending 20s before first change-aligned test window')
    root = working_path(config['work_directory'], root=store.root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'sampling_protocol.json'
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(protocol)):
        raise ValueError('Sampling protocol changed; choose a new work directory')
    write_json(path, protocol)
    extraction = dict(registry=config['registry'], store=str(store.root), work_directory=str(root),
        output='unit_mean', step_seconds=STEP, cover_interval_end=True, sampling_manifest=str(path),
        datasets=[dict(dataset_id=DATASET, sessions=splits['train'] + splits['val'], split='pretrain'),
                  dict(dataset_id=DATASET, sessions=splits['test'], split='eval')],
        checkpoints=[dict(label=config['label'], family='NuCLR', epoch=config['epoch'],
            rate_separation=False, checkpoint_id=config['checkpoint_id'],
            path=str(store.checkpoint_path(config['checkpoint_id'])))])
    write_json(root / 'extraction_config.json', extraction)
    summary = dict(sessions=len(sessions), units=units, embedding_windows=total_windows,
        source_sessions=len(splits['train']) + len(splits['val']), held_out_sessions=len(splits['test']),
        held_out_reward_trials=sum(s['test_trials'] for s in sessions if s['decoder_split'] == 'test'),
        encoder_train_step=training['train_step'], protocol=str(path))
    write_json(root / 'preflight.json', summary)
    return extraction, summary


def verify_collection(config, collection_id):
    """Check every published neuron and extraction window, including held-out guards."""
    store = ArtifactStore(config['store'])
    manifest = store.read('collections', collection_id, verify=True)
    protocol = json.loads(Path(config['sampling_manifest']).read_text())
    if manifest['recipe'].get('sampling', {}).get('protocol') != protocol:
        raise ValueError('Collection does not contain the audited sampling protocol')
    records = {s['session_id']: s for s in protocol['sessions']}
    root = store.path('collections', collection_id)
    index = json.loads((root / 'index.json').read_text())
    actual_ids = [s['session_id'] for s in index['sessions']]
    if len(actual_ids) != len(set(actual_ids)) or set(actual_ids) != set(records):
        raise ValueError('Published session coverage does not match the extraction protocol')
    registry = AllenRegistry(config['registry'])
    units, observations, guards = 0, 0, []
    for session in index['sessions']:
        record = records[session['session_id']]
        shard = root / session['shard']
        bounds = json.loads((shard / 'windows.json').read_text())
        actual = [(w['start'], w['end']) for w in bounds]
        expected = list(windows(record['intervals'], WINDOW, STEP, cover_end=True))
        if actual != expected:
            raise ValueError(f'Published window mismatch: {session["session_id"]}')
        rows = json.loads((shard / 'units.json').read_text())
        required = registry.describe(DATASET, session['session_id'])['rows']
        if [r['unit_uid'] for r in rows] != [r['unit_uid'] for r in required]:
            raise ValueError('Published neuron identities differ from the source')
        with h5py.File(shard / 'embeddings.h5', 'r') as handle:
            means, count = handle['unit_mean'][:], handle['observation_count'][:]
            if (means.shape != (len(rows), index['dimension']) or not np.isfinite(means).all()
                    or count.shape != (len(rows),) or not np.all(count == len(expected))):
                raise ValueError('Invalid embedding values or missing observations')
        if record['cutoff'] is not None:
            gap = record['first_test_start'] - actual[-1][1]
            if gap < GUARD:
                raise ValueError('Held-out activity entered the embedding context')
            guards.append(gap)
        units += len(rows)
        observations += int(count.sum())
    result = dict(collection_id=collection_id, sessions=len(records), units=units,
                  dimension=index['dimension'], missing_units=0, all_finite=True,
                  neuron_window_observations=observations, held_out_sessions=len(guards),
                  minimum_test_gap_seconds=min(guards), maximum_test_gap_seconds=max(guards),
                  verified_payload_hashes=True)
    write_json(Path(config['work_directory']) / 'verification.json', result)
    return result
