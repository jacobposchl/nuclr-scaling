"""Build versioned VC labels from original NWB optotagging responses."""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys


def process_one_session(task):
    """Independent process: HDF5 locks must not serialize network reads."""
    import h5py
    from src.artifacts.store import file_digest, write_json
    from src.datasets.allen_vc_optotagging import RemoteNWB, process_session
    sid, inventory, config, product, template, allow_remote, source_cache, max_mib, diagnostics = task
    local = Path(template.format(session_id=sid)).expanduser() if template else None
    if local is not None and local.is_file():
        provenance = dict(path=str(local.resolve()), sha256=file_digest(local), source_bytes=local.stat().st_size)
        context = nullcontext(str(local))
    else:
        if not allow_remote:
            raise FileNotFoundError(f'Missing local NWB: {local}')
        cache = source_cache / f'{sid}.json'
        metadata = json.loads(cache.read_text())
        if str(metadata['session_id']) != sid or not metadata['source_url'].startswith('https://api.brain-map.org/'):
            raise ValueError('Expected a cached official Allen source URL for this session')
        provenance = dict(source_cache_path=str(cache.resolve()), source_cache_sha256=file_digest(cache))
        context = RemoteNWB(metadata['source_url'], max_bytes=max_mib * 1024 * 1024)
    output = product / 'sessions' / sid
    with context as raw:
        with h5py.File(raw, 'r') as source:
            rows, report = process_session(source, inventory, config, output, diagnostics=diagnostics)
        if isinstance(raw, RemoteNWB):
            provenance.update(raw.provenance())
    write_json(output / 'nwb_source.json', provenance)
    return rows, report


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--config', type=Path, default=root / 'configs/labeling/allen_vc_optotagging_v1.json')
    parser.add_argument('--inventory', type=Path, default=root / 'artifacts/.working/cache/allen_vc_cell_types/allen_vc_2019.csv')
    parser.add_argument('--source-cache', type=Path, default=root / 'artifacts/.working/cache/allen_vc_stimulus_epochs')
    parser.add_argument('--nwb-template', help='Local NWB path with a {session_id} placeholder')
    parser.add_argument('--allow-remote', action='store_true', help='Permit bounded reads from cached official Allen source URLs')
    parser.add_argument('--max-remote-mib', type=int, default=1024, help='Maximum transferred MiB per session')
    parser.add_argument('--workers', type=int, default=1, help='Independent session processes within the authorized job')
    parser.add_argument('--diagnostics', action='store_true', help='Save per-trial spikes from -20 to +30 ms for figures')
    parser.add_argument('--sessions', nargs='+', help='Default: all sessions in the inventory')
    parser.add_argument('--unit-ids', nargs='+', help='Only for a validation run; never publishes production labels')
    parser.add_argument('--purpose', choices=['labeling', 'validation'], default='labeling')
    parser.add_argument('--artifact-root', type=Path, default=root / 'artifacts')
    parser.add_argument('--work', type=Path, required=True, help='New directory under artifacts/.working')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        parser.error('Run inside an existing authorized CPU allocation, not on the login node')
    if args.unit_ids and args.purpose != 'validation':
        parser.error('--unit-ids requires --purpose validation')
    if args.max_remote_mib < 1:
        parser.error('--max-remote-mib must be positive')
    if not 1 <= args.workers <= int(os.environ.get('SLURM_CPUS_PER_TASK', '1')):
        parser.error('--workers must fit within the CPUs assigned to this job step')
    if not args.nwb_template and not args.allow_remote:
        parser.error('Supply --nwb-template or explicitly enable --allow-remote')
    sys.path.insert(0, str(root))
    import h5py
    import numpy as np
    from src.artifacts.store import ArtifactStore, file_digest, write_json
    from src.artifacts.tracking import tracked_execution, read_receipt
    from src.datasets.allen_vc_optotagging import (
        load_protocol, load_inventory, write_csv, coverage,
    )
    config = load_protocol(args.config)
    inventory = load_inventory(args.inventory)
    sessions = sorted(args.sessions or inventory)
    if not sessions or len(set(sessions)) != len(sessions) or set(sessions) - inventory.keys():
        parser.error('Session selection must be nonempty, unique, and present in the inventory')
    if args.unit_ids:
        wanted = set(args.unit_ids)
        selected_ids = {r['unit_id'] for sid in sessions for r in inventory[sid] if r['unit_id'] in wanted}
        if wanted != selected_ids:
            parser.error('Selected unit IDs are absent from the selected sessions')
        inventory = {sid: [r for r in inventory[sid] if r['unit_id'] in wanted] for sid in sessions}
        if any(not inventory[sid] for sid in sessions):
            parser.error('Every selected session must contain a selected unit')
    store = ArtifactStore(args.artifact_root)
    work = args.work.resolve()
    if not work.is_relative_to(store.root / '.working'):
        parser.error('--work must be under the selected artifact root/.working')
    work.mkdir(parents=True, exist_ok=False)
    product = work / 'product'
    product.mkdir()
    snapshots = product / 'sources'
    snapshots.mkdir()
    source_files = [Path(__file__).resolve(), root / 'src/datasets/allen_vc_optotagging.py', args.config.resolve()]
    source_hashes = {str(p.relative_to(root)) if p.is_relative_to(root) else str(p): file_digest(p) for p in source_files}
    for p in source_files:
        shutil.copy2(p, snapshots / p.name)
    resolved = dict(protocol=config, purpose=args.purpose, sessions=sessions,
                    unit_ids=sorted(args.unit_ids) if args.unit_ids else None,
                    inventory_path=str(args.inventory.resolve()), inventory_sha256=file_digest(args.inventory),
                    source_sha256=source_hashes, max_remote_mib=args.max_remote_mib,
                    workers=args.workers, diagnostics=args.diagnostics,
                    nwb_template=args.nwb_template, allow_remote=args.allow_remote,
                    inventory_scope='units already present in the saved VC inventory; no new source units introduced',
                    selected_entire_inventory=not args.unit_ids and set(sessions) == set(inventory))
    write_json(product / 'resolved_config.json', resolved)
    execution = dict(started_utc=datetime.now(timezone.utc).isoformat(), host=socket.gethostname(),
                     command=sys.argv, python=sys.version, numpy=np.__version__, h5py=h5py.__version__,
                     job_id=os.environ['SLURM_JOB_ID'], step_id=os.environ['SLURM_STEP_ID'],
                     git_head=subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip())
    (product / 'working_tree_status.txt').write_text(subprocess.check_output(['git', '-C', str(root), 'status', '--short'], text=True))
    write_json(work / 'status.json', {'computation_status': 'running', 'tracking_status': 'pending'})
    try:
        with tracked_execution(store, 'analysis', resolved, name='VC optotagging ' + args.purpose,
                               group=config['protocol']):
            all_rows, reports = [], []
            tasks = [(sid, inventory[sid], config, product, args.nwb_template, args.allow_remote,
                      args.source_cache, args.max_remote_mib, args.diagnostics) for sid in sessions]
            if args.workers == 1:
                for task in tasks:
                    rows, report = process_one_session(task)
                    all_rows.extend(rows)
                    reports.append(report)
                    print(json.dumps(report), flush=True)
            else:
                from concurrent.futures import ProcessPoolExecutor, as_completed
                import multiprocessing
                with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                    futures = {pool.submit(process_one_session, task): task[0] for task in tasks}
                    for future in as_completed(futures):
                        rows, report = future.result()
                        all_rows.extend(rows)
                        reports.append(report)
                        print(json.dumps(report), flush=True)
            all_rows.sort(key=lambda row: (int(row['session_id']), int(row['unit_id'])))
            reports.sort(key=lambda report: int(report['session_id']))
            write_csv(product / 'labels.csv', all_rows)
            write_csv(product / 'coverage.csv', coverage(all_rows))
            by_subject = {}
            for r in all_rows:
                previous = by_subject.setdefault(r['subject_id'], r['cohort'])
                if previous != r['cohort']:
                    raise ValueError('An animal crosses the reported published cohort boundary')
            summary = dict(purpose=args.purpose, selected_sessions=len(sessions), animals=len(by_subject),
                           units=len(all_rows), positives=sum(r['optotagging_cre_positive'] for r in all_rows),
                           selected_entire_inventory=resolved['selected_entire_inventory'], sessions=reports,
                           labels_applied_to_training=False, splits_changed=False,
                           activity_availability='Not filtered here; downstream consumers must check activity in retained non-opto windows')
            write_json(product / 'summary.json', summary)
            execution['finished_utc'] = datetime.now(timezone.utc).isoformat()
            execution['computation_status'] = 'completed'
            write_json(product / 'execution.json', execution)
            recipe = dict(operation=config['protocol'], purpose=args.purpose, resolved=resolved,
                          files={str(p.relative_to(product)): file_digest(p) for p in sorted(product.rglob('*')) if p.is_file()})
            aid = store.publish_directory(product, 'analyses', recipe, label='VC optotagging ' + args.purpose)
            receipt = read_receipt(store, 'analyses', aid)
            result = dict(computation_status='completed', artifact_id=aid, artifact_path=str(store.path('analyses', aid)),
                          tracking_status=receipt['state'] if receipt else 'not_registered',
                          wandb_url=receipt.get('url') if receipt else None, summary=summary)
            write_json(work / 'status.json', result)
            print(json.dumps({k: v for k, v in result.items() if k != 'summary'}), flush=True)
    except BaseException as exc:
        write_json(work / 'status.json', dict(computation_status='failed', error=type(exc).__name__, message=str(exc)))
        raise


if __name__ == '__main__':
    main()
