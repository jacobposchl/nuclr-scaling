#!/usr/bin/env python
"""Inspect legacy Betty storage or verify retained artifacts on authorized compute.

The historical relocation implementation at acdfc6d required writable global
redirects. There is deliberately no data-moving or source-retirement mode here.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts.catalog import export_report
from src.artifacts.store import ArtifactStore


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--store', default='artifacts')
    p.add_argument('--apply', action='store_true', help='Retired legacy mode')
    p.add_argument('--phase', choices=['checkpoints', 'archives', 'verify'], required=True)
    p.add_argument('--outputs-only', action='store_true', help='Exclude run and validation archives')
    p.add_argument('--output', type=Path, help="Optional new verification report outside the store")
    args = p.parse_args()
    if args.apply:
        p.error("Retired: moving historical data required a writable location catalog")
    if not os.environ.get('SLURM_JOB_ID'):
        p.error('Run on an authorized allocation, not the login node')
    store = ArtifactStore(args.store)
    root = store.root.parent
    if args.phase == 'checkpoints':
        for manifest in store.list('checkpoints'):
            print(json.dumps({'checkpoint_id': manifest['id']}), flush=True)
        for folder in (root / 'runs', root / '.validation-output'):
            for source in sorted(folder.rglob('*.pt')):
                if (source.is_file() and not source.is_symlink()
                        and re.fullmatch(r'(epoch_\d+|best)\.pt', source.name)):
                    print(json.dumps({'unclassified_checkpoint': str(source)}), flush=True)
    elif args.phase == 'archives':
        groups = [(root/'figures', 'legacy_output_archive'), (store.root/'figures', 'legacy_output_archive'),
                  (root/'results', 'legacy_output_archive'), (root/'runs', 'legacy_execution_archive'),
                  (store.root/'analysis_runs', 'legacy_execution_archive'),
                  (store.root/'benchmark_runs', 'legacy_execution_archive'),
                  (root/'.validation-output', 'legacy_validation_archive')]
        for base, operation in groups:
            if args.outputs_only and base in (root/'runs', root/'.validation-output'):
                continue
            if not base.exists():
                continue
            for source in sorted(base.iterdir()):
                print(json.dumps({'archive': str(source), 'operation': operation}), flush=True)
    else:
        migrated = set()
        for name in ('local-storage-ledger.json', 'local-storage-archives-ledger.json'):
            ledger = store.root / "catalog/migration" / name
            if ledger.is_file():
                migrated.update(a.get("artifact_id") for a in json.loads(ledger.read_text())["actions"])
        checked = []
        for manifest in store.list():
            full = manifest['id'] in migrated or manifest['kind'] == 'checkpoints'
            if manifest['kind'] == 'checkpoints':
                store.checkpoint_path(manifest['id'])
            elif full:
                store.read(manifest['kind'], manifest['id'])
            checked.append({'kind': manifest['kind'], 'id': manifest['id'],
                            'verification': 'full_payload' if full else 'unchanged_manifest'})
        if args.output:
            report = {'verified_at': datetime.now(timezone.utc).isoformat(), 'artifacts': checked}
            export_report(store, json.dumps(report).encode(), args.output)
        print(json.dumps({'verified_artifacts': len(checked),
                          'full_payload': sum(row['verification'] == 'full_payload' for row in checked)}))


if __name__ == '__main__':
    main()
