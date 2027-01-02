"""Reconstruct the historical migration plan locally for comparison with archived records."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.artifacts.lifecycle import atomic_json
from src.artifacts.store import ArtifactStore, file_digest
from src.artifacts.tracking import destination

BASE = ROOT / 'artifacts/.working/wandb-migration/reports'
PLAN_PATH = BASE / 'historical-publication-plan.json'
MAX_ANALYSIS_BYTES = 50 * 1024 * 1024
SMALL_FILE_BYTES = 5 * 1024 * 1024
VIEWABLE_SUFFIXES = {'.json', '.jsonl', '.csv', '.tsv', '.txt', '.md', '.png', '.svg', '.pdf', '.html', '.yaml', '.yml'}


def now():
    return datetime.now(timezone.utc).isoformat()


def topological_order(rows, *, key_order=None):
    by_key = {(row['kind'], row['artifact_id']): row for row in rows}
    ordered, visiting, done = [], set(), set()
    def visit(key):
        if key in done:
            return
        if key in visiting:
            raise ValueError('Cyclic artifact ancestry: ' + '/'.join(key))
        visiting.add(key)
        for parent in by_key[key]['parents']:
            parent_key = parent['kind'], parent['id']
            if parent_key in by_key:
                visit(parent_key)
        visiting.remove(key)
        done.add(key)
        ordered.append(by_key[key])
    for key in sorted(by_key, key=key_order):
        visit(key)
    return ordered


def build_plan(store, coverage_path=None):
    if coverage_path is None:
        coverage_path = BASE / "local-remote-coverage.json"
        if not coverage_path.exists():
            coverage_path = store.root / "catalog/migration/local-remote-coverage.json"
    coverage = json.loads(Path(coverage_path).read_text())
    remote_keys = {(row['kind'], row['artifact_id']) for row in coverage['baseline_remote_represented']}
    rows = []
    for selected in coverage['baseline_remote_absent']:
        kind, aid = selected['kind'], selected['artifact_id']
        manifest = store.read(kind, aid, verify=False)
        folder = store.path(kind, aid)
        files = []
        for name in sorted(manifest['files']):
            if kind == 'collections':
                # The scientific manifest records every array/checksum. The
                # registration references the directory as one unit, so no
                # array stat/hash/download is needed for this volume plan.
                files.append({'name': name, 'size': None})
                continue
            path = (folder / name).resolve(strict=True)
            if not path.is_relative_to(folder):
                raise ValueError('Artifact payload escapes its folder: ' + str(path))
            files.append({'name': name, 'size': path.stat().st_size})
        total = sum(item['size'] or 0 for item in files)
        policy = 'upload' if kind == 'analyses' and total <= MAX_ANALYSIS_BYTES else 'reference'
        upload_names, selected_bytes = [], 0
        if kind == 'analyses':
            for item in files:
                include = (policy == 'upload' or
                           (Path(item['name']).suffix.lower() in VIEWABLE_SUFFIXES
                            and item['size'] <= SMALL_FILE_BYTES
                            and selected_bytes + item['size'] <= MAX_ANALYSIS_BYTES))
                if include:
                    upload_names.append(item['name'])
                    selected_bytes += item['size']
        payload_path = store.checkpoint_path(aid, verify=False) if kind == 'checkpoints' else folder
        rows.append({'kind': kind, 'artifact_id': aid, 'label': manifest.get('label'),
            'operation': manifest['recipe'].get('operation'), 'parents': manifest.get('parents', []),
            'manifest_sha256': file_digest(folder / 'manifest.json'),
            'payload_policy': policy, 'remote_payload_complete': policy == 'upload',
            'file_count': len(files), 'file_bytes': total, 'files': files,
            'upload_names': upload_names, 'upload_bytes': selected_bytes,
            'payload_path': str(payload_path),
            'checkpoint_bytes': payload_path.stat().st_size if kind == 'checkpoints' else None,
            'destination': list(destination(kind, manifest))})
    selection = {(row['kind'], row['artifact_id']) for row in rows}
    unresolved = []
    for row in rows:
        for parent in row['parents']:
            key = parent['kind'], parent['id']
            if key not in selection and key not in remote_keys:
                unresolved.append({'child': row['artifact_id'], 'parent': parent})
    rows = topological_order(rows)
    identity = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    analyses = [row for row in rows if row['kind'] == 'analyses']
    result = {'schema_version': 1, 'created_at': now(), 'plan_id': identity,
        'policy': {'analysis_full_upload_max_bytes': MAX_ANALYSIS_BYTES,
            'checkpoint_payloads': 'location reference only; no tensor upload',
            'collection_payloads': 'one directory reference; no array upload',
            'lineage': 'Exact immutable parent IDs and committed remote versions recorded per product.'},
        'summary': {'selected': len(rows), 'by_kind': dict(Counter(row['kind'] for row in rows)),
            'analysis_payload_bytes': sum(row['file_bytes'] for row in analyses),
            'analysis_files': sum(row['file_count'] for row in analyses),
            'analysis_upload_bytes': sum(row['file_bytes'] for row in analyses if row['payload_policy'] == 'upload'),
            'large_analysis_viewable_upload_bytes': sum(row['upload_bytes'] for row in analyses if row['payload_policy'] != 'upload'),
            'large_analysis_viewable_upload_files': sum(len(row['upload_names']) for row in analyses if row['payload_policy'] != 'upload'),
            'analysis_full_uploads': sum(row['payload_policy'] == 'upload' for row in analyses),
            'analysis_reference_only': sum(row['payload_policy'] == 'reference' for row in analyses),
            'parent_edges': sum(len(row['parents']) for row in rows),
            'unresolved_parents': unresolved},
        'artifacts': rows}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', default=str(ROOT / 'artifacts'))
    parser.add_argument('--plan-output', default=str(PLAN_PATH))
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Use an authorized existing allocation, not the login node')
    store = ArtifactStore(args.store)
    plan = build_plan(store)
    atomic_json(args.plan_output, plan)
    print(json.dumps(plan['summary'], indent=2))


if __name__ == '__main__':
    main()
