"""Register previously untracked historical scientific products without tensor uploads.

Planning reads only local metadata. Publication requires an explicit --publish;
checkpoint and collection payloads remain clearly labeled cluster references.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.artifacts.lifecycle import atomic_json, catalog_lock
from src.artifacts.store import ArtifactStore, file_digest
from src.artifacts.tracking import KINDS, _settings, _workspace, destination, read_receipt, receipt_path

BASE = ROOT / 'artifacts/catalog/migration'
WORK = ROOT / 'artifacts/.working/historical-publication'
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


def build_plan(store, coverage_path=BASE / 'local-remote-coverage.json'):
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


def reference_uri(path):
    return 'cluster://betty' + quote(str(Path(path).absolute()), safe='/')


def remote_dependencies(artifact_id):
    from scripts.migrate_wandb_projects import graphql
    result = graphql('query($id: ID!) { artifact(id:$id) { dependsOn(first:1000) { edges { node { id } } pageInfo { hasNextPage } } } }', {'id': artifact_id})
    dependencies = result['artifact']['dependsOn']
    if dependencies['pageInfo']['hasNextPage']:
        raise ValueError('Dependency verification exceeded bounded query')
    return {edge['node']['id'] for edge in dependencies['edges']}


def verify_remote(artifact, expected_entries, metadata, dependency_ids):
    for key, value in metadata.items():
        if artifact.metadata.get(key) != value:
            raise ValueError('Remote artifact metadata mismatch: ' + key)
    actual = artifact.manifest.entries
    if set(actual) != set(expected_entries):
        raise ValueError('Remote artifact file inventory differs')
    for name, expected in expected_entries.items():
        entry = actual[name]
        if entry.digest != expected['digest'] or entry.ref != expected['ref']:
            raise ValueError('Remote artifact entry mismatch: ' + name)
    if remote_dependencies(artifact.id) != set(dependency_ids):
        raise ValueError('Remote artifact dependencies differ from exact parent IDs')


def registration_run_id(entity, project, parents):
    versions = sorted({parent['qualified_name'] for parent in parents})
    key = json.dumps([entity, project, versions], separators=(',', ':'))
    return 'historical-registration-' + hashlib.sha256(key.encode()).hexdigest()[:24]


def committed_name(requested, artifact):
    version = artifact.version
    if not re.fullmatch(r'v\d+', version):
        raise ValueError('Remote artifact did not resolve to an immutable version')
    return requested.rsplit(':', 1)[0] + ':' + version


class HistoricalPublisher:
    """Registration runs group only outputs with identical committed parents."""
    def __init__(self, store, plan, *, sdk=None, api=None):
        if sdk is None:
            import wandb as sdk
        self.sdk, self.api = sdk, api or sdk.Api(timeout=30)
        self.store, self.plan = store, plan
        self.runs, self.parents = {}, {}
        self.ledger_path = BASE / 'historical-publication-ledger.json'
        self.ledger = (json.loads(self.ledger_path.read_text()) if self.ledger_path.is_file()
                       else {'schema_version': 1, 'artifacts': {}})
        previous = self.ledger.get('plan_id')
        if previous and previous != plan['plan_id']:
            raise ValueError('Publication plan changed; review the existing recovery ledger first')
        self.ledger['plan_id'] = plan['plan_id']

    def save(self):
        self.ledger['updated_at'] = now()
        atomic_json(self.ledger_path, self.ledger)

    def run(self, entity, project, parents):
        run_id = registration_run_id(entity, project, parents)
        key = entity, project, run_id
        if key not in self.runs:
            # Keep one stream open. Revisiting an exact-parent group resumes
            # its known registration run, without accumulating unrelated inputs.
            self.close()
            expected_config = {'purpose': 'historical_metadata_registration', 'plan_id': self.plan['plan_id'],
                'scientific_execution': False, 'parent_versions': sorted({parent['qualified_name'] for parent in parents})}
            try:
                prior = self.api.run('/'.join(key))
            except self.sdk.errors.CommError as error:
                message = str(error).lower()
                if not any(text in message for text in ('could not find run', 'run not found', 'unable to find run')):
                    raise
            else:
                if any(prior.config.get(name) != value for name, value in expected_config.items()):
                    raise ValueError('Refusing to resume an unrelated registration run: ' + '/'.join(key))
            self.runs[key] = self.sdk.init(entity=entity, project=project, id=run_id,
                resume='allow', reinit='create_new', job_type='artifact_registration',
                name='Historical registration: ' + str(len(parents)) + ' input artifacts',
                group='historical-artifact-registration', tags=['historical', 'metadata-registration'],
                config={**expected_config,
                    'lineage': 'Registration of existing products sharing exactly these inputs; not the original scientific execution.'},
                dir=str(_workspace(self.store, run_id)), settings=_settings(self.sdk), mode='online')
            for qualified in sorted({parent['qualified_name'] for parent in parents}):
                self.runs[key].use_artifact(qualified)
        return self.runs[key]

    def close(self, failed=False):
        for run in self.runs.values():
            run.finish(exit_code=int(failed))
        self.runs.clear()

    def parent(self, parent):
        key = parent['kind'], parent['id']
        if key not in self.parents:
            receipt = read_receipt(self.store, *key)
            if not receipt or receipt.get('state') != 'synced' or not receipt.get('qualified_name'):
                raise ValueError('Parent is not synchronized: ' + '/'.join(key))
            if receipt['qualified_name'].endswith(':latest'):
                raise ValueError('Parent receipt must identify a committed version')
            remote = self.api.artifact(receipt['qualified_name'])
            remote_id = remote.metadata.get('local_artifact_id') or remote.metadata.get('id')
            if remote_id != key[1]:
                raise ValueError('Parent remote identity mismatch: ' + '/'.join(key))
            entry = remote.get_entry('manifest.json')
            if entry.ref:
                raise ValueError('Parent manifest must be uploaded directly to preserve its version identity')
            receipt = dict(receipt, qualified_name=committed_name(receipt['qualified_name'], remote))
            self.parents[key] = remote, receipt
        return self.parents[key]

    def preflight(self):
        if self.plan['summary']['unresolved_parents']:
            raise ValueError('Plan has unresolved parents')
        selected = {(row['kind'], row['artifact_id']) for row in self.plan['artifacts']}
        for row in self.plan['artifacts']:
            for parent in row['parents']:
                if (parent['kind'], parent['id']) not in selected:
                    self.parent(parent)

    def existing(self, qualified):
        try:
            return self.api.artifact(qualified)
        except self.sdk.errors.CommError as error:
            message = str(error).lower()
            if ('does not contain artifact' in message or 'artifact not found' in message
                    or ('artifact membership ' in message and ' not found in ' in message)):
                return None
            raise

    def prepare(self, row):
        kind, aid = row['kind'], row['artifact_id']
        folder = self.store.path(kind, aid)
        manifest = self.store.read(kind, aid, verify=False)
        if file_digest(folder / 'manifest.json') != row['manifest_sha256']:
            raise ValueError('Immutable manifest changed after planning: ' + aid)
        stage = WORK / aid
        stage.mkdir(parents=True, exist_ok=True)
        parent_rows, parent_remotes = [], []
        for parent in row['parents']:
            remote, receipt = self.parent(parent)
            parent_rows.append(dict(parent, qualified_name=receipt['qualified_name'],
                                    remote_artifact_id=remote.id))
            parent_remotes.append(remote)
        metadata = {'local_artifact_id': aid, 'kind': kind,
            'operation': row['operation'], 'manifest_sha256': row['manifest_sha256'],
            'registration_plan_id': self.plan['plan_id'], 'purpose': 'historical_metadata_registration',
            'payload_policy': row['payload_policy'], 'remote_payload_complete': row['remote_payload_complete'],
            'parents': parent_rows, 'scientific_execution': False,
            'registration_run_id': registration_run_id(*row['destination'], parent_rows),
            'lineage_representation': 'Exact committed-version artifact dependencies and registration-run inputs; not original computation runs.'}
        if len({remote.id for remote in parent_remotes}) > 5:
            # The server limits direct artifact references to five dependencies.
            # Preserve all inputs in ordinary run lineage and lineage.json;
            # a partial direct-reference subset would misrepresent the ancestry.
            metadata['direct_reference_dependencies_omitted'] = {
                'reason': 'W&B server permits at most five direct artifact dependencies',
                'count': len({remote.id for remote in parent_remotes}),
            }
            metadata['lineage_representation'] = 'Exact committed-version registration-run inputs and lineage.json; direct references omitted due to server dependency limit.'
        artifact = self.sdk.Artifact(kind + '-' + aid, type=KINDS[kind],
            description=row['label'], metadata=metadata)
        artifact.add_file(str(folder / 'manifest.json'), name='manifest.json')
        location = {'artifact_id': aid, 'kind': kind, 'host': 'betty',
            'local_directory': str(folder), 'payload_path': row['payload_path'],
            'payload_policy': row['payload_policy'], 'remote_payload_complete': row['remote_payload_complete'],
            'payload_hashes': 'Original immutable manifest; checkpoints additionally identify checkpoint_sha256 in recipe.',
            'directory_reference_is_not_remote_backup': row['payload_policy'] != 'upload'}
        atomic_json(stage / 'location.json', location)
        atomic_json(stage / 'lineage.json', {'artifact_id': aid, 'parents': parent_rows})
        artifact.add_file(str(stage / 'location.json'), name='_registration/location.json')
        artifact.add_file(str(stage / 'lineage.json'), name='_registration/lineage.json')
        uploaded = ['manifest.json', '_registration/location.json', '_registration/lineage.json']
        for name in row['upload_names']:
            if name.startswith('_registration/'):
                raise ValueError('Payload collides with registration metadata')
            source = folder / name
            if file_digest(source) != manifest['files'][name]:
                raise ValueError('Scientific output changed since publication: ' + name)
            artifact.add_file(str(source), name=name)
            uploaded.append(name)
        payload_refs = []
        if row['payload_policy'] != 'upload':
            name = '_registration/payload-location'
            artifact.add_reference(reference_uri(row['payload_path']), name=name, checksum=False)
            payload_refs.append(name)
        if 'direct_reference_dependencies_omitted' not in metadata:
            for parent, remote in zip(parent_rows, parent_remotes):
                artifact.add_reference(remote.get_entry('manifest.json'),
                    name='_registration/parents/' + parent['kind'] + '/' + parent['id'] + '/manifest.json')
        expected = {name: {'digest': entry.digest, 'ref': entry.ref}
                    for name, entry in artifact.manifest.entries.items()}
        return artifact, metadata, expected, parent_rows, uploaded, payload_refs

    def publish_one(self, row):
        kind, aid = row['kind'], row['artifact_id']
        previous = read_receipt(self.store, kind, aid)
        if previous and previous.get('state') == 'synced':
            if previous.get('registration_plan_id') != self.plan['plan_id']:
                raise ValueError('Selected artifact already has an unrelated synchronized receipt: ' + aid)
            return previous
        artifact, metadata, expected, parents, uploaded, payload_refs = self.prepare(row)
        entity, project = row['destination']
        # Recover a committed version after interruption before local receipt.
        remote = self.existing(f'{entity}/{project}/{kind}-{aid}:latest')
        if remote is None:
            run = self.run(entity, project, parents)
            committed = run.log_artifact(artifact, aliases=['latest', 'local-' + aid[:16]])
            self.ledger['artifacts'][aid] = {'state': 'uploading', 'kind': kind}
            self.save()
            committed.wait(timeout=600)
            remote = self.api.artifact(f'{entity}/{project}/{committed.name}')
        dependency_ids = ([] if 'direct_reference_dependencies_omitted' in metadata
                          else [parent['remote_artifact_id'] for parent in parents])
        verify_remote(remote, expected, metadata, dependency_ids)
        producer = remote.logged_by()
        if (producer is None or producer.id != metadata['registration_run_id']
                or producer.project != project or producer.entity != entity):
            raise ValueError('Remote artifact has an unexpected registration producer')
        receipt = {'schema_version': 1, 'artifact_id': aid, 'kind': kind,
            'entity': entity, 'project': project, 'state': 'synced', 'historical': True,
            'registration_plan_id': self.plan['plan_id'], 'qualified_name': committed_name(f'{entity}/{project}/{remote.name}', remote),
            'url': remote.url, 'payload_policy': row['payload_policy'],
            'remote_payload_complete': row['remote_payload_complete'], 'synchronized_at': now(),
            'producer_run_id': metadata['registration_run_id'], 'producer_role': 'historical_registration',
            'uploaded_files': uploaded, 'payload_references': payload_refs,
            'parents': parents, 'verified_dependency_ids': dependency_ids,
            'note': 'Historical registration; referenced tensors remain on Betty. Exact artifact dependencies verified on server.'}
        if 'direct_reference_dependencies_omitted' in metadata:
            receipt['direct_reference_dependencies_omitted'] = metadata['direct_reference_dependencies_omitted']
            receipt['note'] = 'Historical registration; referenced tensors remain on Betty. Complete inputs are recorded in ordinary run lineage and lineage.json; direct references are omitted due to the server dependency limit.'
        atomic_json(receipt_path(self.store, kind, aid), receipt)
        self.ledger['artifacts'][aid] = dict(receipt, verified_at=now())
        self.save()
        print(json.dumps({'artifact_id': aid, 'kind': kind, 'state': 'synced', 'policy': row['payload_policy']}), flush=True)
        return receipt

    def verify_run_lineage(self):
        groups = {}
        for row in self.plan['artifacts']:
            receipt = read_receipt(self.store, row['kind'], row['artifact_id'])
            key = receipt['entity'], receipt['project'], receipt['producer_run_id']
            group = groups.setdefault(key, {'parents': set(), 'outputs': set()})
            expected = {parent['remote_artifact_id'] for parent in receipt['parents']}
            if group['outputs'] and group['parents'] != expected:
                raise ValueError('Registration group merged different parent sets')
            group['parents'] = expected
            group['outputs'].add(self.api.artifact(receipt['qualified_name']).id)
        for key, expected in groups.items():
            run = self.api.run('/'.join(key))
            used = {artifact.id for artifact in run.used_artifacts()}
            outputs = {artifact.id for artifact in run.logged_artifacts()}
            if used != expected['parents'] or outputs != expected['outputs']:
                raise ValueError('Registration run inputs/outputs differ from its exact group: ' + '/'.join(key))
        self.ledger['run_lineage_verified_at'] = now()
        self.ledger['registration_runs'] = len(groups)
        self.save()

    def publish(self):
        failed = True
        try:
            self.preflight()
            priority = {'checkpoints': 0, 'collections': 1, 'analyses': 2}
            execution_order = topological_order(self.plan['artifacts'],
                key_order=lambda key: (priority[key[0]], key[1]))
            for row in execution_order:
                self.publish_one(row)
            # Finish streams before independently enumerating run graph edges.
            self.close()
            self.verify_run_lineage()
            failed = False
        finally:
            self.close(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', default=str(ROOT / 'artifacts'))
    parser.add_argument('--plan-output', default=str(PLAN_PATH))
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Use an authorized existing allocation, not the login node')
    store = ArtifactStore(args.store)
    plan = build_plan(store)
    if args.publish and Path(args.plan_output).is_file():
        saved = json.loads(Path(args.plan_output).read_text())
        if saved['plan_id'] != plan['plan_id']:
            raise ValueError('Plan changed since review; inspect and regenerate the plan first')
    atomic_json(args.plan_output, plan)
    print(json.dumps(plan['summary'], indent=2))
    if args.publish:
        with catalog_lock(store.root, 'historical-publication'):
            HistoricalPublisher(store, plan).publish()


if __name__ == '__main__':
    main()
