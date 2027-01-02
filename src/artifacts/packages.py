"""Portable, immutable selections of existing artifacts; no transfer service calls.

Planning reads metadata. Build/verify/import hash payloads and belong on an
authorized compute allocation. Packages are transport records, not new science.
"""

import argparse
import csv
import errno
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import socket
import tempfile
from datetime import datetime, timezone

from .catalog import checkpoint_origin
from .lifecycle import atomic_json, catalog_lock, protected_source, working_path
from .inputs import add_input_args, store_from_args
from .store import ArtifactStore, digest, file_digest


def _now():
    return datetime.now(timezone.utc).isoformat()


def _read(path):
    return json.loads(Path(path).read_text())


def _inside(root, relative):
    """Reject traversal and symlinks, including symlinked parent directories."""
    part = PurePosixPath(relative)
    if (not relative or part.is_absolute() or '..' in part.parts
            or str(part) != relative or '\\' in relative):
        raise ValueError(f"Unsafe package path: {relative}")
    path = Path(root)
    for component in part.parts:
        path = path / component
        if path.is_symlink():
            raise ValueError(f"Symlink in package path: {path}")
    return path


def _portable(plan):
    return {k: v for k, v in plan.items() if k not in
            ('package_id', 'source_store', 'created_at', 'files')} | {
        'files': {p: {k: v for k, v in r.items() if k != 'source'}
                  for p, r in plan['files'].items()}}


def _check_identity(record):
    if record.get('schema_version') != 1 or record.get('package_id') != digest(_portable(record)):
        raise ValueError('Package/plan identity does not match its contents')
    if len({r['id'] for r in record['artifacts']}) != len(record['artifacts']):
        raise ValueError('Duplicate artifact version in package')
    for row in record['artifacts']:
        ArtifactStore('.').path(row['kind'], row['id'])
        if row['path'] != f"artifacts/{row['kind']}/{row['id']}":
            raise ValueError('Artifact folder must match its kind and identity')
    for relative in record['files']:
        _inside(Path('/__package_path_validation__'), relative)


def plan_package(store, runs, epochs='all', products=('checkpoints',),
                 datasets=(), output_mode=None, collection_ids=()):
    runs = sorted(set(runs))
    products = sorted(set(products))
    if not runs or not products or set(products) - {'checkpoints', 'collections'}:
        raise ValueError('Select runs and checkpoints and/or collections')
    wanted = None if epochs in ('all', 'final') else {int(x) for x in epochs.split(',')}
    if wanted is not None and (not wanted or min(wanted) < 1):
        raise ValueError('Epochs must be positive')
    checkpoints = []
    # Authoritative manifests avoid depending on a possibly stale derived index.
    for manifest in store.list('checkpoints'):
        training = manifest['recipe'].get('training', {})
        run = training.get('run_id')
        epoch = training.get('completed_epochs', training.get('epoch'))
        if not run and epoch is not None and 'reference.json' in manifest['files']:
            _, run = checkpoint_origin(store, manifest)
        if run in runs and epoch is not None and (wanted is None or epoch in wanted):
            checkpoints.append((run, int(epoch), manifest))
    for run in runs:
        found = {epoch for r, epoch, _ in checkpoints if r == run}
        if not found or (wanted is not None and wanted - found):
            raise ValueError(f'Missing requested checkpoints for run {run}: {wanted or epochs}')
    if epochs == 'final':
        last = {r: max(e for r2, e, _ in checkpoints if r2 == r) for r in runs}
        checkpoints = [(r, e, m) for r, e, m in checkpoints if e == last[r]]
    keys = [(r, e) for r, e, _ in checkpoints]
    if len(keys) != len(set(keys)):
        raise ValueError('Multiple checkpoint identities for one run/epoch; resolve ambiguity first')
    checkpoints.sort(key=lambda x: (x[0], x[1]))
    selected = []
    by_checkpoint = {m['id']: (r, e, m) for r, e, m in checkpoints}
    if 'checkpoints' in products:
        selected.extend((r, e, m) for r, e, m in checkpoints)
    if 'collections' in products:
        candidates = {}
        for m in store.list('collections'):
            recipe = m['recipe']
            parent = recipe.get('checkpoint_id')
            if parent not in by_checkpoint:
                continue
            population = sorted({s['dataset_id'] for s in recipe.get('selection', [])})
            if datasets and population != sorted(set(datasets)):
                continue
            if output_mode and recipe.get('output') != output_mode:
                continue
            if collection_ids and m['id'] not in collection_ids:
                continue
            if {"kind": "checkpoints", "id": parent} not in m["parents"]:
                raise ValueError("Collection checkpoint disagrees with lineage")
            candidates.setdefault(parent, []).append(m)
        for parent, (run, epoch, _) in by_checkpoint.items():
            matches = candidates.get(parent, [])
            if len(matches) != 1:
                raise ValueError(f'Expected one collection for {run} epoch {epoch}; found '
                                 f'{len(matches)}. Specify --dataset, --output-mode or --collection-id.')
            selected.append((run, epoch, matches[0]))
        matched = {m['id'] for _, _, m in selected if m['kind'] == 'collections'}
        if set(collection_ids) - matched:
            raise ValueError('Some explicit collection IDs do not match the selected checkpoints')
    files, rows, mappings = {}, [], {}

    def add(relative, source, checksum=None):
        _inside(Path('/__package_path_validation__'), relative)
        source = Path(source)
        if source.is_symlink() or not source.is_file():
            raise ValueError(f'Missing or symlinked source file: {source}')
        record = {'source': str(source.absolute()), 'size_bytes': source.stat().st_size,
                  'sha256': checksum or file_digest(source)}
        if relative in files and files[relative] != record:
            raise ValueError(f'Conflicting package file: {relative}')
        files[relative] = record

    for run, epoch, m in sorted(selected, key=lambda x: (x[0], x[1], x[2]['kind'])):
        kind, identity = m['kind'], m['id']
        folder = store.path(kind, identity)
        prefix = f'artifacts/{kind}/{identity}'
        for relative, checksum in m['files'].items():
            add(f'{prefix}/{relative}', _inside(folder, relative), checksum)
        add(f'{prefix}/manifest.json', folder / 'manifest.json')
        if kind == 'checkpoints':
            reference = _read(folder / 'reference.json')
            payload = store.checkpoint_path(identity, verify=False)
            checksum = m['recipe']['checkpoint_sha256']
            if reference.get('relative'):
                relative = f"{prefix}/{reference['path']}"
                if relative not in files or files[relative]['sha256'] != checksum:
                    raise ValueError('Checkpoint payload is not covered by its manifest')
            else:
                # Preserve legacy reference.json and materialize its payload separately.
                relative = f'artifacts/checkpoints/payloads/{checksum}/checkpoint.pt'
                add(relative, payload, checksum)
                old = reference['path']
                if old in mappings and mappings[old] != relative:
                    raise ValueError('Ambiguous historical checkpoint location')
                mappings[old] = relative
        recipe = m['recipe']
        population = sorted({s['dataset_id'] for s in recipe.get('selection', [])})
        rows.append({'kind': kind, 'id': identity, 'label': m.get('label', ''),
                     'run_id': run, 'epoch': epoch, 'path': prefix,
                     'datasets': population, 'output': recipe.get('output'),
                     'representation': recipe.get('representation'),
                     'parents': m.get('parents', [])})
    included = {(r['kind'], r['id']) for r in rows}
    dependencies, visited = [], set(included)
    pending = [p for r in rows for p in r['parents']]
    while pending:
        parent = pending.pop()
        key = (parent['kind'], parent['id'])
        if key in visited:
            continue
        visited.add(key)
        entry = dict(parent, payload_included=False)
        path = store.path(*key) / 'manifest.json'
        if path.exists():
            m = store.read(*key, verify=False)
            relative = f'provenance/{key[0]}/{key[1]}/manifest.json'
            add(relative, path)
            entry['manifest_path'] = relative
            pending.extend(m.get('parents', []))
        else:
            entry['manifest_path'] = None
        dependencies.append(entry)
    plan = {'schema_version': 1, 'source_store': str(store.root), 'created_at': _now(),
            'selection': {'runs': runs, 'epochs': epochs, 'products': products,
                          'datasets': sorted(set(datasets)), 'output': output_mode},
            'artifacts': rows, 'dependencies': sorted(dependencies, key=lambda x: (x['kind'], x['id'])),
            'locations': mappings, 'files': files,
            'payload_bytes': sum(v['size_bytes'] for v in files.values())}
    plan['package_id'] = digest(_portable(plan))
    return plan


def _inventory(record):
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter='\t', lineterminator='\n')
    writer.writerow(['run_id', 'epoch', 'kind', 'label', 'datasets', 'output', 'path', 'bytes'])
    for row in record['artifacts']:
        size = sum(f['size_bytes'] for p, f in record['files'].items()
                   if p.startswith(row['path'] + '/'))
        writer.writerow([row['run_id'], row['epoch'], row['kind'], row['label'],
                         ','.join(row['datasets']), row['output'] or '', row['path'], size])
    return buffer.getvalue()


def _readme(record, *, legacy=False):
    # Existing v1 packages authenticated this exact text too.
    imported = ('Import copies artifacts, verifies existing duplicates, and rebuilds the local checkpoint catalog.\n'
                if legacy else 'Import copies artifacts and verifies existing duplicates against immutable manifests.\n')
    return (f"Portable artifact package {record['package_id']}\n\n"
            f"{len(record['artifacts'])} artifacts; {record['payload_bytes'] / 1e9:.3f} GB plus package metadata.\n"
            'Select this entire folder in Globus. inventory.tsv lists the exact selection.\n'
            'Payload files may be hard-linked to the source store: do not edit them.\n'
            'Keep the original manifests and artifact IDs. No raw recordings or environment are bundled.\n'
            'Dependencies with payload_included=false are provenance references only.\n\n'
            'On the destination, from a checkout containing the packaging tool:\n'
            '  python -m src.artifacts.packages verify /path/to/received-package\n'
            '  python -m src.artifacts.packages --store /path/to/artifacts import /path/to/received-package\n'
            f'{imported}'
            'Ready means the local package passed checks; it does not confirm delivery or W&B synchronization.\n')


def _check_file(path, record):
    if not path.is_file() or path.stat().st_size != record['size_bytes'] or file_digest(path) != record['sha256']:
        raise ValueError(f'Missing, changed, or corrupt package file: {path}')


def verify_package(folder):
    folder = Path(folder).resolve()
    record = _read(folder / 'package.json')
    _check_identity(record)
    for relative, info in record['files'].items():
        _check_file(_inside(folder, relative), info)
    for name, expected in [('inventory.tsv', _inventory(record)), ('README.txt', _readme(record))]:
        observed = _inside(folder, name).read_text()
        if observed != expected and not (name == 'README.txt' and observed == _readme(record, legacy=True)):
            raise ValueError(f'Changed package metadata: {name}')
    expected_locations = {'schema_version': 1, 'locations': record['locations']}
    if _read(_inside(folder, 'artifacts/catalog/locations.json')) != expected_locations:
        raise ValueError('Changed package location mappings')
    expected_files = set(record['files']) | {'package.json', 'inventory.tsv', 'README.txt',
                                           'artifacts/catalog/locations.json', 'READY.json'}
    for path in folder.rglob('*'):
        relative = path.relative_to(folder).as_posix()
        if path.is_symlink() or (path.is_file() and relative not in expected_files):
            raise ValueError(f'Unexpected package file: {relative}')
    store = ArtifactStore(folder / 'artifacts')
    declared_locations = {}
    for row in record['artifacts']:
        m = store.read(row['kind'], row['id'], verify=False)
        if row['kind'] == 'collections' and m['recipe'].get('checkpoint_id'):
            parent = {"kind": "checkpoints", "id": m["recipe"]["checkpoint_id"]}
            if parent not in m["parents"]:
                raise ValueError("Collection checkpoint disagrees with lineage")
        if m.get('parents', []) != row['parents']:
            raise ValueError('Package lineage differs from manifest')
        for relative, checksum in m['files'].items():
            info = record['files'].get(row['path'] + '/' + relative)
            if not info or info['sha256'] != checksum:
                raise ValueError('Artifact manifest is not fully covered by package')
        if row['kind'] == 'checkpoints':
            path = store.checkpoint_path(row['id'], verify=False)
            relative = path.relative_to(folder).as_posix()
            reference = _read(_inside(folder, row['path'] + '/reference.json'))
            if not reference.get('relative'):
                if declared_locations.setdefault(reference['path'], relative) != relative:
                    raise ValueError("Conflicting legacy payload references")
            if record['files'].get(relative, {}).get('sha256') != m['recipe']['checkpoint_sha256']:
                raise ValueError('Checkpoint payload missing from package')
    payloads = {rel for rel in record["files"] if rel.startswith("artifacts/checkpoints/payloads/")}
    if declared_locations != record['locations'] or payloads != set(declared_locations.values()):
        raise ValueError("Package location mapping disagrees with checkpoint manifests")
    for dep in record['dependencies']:
        if dep['manifest_path']:
            m = _read(_inside(folder, dep['manifest_path']))
            if m['kind'] != dep['kind'] or m['id'] != dep['id'] or store.identity(m['kind'], m['recipe']) != m['id']:
                raise ValueError('Invalid dependency provenance')
    return {'state': 'verified', 'package_id': record['package_id'],
            'files': len(record['files']), 'artifacts': len(record['artifacts']),
            'payload_bytes': record['payload_bytes'], 'verified_at': _now()}


def build_package(store, plan, name, output_parent=None, copy=False):
    _check_identity(plan)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', name):
        raise ValueError('Use a simple package name without slashes')
    parent = working_path(output_parent or store.root / '.working/packages', store.root)
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / f"{name}-{plan['package_id'][:12]}"
    with catalog_lock(store.root, 'package-' + plan['package_id']):
        if destination.exists():
            result = verify_package(destination)
            if result['package_id'] != plan['package_id']:
                raise ValueError('Existing package identity differs')
            receipt = _read(destination / 'READY.json')
            if receipt.get('state') != 'ready' or receipt.get('package_id') != plan['package_id']:
                raise ValueError('Invalid ready receipt')
            return dict(receipt, path=str(destination), reused=True)
        stage = Path(tempfile.mkdtemp(prefix='.' + name + '-building-', dir=parent))
        counts = {'hardlinked': 0, 'copied': 0}
        try:
            for relative, info in plan['files'].items():
                source = Path(info['source'])
                if source.is_symlink() or not source.is_file() or source.stat().st_size != info['size_bytes']:
                    raise ValueError(f'Source changed after planning: {source}')
                target = _inside(stage, relative)
                target.parent.mkdir(parents=True, exist_ok=True)
                if not copy:
                    try:
                        os.link(source, target)
                        counts['hardlinked'] += 1
                        continue
                    except OSError as error:
                        if error.errno not in (errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP, errno.EMLINK):
                            raise
                shutil.copy2(source, target)
                counts['copied'] += 1
            record = _portable(plan) | {'package_id': plan['package_id']}
            atomic_json(stage / 'package.json', record)
            (stage / 'inventory.tsv').write_text(_inventory(record))
            (stage / 'README.txt').write_text(_readme(record))
            atomic_json(stage / 'artifacts/catalog/locations.json',
                        {'schema_version': 1, 'locations': record['locations']})
            verified = verify_package(stage)
            receipt = dict(verified, state='ready', path=str(destination), created_at=_now(),
                           host=socket.gethostname(), job_id=os.environ.get('SLURM_JOB_ID'),
                           implementation_sha256=file_digest(Path(__file__)),
                           storage=counts, transfer_status='not_observed',
                           wandb_status='not_applicable_transport_only')
            atomic_json(stage / 'READY.json', receipt)
            os.rename(stage, destination)
        except BaseException:
            shutil.rmtree(stage)
            raise
        return receipt


def import_package(store, folder, *, receipt_output=None):
    folder = Path(folder).resolve()
    if store.inputs or protected_source(store.root):
        raise ValueError("Package import needs an independent writable destination")
    package_digest = file_digest(folder / 'package.json')
    result = verify_package(folder)
    record = _read(folder / 'package.json')
    if file_digest(folder / 'package.json') != package_digest:
        raise ValueError('Transport record changed during verification')
    output = receipt_output or os.environ.get("EDEN_OUTPUT_DIR")
    if output:
        output = working_path(Path(output).absolute(), store.root) / ("package-import-" + record["package_id"])
        if output.is_relative_to(folder) or output.exists() or output.is_symlink():
            raise ValueError("Choose a fresh receipt location outside the received package")
    if store.root == folder / 'artifacts' or store.root.is_relative_to(folder):
        raise ValueError('Import destination must be outside the received package')
    imported, existing = [], []
    # Import always copies: later edits to an inbox must not change owned products.
    with catalog_lock(store.root, 'package-import'):
        # Refuse mismatched duplicate IDs and old references before installing bytes.
        for row in record['artifacts']:
            destination = _inside(store.root, row['path'].removeprefix('artifacts/'))
            member = row["path"] + "/manifest.json"
            _check_file(_inside(folder, member), record["files"][member])
            if destination.exists():
                current = store.read(row['kind'], row['id'])
                incoming = _read(_inside(folder, row['path'] + '/manifest.json'))
                if (current['files'] != incoming['files']
                        or current.get('parents', []) != incoming.get('parents', [])):
                    raise ValueError(f'Conflicting existing artifact: {destination}')
        for old, relative in record['locations'].items():
            current = store.resolve_path(old)
            if current.exists() and file_digest(current) != record['files'][relative]['sha256']:
                raise ValueError(f'Conflicting destination location mapping: {old}')
            destination = _inside(store.root, relative.removeprefix('artifacts/'))
            if destination.exists():
                _check_file(destination, record['files'][relative])
        # Install content-addressed weights before making legacy manifests visible.
        for relative in sorted(set(record['locations'].values())):
            info = record['files'][relative]
            with catalog_lock(store.root, 'checkpoint-payload-' + info['sha256']):
                destination = _inside(store.root, relative.removeprefix('artifacts/'))
                if destination.exists():
                    _check_file(destination, info)
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                fd, temporary = tempfile.mkstemp(prefix='.import-', dir=destination.parent)
                os.close(fd)
                try:
                    shutil.copy2(_inside(folder, relative), temporary)
                    _check_file(Path(temporary), info)
                    os.replace(temporary, destination)
                finally:
                    Path(temporary).unlink(missing_ok=True)
        for row in record['artifacts']:
            destination = store.path(row['kind'], row['id'])
            source = _inside(folder, row['path'])
            with catalog_lock(store.root, f"{row['kind']}-{row['id']}"):
                if destination.exists():
                    current = store.read(row['kind'], row['id'])
                    incoming = _read(source / 'manifest.json')
                    if (current['files'] != incoming['files'] or current.get('parents', []) != incoming.get('parents', [])):
                        raise ValueError(f'Conflicting existing artifact: {destination}')
                    existing.append(row['id'])
                    continue
                working = store.root / '.working/package-import'
                working.mkdir(parents=True, exist_ok=True)
                stage = Path(tempfile.mkdtemp(prefix=row['id'][:12] + '-', dir=working))
                try:
                    shutil.copytree(source, stage, dirs_exist_ok=True)
                    _check_file(stage / 'manifest.json', record['files'][row['path'] + '/manifest.json'])
                    for relative, checksum in _read(stage / 'manifest.json')['files'].items():
                        if file_digest(_inside(stage, relative)) != checksum:
                            raise ValueError('Imported artifact changed during copy')
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    os.rename(stage, destination)
                finally:
                    if stage.exists():
                        shutil.rmtree(stage)
                imported.append(row['id'])
        result.update(state='imported', imported=imported, already_present=existing,
                      destination=str(store.root), wandb_status='not_applicable_transport_only',
                      package=str(folder), package_sha256=package_digest,
                      dependencies=record["dependencies"])
        if output:
            # Retain parent manifests in the job output. No mutable store-level copy
            # of the transport map or inventory is necessary for subsequent reads.
            output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
                for dep in record["dependencies"]:
                    relative = dep.get("manifest_path")
                    if relative:
                        target = _inside(tmp, relative)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(_inside(folder, relative), target)
                        _check_file(target, record["files"][relative])
                atomic_json(Path(tmp) / "import.json", result)
                os.rename(tmp, output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', default='artifacts')
    add_input_args(parser)
    sub = parser.add_subparsers(dest='command', required=True)
    plan = sub.add_parser('plan')
    plan.add_argument('--run', action='append', required=True)
    plan.add_argument('--epochs', default='all', help='all, final, or comma-separated epoch numbers')
    plan.add_argument('--products', nargs='+', choices=['checkpoints', 'collections'], default=['checkpoints'])
    plan.add_argument('--dataset', action='append', default=[], help='Exact extraction dataset set')
    plan.add_argument('--output-mode', choices=['unit_mean', 'both'])
    plan.add_argument('--collection-id', action='append', default=[])
    plan.add_argument('--output', required=True)
    build = sub.add_parser('build')
    build.add_argument('--plan', required=True)
    build.add_argument('--name', required=True)
    build.add_argument('--output-parent')
    build.add_argument('--copy', action='store_true')
    for name in ['verify', 'import']:
        command = sub.add_parser(name)
        command.add_argument('package')
        if name == 'import':
            command.add_argument('--receipt-output', type=Path)
    args = parser.parse_args()
    store = store_from_args(args)
    if args.command == 'plan':
        record = plan_package(store, args.run, args.epochs, args.products, args.dataset,
                              args.output_mode, args.collection_id)
        output = working_path(args.output, store.root)
        if output.exists() and _read(output) != record:
            raise ValueError('Plan path exists; choose a new plan filename')
        atomic_json(output, record)
        result = {'plan': str(output), 'package_id': record['package_id'],
                  'artifacts': len(record['artifacts']), 'files': len(record['files']),
                  'payload_bytes': record['payload_bytes'], 'dependencies': record['dependencies']}
    elif args.command == 'build':
        result = build_package(store, _read(args.plan), args.name, args.output_parent, args.copy)
    elif args.command == 'verify':
        result = verify_package(args.package)
    else:
        result = import_package(store, args.package, receipt_output=args.receipt_output)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
