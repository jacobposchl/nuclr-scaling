#!/usr/bin/env python
"""Preserve legacy Betty outputs in the artifact tree (run on authorized compute).

Dry-run inventories paths. --apply publishes immutable archives, verifies each
payload, records relocations, and only then removes redundant source entries.
This does not contact a workstation or operate a transfer service.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts.store import ArtifactStore, digest, file_digest
from src.artifacts.lifecycle import atomic_json, record_locations, resolve_path
from src.artifacts.catalog import rebuild_checkpoint_catalog


def inventory(folder):
    files, links = {}, {}
    iterator = folder.rglob('*') if folder.is_dir() else [folder]
    for path in sorted(iterator):
        relative = str(path.relative_to(folder)) if folder.is_dir() else path.name
        if path.is_symlink():
            links[relative] = os.readlink(path)
        elif path.is_file():
            files[relative] = {'sha256': file_digest(path), 'bytes': path.stat().st_size}
    return files, links


def original_name(path, root):
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


def detach_mutable_checkpoint(source, owned):
    """Give rolling state independent bytes before moving or reusing it."""
    source, owned = Path(source), Path(owned)
    if not os.path.samefile(source, owned):
        return None
    checksum = file_digest(owned)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + source.name + '-detached-', dir=source.parent)
    os.close(descriptor)
    try:
        shutil.copy2(source, temporary)
        if file_digest(temporary) != checksum or file_digest(source) != checksum:
            raise RuntimeError('Mutable checkpoint changed during detachment: ' + str(source))
        os.replace(temporary, source)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    if os.path.samefile(source, owned):
        raise RuntimeError('Mutable checkpoint still shares owned storage: ' + str(source))
    return {'action': 'detached_mutable_checkpoint', 'source': str(source),
            'owned_snapshot': str(owned), 'sha256': checksum}


def archive(store, source, operation='legacy_output_archive', kind='analyses'):
    """Archive without rewriting source bytes; resolve links via the location map."""
    source = Path(source).absolute()
    if not source.exists() and not source.is_symlink():
        return None
    root = store.root.parent
    label = original_name(source, root)
    if source.is_symlink():
        target = os.readlink(source)
        recipe = {'operation': operation, 'source_location': label, 'symbolic_link': target}
        with store.build(kind, recipe, label='Historical link ' + label) as (stage, aid):
            if stage is not None:
                atomic_json(stage/'link.json', recipe)
        target = Path(target) if Path(target).is_absolute() else source.parent/target
        record_locations({str(source): str(target.absolute())}, store.root)
        source.unlink()
        return {'source': label, 'artifact_id': aid, 'action': 'preserved_link', 'target': str(target)}
    files, links = inventory(source)
    if 'migration-provenance.json' in files:
        raise RuntimeError('Reserved import filename collision: ' + label)
    original_manifest = None
    if source.is_dir() and (source / 'manifest.json').is_file():
        try:
            original_manifest = json.loads((source / 'manifest.json').read_text())
            expected = store.path(original_manifest['kind'], original_manifest['id'])
            if source != expected and expected.exists() and not links:
                canonical_files, canonical_links = inventory(expected)
                if files == canonical_files and not canonical_links:
                    store.read(original_manifest['kind'], original_manifest['id'])
                    record_locations({str(source): str(expected)}, store.root)
                    shutil.rmtree(source)
                    return {'source': label, 'destination': str(expected), 'action': 'verified_duplicate'}
        except (ValueError, KeyError, OSError):
            original_manifest = None
    recipe = {'operation': operation, 'source_location': label,
              'files': files, 'symbolic_links': links,
              'interpretation': 'Preserved historical evidence; not a new scientific computation.'}
    parents = []
    if original_manifest and store.path(original_manifest['kind'], original_manifest['id']).exists():
        parents = [{'kind': original_manifest['kind'], 'id': original_manifest['id']}]
    renamed = {}
    with store.build(kind, recipe, label='Historical ' + label, parents=parents) as (stage, aid):
        if stage is not None:
            for relative in files:
                # Imported manifests are evidence, never the new store manifest.
                target_relative = ('original-manifest.json' if relative == 'manifest.json' else relative)
                if target_relative == 'original-manifest.json' and target_relative in files:
                    raise RuntimeError('Reserved import filename collision: ' + label)
                renamed[relative] = target_relative
                target = stage / target_relative
                target.parent.mkdir(parents=True, exist_ok=True)
                origin = source / relative if source.is_dir() else source
                os.link(origin, target)
            atomic_json(stage / 'migration-provenance.json', {
                'source': label, 'source_files': files, 'symbolic_links': links,
                'imported_at': datetime.now(timezone.utc).isoformat(),
                'note': 'Original execution status is preserved in its files; archive publication does not assert scientific completion.'})
    destination = store.path(kind, aid)
    store.read(kind, aid, verify=True)
    mappings = {str(source): str(destination) if source.is_dir() else str(destination / source.name)}
    if 'manifest.json' in files:
        mappings[str(source / 'manifest.json')] = str(destination / 'original-manifest.json')
    for relative, target in links.items():
        link = source / relative
        absolute_target = Path(target) if Path(target).is_absolute() else link.parent / target
        mappings[str(link)] = str(absolute_target.absolute())
    # Check before publishing mappings so a detected writer leaves reads on
    # the original source. The migration requires quiescent source jobs.
    after_files, after_links = inventory(source)
    if (after_files, after_links) != (files, links):
        raise RuntimeError('Source changed during migration: ' + label)
    record_locations(mappings, store.root)
    if source.is_dir() and not source.is_symlink():
        shutil.rmtree(source)
    else:
        source.unlink()
    return {'source': label, 'destination': str(destination), 'artifact_id': aid,
            'kind': kind, 'action': 'archived', 'files': len(files), 'links': links}


def relocate(store, source, target, *, record_mapping=True):
    source, target = Path(source), Path(target)
    if not source.exists():
        return None
    if target.exists():
        if source.is_dir() and target.is_dir():
            # Permit unrelated execution caches already created at the new root.
            for child in source.iterdir():
                if (target/child.name).exists():
                    raise RuntimeError('Destination collision: ' + str(target/child.name))
            for child in list(source.iterdir()):
                os.rename(child, target/child.name)
            source.rmdir()
            if record_mapping:
                record_locations({str(source.absolute()): str(target.absolute())}, store.root)
            return {'source': str(source), 'destination': str(target), 'action': 'working_state_relocated'}
        raise RuntimeError('Destination exists: ' + str(target))
    target.parent.mkdir(parents=True, exist_ok=True)
    os.rename(source, target)
    if record_mapping:
        record_locations({str(source.absolute()): str(target.absolute())}, store.root)
    return {'source': str(source), 'destination': str(target), 'action': 'working_state_relocated'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--store', default='artifacts')
    p.add_argument('--apply', action='store_true')
    p.add_argument('--phase', choices=['checkpoints', 'archives', 'verify'], required=True)
    p.add_argument('--outputs-only', action='store_true', help='Archive independent outputs while checkpoint migration runs')
    args = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        p.error('Run on an authorized allocation, not the login node')
    os.environ['WANDB_MODE'] = 'disabled'
    store = ArtifactStore(args.store)
    root = store.root.parent
    ledger_path = store.root / ('catalog/migration/local-storage-archives-ledger.json'
                               if args.phase == 'archives' else 'catalog/migration/local-storage-ledger.json')
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {'actions': []}
    def save(row):
        if row:
            ledger['actions'].append(row)
            atomic_json(ledger_path, ledger)
            print(json.dumps(row), flush=True)
    if args.phase == 'checkpoints':
        with store.defer_checkpoint_catalog():
            # First preserve registered checkpoint identities and references.
            for manifest in list(store.list('checkpoints')):
                if args.apply:
                    target = store.materialize_checkpoint(manifest['id'])
                    save({'action': 'materialized_checkpoint', 'artifact_id': manifest['id'], 'destination': str(target)})
                else:
                    print(json.dumps({'checkpoint_id': manifest['id']}), flush=True)
            # Include retained epochs/best files not previously registered.
            for folder in (root / 'runs', root / '.validation-output'):
                for source in sorted(folder.rglob('*.pt')):
                    if not source.is_file() or source.is_symlink():
                        continue
                    if source.name == 'last.pt':
                        if args.apply:
                            existing = store.resolve_path(source)
                            owns_registered_snapshot = (existing.is_relative_to(store.root / 'checkpoints')
                                                        and existing.is_file())
                            if owns_registered_snapshot:
                                save(detach_mutable_checkpoint(source, existing))
                            save(relocate(store, source,
                                          store.root / '.working/legacy-resume' / source.relative_to(root),
                                          record_mapping=not owns_registered_snapshot))
                        continue
                    if not re.fullmatch(r'(epoch_\d+|best)\.pt', source.name):
                        continue
                    if not args.apply:
                        print(json.dumps({'unclassified_checkpoint': str(source)}), flush=True)
                        continue
                    resolved = resolve_path(source, store.root)
                    if resolved == source:
                        epoch = re.search(r'epoch_(\d+)', source.name)
                        provenance = {'status': 'historical_import', 'original_path': str(source),
                                      'epoch': int(epoch.group(1)) if epoch else None,
                                      'run_directory': str(source.parent),
                                      'model_family': 'zen' if 'zen' in str(source).lower() else 'nuclr'}
                        aid = store.register_checkpoint(source, provenance, label=original_name(source, root))
                        resolved = store.materialize_checkpoint(aid)
                        save({'action': 'registered_checkpoint', 'artifact_id': aid, 'source': str(source), 'destination': str(resolved)})
                    if resolved != source:
                        if file_digest(source) != file_digest(resolved):
                            raise RuntimeError('Checkpoint mismatch: ' + str(source))
                        source.unlink()
    elif args.phase == 'archives':
        working = [(root/'results/cache', store.root/'.working/cache'),
                   (root/'wandb', store.root/'.working/wandb-legacy'),
                   (root/'.uv-cache', store.root/'.working/cache/uv'),
                   (store.root/'extraction_runs', store.root/'.working/extraction')]
        for source, target in working:
            if args.apply:
                save(relocate(store, source, target))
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
                if args.apply:
                    save(archive(store, source, operation))
                else:
                    print(json.dumps({'archive': str(source), 'operation': operation}), flush=True)
            if args.apply:
                base.rmdir()
        for name in ('betty-usage-2026-11', 'compute-spending-tool', 'transfer_inventory'):
            source = store.root/name
            if source.exists() and args.apply:
                save(archive(store, source, 'legacy_support_archive'))
        if (root/'vinams_embs').exists() and args.apply:
            save(archive(store, root/'vinams_embs', 'legacy_input_archive', kind='collections'))
        source = store.root/'migration_inventory'
        if source.exists() and args.apply:
            save(relocate(store, source, store.root/'catalog/migration/legacy-inventory'))
    else:
        checked = []
        archive_ledger = store.root/'catalog/migration/local-storage-archives-ledger.json'
        if archive_ledger.exists():
            ledger['actions'].extend(json.loads(archive_ledger.read_text())['actions'])
        migrated = {a['artifact_id'] for a in ledger['actions'] if a.get('artifact_id')}
        for manifest in store.list():
            full = manifest['id'] in migrated or manifest['kind'] == 'checkpoints'
            store.read(manifest['kind'], manifest['id'], verify=full)
            if manifest['kind'] == 'checkpoints':
                store.checkpoint_path(manifest['id'])
            checked.append({'kind': manifest['kind'], 'id': manifest['id'],
                            'verification': 'full_payload' if full else 'unchanged_manifest'})
        atomic_json(store.root/'catalog/migration/integrity-verification.json', {
            'verified_at': datetime.now(timezone.utc).isoformat(), 'artifacts': checked})
        print(json.dumps({'verified_artifacts': len(checked)}), flush=True)


if __name__ == '__main__':
    main()
