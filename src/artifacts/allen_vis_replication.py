"""Five research-log analyses on the inductive VB-only and VC-only encoders."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import subprocess

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.compare_e10_visual_regions import read_dataset
from scripts.decode_allen_inductive_logistic import annotate, DATASETS, LABEL_ID, make_plans
from scripts.tune_allen_logistic_thresholds import make_cv_plan, validate_optimizer
from scripts.analyze_vb_information_retention import validate_math
from .allen_vis_readouts import (cloud_geometry, evaluate, fit_variants, head, logistic,
                                 logits, pair_directions, sequential_removal)
from .lifecycle import archived_record
from .store import ArtifactStore, digest, file_digest, implementation_stamp, write_json


def table(path, records):
    if not records:
        return
    fields = list(dict.fromkeys(key for row in records for key in row))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def inventory(config):
    entries = []
    for short, folder in config['packages'].items():
        path = archived_record(config['store'], Path(folder).absolute() / 'package.json')
        package = json.loads(path.read_text())
        for row in package['artifacts']:
            if row['kind'] == 'collections':
                if row['datasets'] != [DATASETS[short]] or row['output'] != 'unit_mean':
                    raise ValueError('Unexpected dataset or collection representation')
                entries.append(dict(dataset=short, epoch=row['epoch'], run_id=row['run_id'],
                                    collection_id=row['id'], package_id=package['package_id']))
    return sorted(entries, key=lambda r: (r['dataset'], r['epoch']))


def load(store, entry):
    manifest = store.read('collections', entry['collection_id'], verify=True)
    rows, values, pooling, _ = read_dataset(store, dict(entry, recipe=manifest['recipe']), DATASETS[entry['dataset']])
    rows = annotate(store, rows, entry['dataset'])
    if values.shape != (len(rows), 256):
        raise ValueError('Unexpected embedding dimension')
    return rows, values, dict(rows=digest(rows), pooling=digest(pooling))


def prepare(store, entries, folder, regions):
    metadata = folder / 'cohorts'
    metadata.mkdir()
    prepared, coverage, cohort_rows = {}, [], []
    for short in DATASETS:
        first = next(e for e in entries if e['dataset'] == short)
        if first['epoch'] != 5:
            raise ValueError('E5 anchor is missing')
        rows, values, fingerprint = load(store, first)
        plans = make_plans(rows, short)
        for task, plan in plans.items():
            if task == 'visual_region':
                plan['classes'] = sorted(regions)
            for split in ['train', 'test']:
                plan[split] = [i for i in plan[split] if rows[i]['brain_region'] in regions]
                if set(plan['labels'][i] for i in plan[split]) != set(plan['classes']):
                    raise ValueError('Configured region filter left a class without support')
            plan.pop('coverage')
            for split, indices in [('pretrain', plan['train']), ('eval', plan['test'])]:
                for c in plan['classes']:
                    selected = [i for i in indices if plan['labels'][i] == c]
                    coverage.append(dict(dataset=short, task=task, split=split, label=c,
                        neurons=len(selected), animals=len({rows[i]['subject_uid'] for i in selected})))
                cohort_rows.extend(dict(dataset=short, task=task, split=split, unit_uid=rows[i]['unit_uid'],
                    animal=rows[i]['subject_uid'], region=rows[i]['brain_region'], label=plan['labels'][i]) for i in indices)
        cv = make_cv_plan(rows, plans['cell_type'])
        if cv['anchored_animals'] or cv['fixed_offset_classes']:
            raise ValueError('This study requires animal-held-out tuning for every cell class')
        plan = plans['cell_type']
        x = np.asarray(values[plan['train']], dtype=float)
        y = np.asarray([plan['labels'][i] for i in plan['train']])
        with threadpool_limits(limits=1):
            anchor = head(logistic(x, y))
        np.savez_compressed(metadata / f'{short}_E5_head.npz', **anchor)
        table(metadata / f'{short}_tuning_folds.csv', [dict(unit_uid=rows[i]['unit_uid'],
            animal=rows[i]['subject_uid'], label=plan['labels'][i], fold=f)
            for i, f in zip(plan['train'], cv['folds'])])
        prepared[short] = dict(fingerprint=fingerprint, plans=plans, cv=cv)
        write_json(metadata / f'{short}_plan.json', prepared[short])
        print(short, 'cell cohort:', len(plan['train']), 'pretrain,', len(plan['test']),
              'eval;', cv['nfolds'], 'animal folds', flush=True)
    table(folder / 'coverage.csv', coverage)
    table(metadata / 'neurons.csv', cohort_rows)
    return prepared


def epoch_analysis(args):
    config, entry, prepared, folder = args
    folder = Path(folder)
    destination = folder / 'epochs' / entry['dataset'] / f"E{entry['epoch']}"
    destination.mkdir(parents=True)
    with threadpool_limits(limits=1):
        rows, values, fingerprint = load(ArtifactStore(config['store']), entry)
        if fingerprint != prepared['fingerprint']:
            raise ValueError('Neuron metadata, labels, order, or pooling changed across epochs')
        metrics, class_metrics, geometry_rows, matched_rows, between_rows = [], [], [], [], []
        key = dict(dataset=entry['dataset'], epoch=entry['epoch'])
        for task, plan in prepared['plans'].items():
            train, test = np.array(plan['train']), np.array(plan['test'])
            classes = np.array(plan['classes'])
            y = np.asarray([plan['labels'][i] for i in train])
            truth = np.asarray([plan['labels'][i] for i in test])
            x, query = np.asarray(values[train], dtype=float), np.asarray(values[test], dtype=float)
            animals = np.asarray([rows[i]['subject_uid'] for i in test])
            units = np.asarray([rows[i]['unit_uid'] for i in test])
            if task == 'cell_type':
                models, offset, candidates, selected, oof, all_offsets = fit_variants(
                    x, y, np.array(prepared['cv']['folds']), config['inverse_penalties'])
                candidates = [dict(**key, **c, selected=i == selected,
                                   offsets=json.dumps(all_offsets[i].tolist())) for i, c in enumerate(candidates)]
                table(destination / 'tuning_candidates.csv', candidates)
                np.savez_compressed(destination / 'tuning_oof.npz', logits=oof, offsets=all_offsets,
                    truth=y, classes=classes, folds=prepared['cv']['folds'], selected=selected)
                anchor = dict(np.load(folder / 'cohorts' / f"{entry['dataset']}_E5_head.npz"))
                models['E5_fixed'] = anchor
                for split, features, labels in [('pretrain', x, y), ('eval', query, truth)]:
                    within, matched, between = cloud_geometry(features, labels, config['geometry_subsamples'])
                    geometry_rows.extend(dict(**key, split=split, **r) for r in within)
                    matched_rows.extend(dict(**key, split=split, **r) for r in matched)
                    between_rows.extend(dict(**key, split=split, **r) for r in between)
                np.savez_compressed(destination / 'cell_data.npz', training=x, train_y=y,
                    query=query, truth=truth, animals=animals, unit_uid=units)
            else:
                models = dict(default=head(logistic(x, y)))
            for name, readout in models.items():
                np.testing.assert_array_equal(readout['classes'], classes)
                scores = logits(query, readout)
                if name == 'tuned':
                    scores += offset
                prediction = classes[scores.argmax(1)]
                stats, per_class, matrix, draws = evaluate(truth, prediction, animals, classes,
                                                            config['bootstrap_repeats'])
                metrics.append(dict(**key, task=task, method=name, **stats))
                class_metrics.extend(dict(**key, task=task, method=name, **row) for row in per_class)
                np.savez_compressed(destination / f'{task}_{name}.npz', **readout,
                    offsets=offset if name == 'tuned' else np.zeros(len(classes)),
                    unit_uid=units, truth=truth, prediction=prediction, scores=scores,
                    animals=animals, confusion=matrix, bootstrap=draws)
            if entry['epoch'] == 5 and task == 'cell_type':
                np.testing.assert_allclose(models['default']['coef'], anchor['coef'], atol=1e-12)
        for name, records in [('metrics', metrics), ('per_class', class_metrics), ('geometry', geometry_rows),
                              ('geometry_matched', matched_rows), ('geometry_separation', between_rows)]:
            table(destination / f'{name}.csv', records)
        write_json(destination / 'source.json', dict(**entry, cohort_fingerprint=fingerprint))
    return entry['dataset'], entry['epoch']


def aggregate(folder, entries, config):
    for name in ['metrics', 'per_class', 'geometry', 'geometry_matched', 'geometry_separation', 'tuning_candidates']:
        records = []
        for entry in entries:
            with (folder / 'epochs' / entry['dataset'] / f"E{entry['epoch']}" / f'{name}.csv').open() as stream:
                records.extend(csv.DictReader(stream))
        table(folder / f'{name}.csv', records)
    similarity, removals = [], []
    for short in DATASETS:
        selected = [e for e in entries if e['dataset'] == short]
        directions = [pair_directions(np.load(folder / 'epochs' / short / f"E{e['epoch']}" /
                       'cell_type_default.npz')['coef']) for e in selected]
        for i, a in enumerate(selected):
            for j, b in enumerate(selected):
                cosines = np.sum(directions[i] * directions[j], axis=1)
                similarity.append(dict(dataset=short, epoch_a=a['epoch'], epoch_b=b['epoch'],
                    cosine=float(cosines.mean()), minimum_pair_cosine=float(cosines.min())))
        cv = json.loads((folder / 'cohorts' / f'{short}_plan.json').read_text())['cv']
        for requested in config['removal_epochs']:
            epoch = selected[-1]['epoch'] if requested == 'last' else requested
            cache = np.load(folder / 'epochs' / short / f'E{epoch}' / 'cell_data.npz')
            destination = folder / 'removal' / short / f'E{epoch}'
            destination.mkdir(parents=True)
            with threadpool_limits(limits=1):
                rows = sequential_removal(cache['training'], cache['train_y'], cache['query'],
                                          cache['truth'], cache['animals'], destination,
                                          np.array(cv['folds']), config['inverse_penalties'],
                                          config['bootstrap_repeats'], config['removal_directions'])
            removals.extend(dict(dataset=short, epoch=epoch, **row) for row in rows)
            baseline = np.load(folder / 'epochs' / short / f'E{epoch}' / 'cell_type_tuned.npz')
            np.testing.assert_array_equal(baseline['prediction'], np.load(destination / 'removal_000_predictions.npz')['prediction'])
    table(folder / 'direction_similarity.csv', similarity)
    table(folder / 'direction_removal.csv', removals)


def run(config, config_path, workers, reuse_epochs_from=None):
    from .allen_vis_figures import render
    from scripts.validate_allen_vis_replication import validate
    store = ArtifactStore(config['store'])
    store.read('analyses', LABEL_ID, verify=True)
    entries = inventory(config)
    for short in DATASETS:
        available = {e['epoch'] for e in entries if e['dataset'] == short}
        requested = [max(available) if e == 'last' else e for e in config['removal_epochs']]
        if not requested or len(requested) != len(set(requested)) or not set(requested) <= available:
            raise ValueError(f'{short}: removal epochs must be distinct available checkpoints')
    reused = None
    if reuse_epochs_from:
        source_manifest = store.read('analyses', reuse_epochs_from, verify=True)
        source_recipe = source_manifest['recipe']
        original = json.loads(json.dumps(source_recipe['config']))
        requested = json.loads(json.dumps(config))
        for settings in [original, requested]:
            settings.pop('removal_directions', None)
            settings.pop('removal_epochs', None)
            settings['protocol'].pop('removal', None)
        if original != requested or source_recipe['entries'] != entries or source_recipe['labels'] != LABEL_ID:
            raise ValueError('Reusing epochs requires identical inputs and non-removal settings')
        reused = store.path('analyses', reuse_epochs_from)
    work = Path(config['work'])
    work.mkdir(parents=True, exist_ok=True)
    source_paths = [Path(__file__), Path(__file__).with_name('allen_vis_readouts.py'),
        Path(__file__).with_name('allen_vis_figures.py'), Path('scripts/replicate_allen_vis.py'),
        Path('scripts/compare_e10_visual_regions.py'), Path('scripts/decode_allen_inductive_logistic.py'),
        Path('scripts/tune_allen_logistic_thresholds.py'), Path('scripts/analyze_vb_information_retention.py'),
        Path('src/datasets/allen_vc_optotagging.py'), Path('src/artifacts/store.py'),
        Path('scripts/validate_allen_vis_replication.py')]
    recipe = dict(operation='allen_vis_research_log_replication_v1', config=config, entries=entries,
        labels=LABEL_ID, implementation=implementation_stamp(),
        source_hashes={str(p): file_digest(p) for p in source_paths})
    if reused is not None:
        recipe['reused_epochs_from'] = reuse_epochs_from
    identity = digest(recipe)
    folder = work / identity[:16]
    if folder.exists():
        if json.loads((folder / 'recipe.json').read_text()) != recipe:
            raise ValueError('Working recipe mismatch')
    else:
        folder.mkdir()
        write_json(folder / 'recipe.json', recipe)
        sources = folder / 'sources'
        for path in source_paths:
            target = sources / path.relative_to(Path.cwd()) if path.is_absolute() else sources / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        shutil.copy2(config_path, folder / 'config.json')
        for name, arguments in [('git_commit.txt', ['rev-parse', 'HEAD']), ('git_status.txt', ['status', '--short'])]:
            (folder / name).write_text(subprocess.check_output(['git', *arguments], text=True))
        validate_optimizer()
        with threadpool_limits(limits=1):
            validate_math()
        if reused is None:
            prepare(store, entries, folder, config['regions'])
        else:
            for name in ['epochs', 'cohorts']:
                shutil.copytree(reused / name, folder / name)
            shutil.copy2(reused / 'coverage.csv', folder / 'coverage.csv')
            print('Reusing verified checkpoint analyses from', reuse_epochs_from, flush=True)
    prepared = {s: json.loads((folder / 'cohorts' / f'{s}_plan.json').read_text()) for s in DATASETS}
    pending = [e for e in entries if not (folder / 'epochs' / e['dataset'] / f"E{e['epoch']}" / 'source.json').exists()]
    # Only incomplete epoch staging directories are replaced on resume.
    for e in pending:
        incomplete = folder / 'epochs' / e['dataset'] / f"E{e['epoch']}"
        if incomplete.exists():
            shutil.rmtree(incomplete)
    print('Study:', folder, 'pending checkpoints:', len(pending), flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        tasks = [pool.submit(epoch_analysis, (config, e, prepared[e['dataset']], str(folder))) for e in pending]
        for i, task in enumerate(as_completed(tasks), 1):
            short, epoch = task.result()
            print(f'Completed {i}/{len(tasks)}: {short} E{epoch}', flush=True)
    if (folder / 'removal').exists():
        shutil.rmtree(folder / 'removal')
    aggregate(folder, entries, config)
    render(folder)
    with threadpool_limits(limits=1):
        write_json(folder / 'independent_validation.json', validate(folder))
    write_json(folder / 'validation.json', dict(checkpoints=len(entries),
        finite_embeddings=True, fixed_neurons_and_windows=True, animal_disjoint_splits=True,
        regions=config['regions'], tuning_uses_pretraining_animals_only=True,
        E5_fixed_equals_refit_at_E5=True, removal_baseline_equals_checkpoint_tuned_readout=True,
        projection_orthogonal=True, variance_monotonic=True,
        threshold_optimizer=validate_optimizer()))
    parents = [dict(kind='collections', id=e['collection_id']) for e in entries]
    parents.append(dict(kind='analyses', id=LABEL_ID))
    if reused is not None:
        parents.append(dict(kind='analyses', id=reuse_epochs_from))
    with store.build('analyses', recipe, 'Six-region VB/VC replication with tuned direction removal', parents) as (stage, artifact_id):
        if stage is not None:
            shutil.copytree(folder, stage, dirs_exist_ok=True)
    output = store.path('analyses', artifact_id)
    store.read('analyses', artifact_id, verify=True)
    write_json(work / 'latest.json', dict(artifact_id=artifact_id, path=str(output)))
    print('VERIFIED RESULT', output, flush=True)
    return output
