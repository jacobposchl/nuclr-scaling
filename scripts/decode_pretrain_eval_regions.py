"""Four pretrain-only region readouts per encoder; fixed VB and IBL evaluation."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time

import numpy as np

from scripts.compare_e10_visual_regions import read_dataset
from src.artifacts.brain_region_decoding import beryl_gray_mapping
from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json

DATASETS = {'VB': 'allen_visual_behavior', 'VC': 'allen_visual_coding',
            'IBL': 'ibl_brain_wide_bench_2026'}
TRAINING = {'VB': ('VB',), 'VC': ('VC',), 'IBL': ('IBL',), 'Joint': ('VB', 'VC', 'IBL')}
VARIANTS = {'NuCLR-joint-pretrain537-42M': ('Joint 42M', 512),
            'NuCLR-VB-pretrain88-10M': ('VB-only 10.5M', 256),
            'NuCLR-IBL-pretrain391-10M': ('IBL-only 10.5M', 256)}
EPOCHS = (5, 10, 15, 20, 25, 30)
CONTROL = 'Firing-rate-only'


def write_csv(path, records):
    if not records:
        raise ValueError(f'No records for {path}')
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def make_plan(rows, mapping, min_neurons=50, min_animals=5):
    """Choose classes using training support only, after global leakage checks."""
    if not rows or len({r['unit_uid'] for r in rows}) != len(rows):
        raise ValueError('Missing or duplicate neurons')
    if {r['dataset_id'] for r in rows} != set(DATASETS.values()):
        raise ValueError('Expected all three datasets')
    if any(r['split'] not in ('pretrain', 'eval') or not r['subject_uid'] for r in rows):
        raise ValueError('Missing explicit partition or subject')
    train_subjects = {r['subject_uid'] for r in rows if r['split'] == 'pretrain'}
    eval_subjects = {r['subject_uid'] for r in rows if r['split'] == 'eval'}
    if train_subjects & eval_subjects:
        raise ValueError('Animal leakage across pretrain and eval, including across datasets')
    partition_by_session = defaultdict(set)
    for row in rows:
        partition_by_session[(row['dataset_id'], row['session_id'])].add(row['split'])
    if any(len(v) != 1 for v in partition_by_session.values()):
        raise ValueError('Session leakage across pretrain and eval')
    if any(r['dataset_id'] == DATASETS['VC'] and r['split'] == 'eval' for r in rows):
        raise ValueError('Unexpected VC eval partition')
    unknown = {r['brain_region'] for r in rows} - mapping.keys()
    if unknown:
        raise ValueError(f'Unknown atlas acronyms: {sorted(unknown)}')
    if any(not np.isfinite(r['firing_rate_hz']) or r['firing_rate_hz'] < 0 for r in rows):
        raise ValueError('Invalid firing rates')
    labels = [mapping[r['brain_region']] for r in rows]
    active = [i for i, r in enumerate(rows) if labels[i] is not None and r['firing_rate_hz'] > 0]
    cohorts, coverage = {}, []
    for name, datasets in TRAINING.items():
        ids = {DATASETS[d] for d in datasets}
        candidates = [i for i in active if rows[i]['split'] == 'pretrain' and rows[i]['dataset_id'] in ids]
        counts = Counter(labels[i] for i in candidates)
        animals = defaultdict(set)
        for i in candidates:
            animals[labels[i]].add(rows[i]['subject_uid'])
        classes = sorted(c for c in counts if counts[c] >= min_neurons and len(animals[c]) >= min_animals)
        if len(classes) < 2:
            raise ValueError(f'{name}: fewer than two supported training regions')
        selected = [i for i in candidates if labels[i] in classes]
        cohorts[name] = dict(indices=selected, classes=classes,
                             neurons=len(selected), animals=len({rows[i]['subject_uid'] for i in selected}))
        coverage.extend(dict(training_cohort=name, region=c, train_neurons=counts[c],
                             train_animals=len(animals[c]), supported=c in classes) for c in sorted(counts))
    targets, eval_coverage = {}, []
    for name in ('VB', 'IBL'):
        indices = [i for i in active if rows[i]['dataset_id'] == DATASETS[name] and rows[i]['split'] == 'eval']
        if not indices:
            raise ValueError(f'No eligible {name} eval neurons')
        targets[name] = dict(indices=indices, neurons=len(indices),
                             animals=len({rows[i]['subject_uid'] for i in indices}))
        counts = Counter(labels[i] for i in indices)
        for source, cohort in cohorts.items():
            if len(set(counts) & set(cohort['classes'])) < 2:
                raise ValueError(f'{source} to {name}: fewer than two evaluable regions')
            for c in sorted(counts):
                eval_coverage.append(dict(training_cohort=source, eval_dataset=name, region=c,
                    eval_neurons=counts[c], eval_animals=len({rows[i]['subject_uid'] for i in indices if labels[i] == c}),
                    supported=c in cohort['classes']))
    return dict(training=cohorts, targets=targets, coverage=coverage, eval_coverage=eval_coverage,
                labels=labels, min_neurons=min_neurons, min_animals=min_animals,
                train_animals=len(train_subjects), eval_animals=len(eval_subjects), animal_overlap=[])


def fit_decoder(features, labels, classes):
    """No eval data or labels enter the fitting interface."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    if set(labels) != set(classes) or len(classes) < 2:
        raise ValueError('Training labels do not match supported classes')
    if any(np.sum(labels == c) < 2 for c in classes) or not np.isfinite(features).all():
        raise ValueError('Insufficient training support or invalid features')
    model = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto',
                                       priors=np.full(len(classes), 1 / len(classes)))
    model.fit(np.asarray(features, dtype=np.float64), labels)
    np.testing.assert_array_equal(model.classes_, classes)
    return model


def bootstrap_draws(labels, animals, predictions, repeats=2000):
    """Same seeded animal draws for matched models; macro recall of present classes."""
    classes, y = np.unique(labels, return_inverse=True)
    subjects, g = np.unique(animals, return_inverse=True)
    totals = np.zeros((len(subjects), len(classes)))
    correct = np.zeros_like(totals)
    np.add.at(totals, (g, y), 1)
    np.add.at(correct, (g, y), (labels == predictions).astype(float))
    weights = np.random.default_rng(42).multinomial(len(subjects), np.full(len(subjects), 1 / len(subjects)), repeats)
    denominator = weights @ totals
    recall = np.divide(weights @ correct, denominator, out=np.full_like(denominator, np.nan), where=denominator > 0)
    return np.nanmean(recall, axis=1)


def score_decoder(model, x, rows, plan, source, target, destination, entry):
    from sklearn.metrics import confusion_matrix, f1_score
    destination.mkdir(parents=True)
    indices = np.array(plan['targets'][target]['indices'])
    truth = np.array([plan['labels'][i] for i in indices])
    animals = np.array([rows[i]['subject_uid'] for i in indices])
    unit_ids = np.array([rows[i]['unit_uid'] for i in indices])
    values = np.asarray(x[indices], dtype=np.float64)
    predicted = model.predict(values)
    supported = np.isin(truth, model.classes_)
    eval_classes = np.unique(truth[supported])
    all_classes = np.array(sorted(set(truth) | set(model.classes_)))
    per_region = []
    for c in np.unique(truth):
        selected = truth == c
        per_region.append(dict(region=c, supported=c in model.classes_, neurons=int(selected.sum()),
            animals=len(set(animals[selected])), recall=float(np.mean(predicted[selected] == c))))
    draws = bootstrap_draws(truth[supported], animals[supported], predicted[supported])
    low, high = map(float, np.quantile(draws, [.025, .975]))
    record = dict(model=entry['label'], encoder=entry['variant'], epoch=entry['epoch'],
        dimensions=x.shape[1], training_cohort=source, eval_dataset=target,
        train_neurons=plan['training'][source]['neurons'], train_animals=plan['training'][source]['animals'],
        train_regions=len(model.classes_), eval_regions=len(eval_classes),
        eval_neurons=int(supported.sum()), eval_animals=len(set(animals[supported])),
        all_gray_eval_neurons=len(truth), all_gray_eval_regions=len(set(truth)),
        eval_coverage_fraction=float(np.mean(supported)), unsupported_eval_neurons=int((~supported).sum()),
        balanced_accuracy=float(np.mean([r['recall'] for r in per_region if r['supported']])),
        macro_f1=float(f1_score(truth[supported], predicted[supported], labels=eval_classes, average='macro', zero_division=0)),
        all_gray_eval_balanced_accuracy=float(np.mean([r['recall'] for r in per_region])),
        bootstrap_low=low, bootstrap_high=high, chance=1 / len(model.classes_))
    np.savez_compressed(destination / 'predictions.npz', unit_uid=unit_ids, animal=animals, labels=truth,
        predictions=predicted, supported=supported, probabilities=model.predict_proba(values),
        probability_classes=model.classes_, confusion_classes=all_classes,
        confusion_counts=confusion_matrix(truth, predicted, labels=all_classes), bootstrap_draws=draws)
    write_csv(destination / 'region_recall.csv', per_region)
    write_json(destination / 'metrics.json', record)
    return record


def load_collection(store, entry, with_embeddings=True):
    manifest = store.read('collections', entry['collection_id'], verify=False)
    folder = store.path('collections', entry['collection_id'])
    # read_dataset verifies metadata and the index; check the HDF5 file bytes too.
    if with_embeddings:
        index = json.loads((folder / 'index.json').read_text())
        for session in index['sessions']:
            relative = session['shard'] + '/embeddings.h5'
            if file_digest(folder / relative) != manifest['files'][relative]:
                raise ValueError(f'Embedding checksum mismatch: {relative}')
    rows, arrays, pooling, payloads = [], [], {}, {}
    for short, dataset in DATASETS.items():
        metadata, x, bounds, consumed = read_dataset(store, dict(entry, recipe=manifest['recipe']), dataset,
                                                    with_embeddings=with_embeddings)
        rows.extend(metadata)
        if x is not None:
            arrays.append(x)
        pooling[short], payloads[short] = bounds, consumed
    return rows, np.concatenate(arrays) if arrays else None, pooling, payloads


def fit_and_evaluate(x, rows, plan, output, entry, work=None):
    records = []
    for source, cohort in plan['training'].items():
        indices = np.array(cohort['indices'])
        y = np.array([plan['labels'][i] for i in indices])
        model = fit_decoder(x[indices], y, cohort['classes'])
        folder = Path(output) / entry['label'] / source
        folder.mkdir(parents=True)
        np.savez_compressed(folder / 'decoder.npz', classes=model.classes_, coef=model.coef_,
            intercept=model.intercept_, class_means=model.means_, priors=model.priors_)
        for target in ('VB', 'IBL'):
            records.append(score_decoder(model, x, rows, plan, source, target, folder / target, entry))
        if work:
            write_json(Path(work) / (entry['label'] + '.json'), dict(state='fitting',
                completed_training_cohorts=len(records)//2, total_training_cohorts=4))
        print(f'DECODER_COMPLETE {entry["label"]} train={source}', flush=True)
    return records


def evaluate(task):
    root, entry, reference, plan_path, output, work = task
    rows, x, pooling, payloads = load_collection(ArtifactStore(root), entry)
    if dict(rows=digest(rows), pooling=digest(pooling)) != reference:
        raise ValueError('Checkpoints differ in neuron metadata, partitions, or averaging windows')
    if x.shape != (len(rows), entry['dimension']):
        raise ValueError('Unexpected embedding dimensions')
    plan = json.loads(Path(plan_path).read_text())
    records = fit_and_evaluate(x, rows, plan, output, entry, work)
    write_json(Path(output) / entry['label'] / 'provenance.json',
               dict(collection_id=entry['collection_id'], consumed_payloads=payloads, reference=reference))
    write_json(Path(work) / (entry['label'] + '.json'), dict(state='completed', decoder_fits=4, evaluations=8))
    return records


def summarize(stage, entries, records):
    comparisons = []
    for source in TRAINING:
        for target in ('VB', 'IBL'):
            baseline_path = stage / CONTROL / source / target / 'predictions.npz'
            with np.load(baseline_path, allow_pickle=False) as baseline:
                for entry in entries:
                    with np.load(stage / entry['label'] / source / target / 'predictions.npz', allow_pickle=False) as candidate:
                        for field in ('unit_uid', 'animal', 'labels', 'supported', 'probability_classes'):
                            np.testing.assert_array_equal(candidate[field], baseline[field])
                        low, high = np.quantile(candidate['bootstrap_draws'] - baseline['bootstrap_draws'], [.025, .975])
                    score = next(r for r in records if r['model'] == entry['label'] and r['training_cohort'] == source and r['eval_dataset'] == target)
                    rate = next(r for r in records if r['model'] == CONTROL and r['training_cohort'] == source and r['eval_dataset'] == target)
                    comparisons.append(dict(model=entry['label'], training_cohort=source, eval_dataset=target,
                        baseline=CONTROL, balanced_accuracy_difference=score['balanced_accuracy']-rate['balanced_accuracy'],
                        bootstrap_low=float(low), bootstrap_high=float(high)))
    write_csv(stage / 'metrics.csv', records)
    write_csv(stage / 'paired_vs_rate.csv', comparisons)


def render(stage, records):
    import matplotlib.pyplot as plt
    for target in ('VB', 'IBL'):
        fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey=True)
        for ax, source in zip(axes.flat, TRAINING):
            selected = [r for r in records if r['training_cohort'] == source and r['eval_dataset'] == target]
            for (variant, _), color in zip(VARIANTS.values(), ('#2878b5', '#d88b25', '#7b5ca5')):
                points = sorted([r for r in selected if r['encoder'] == variant], key=lambda r:r['epoch'])
                ax.plot([r['epoch'] for r in points], [100*r['balanced_accuracy'] for r in points], '-o', color=color, label=variant)
                ax.fill_between([r['epoch'] for r in points], [100*r['bootstrap_low'] for r in points],
                                [100*r['bootstrap_high'] for r in points], color=color, alpha=.12)
            rate = next(r for r in selected if r['model'] == CONTROL)
            ax.axhline(100*rate['balanced_accuracy'], color='#555555', linestyle=':', label='Firing rate only')
            ax.axhline(100*rate['chance'], color='#999999', linestyle='--', label='Uniform chance')
            ax.set(title=f"Train: {source} ({rate['train_regions']} classes) → {target} eval ({rate['eval_regions']} classes)\n"
                         f"{rate['eval_neurons']:,} neurons / {rate['eval_animals']} animals; {100*rate['eval_coverage_fraction']:.1f}% coverage",
                   xlabel='Encoder pretraining epoch', ylabel='Balanced accuracy (%)', xticks=EPOCHS, ylim=(0, 100))
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='y', alpha=.2)
        axes[0, 0].legend(fontsize=9, loc='best')
        fig.suptitle(f'Brain-region decoding on held-out {target} eval animals', fontsize=15)
        fig.text(.5, .015, 'Regions chosen from training data only (≥50 neurons, ≥5 animals). Region sets differ across panels.\n'
                 'Shading: 95% eval-animal bootstrap intervals; fixed encoders and decoders. No eval tuning.',
                 ha='center', fontsize=10)
        fig.tight_layout(rect=(0, .065, 1, .95))
        for suffix in ('png', 'pdf', 'svg'):
            fig.savefig(stage / f'brain_region_{target.lower()}_eval.{suffix}', dpi=180)
        plt.close(fig)


def run(args):
    started = time.monotonic()
    store = ArtifactStore(args.store)
    entries = json.loads(args.collections.read_text())
    keys = []
    for entry in entries:
        prefix, epoch = entry['label'].rsplit('-E', 1)
        if prefix not in VARIANTS or int(epoch) != entry['epoch']:
            raise ValueError('Unexpected checkpoint')
        entry['variant'], entry['dimension'] = VARIANTS[prefix]
        keys.append((prefix, entry['epoch']))
    if len(keys) != 18 or set(keys) != {(v, e) for v in VARIANTS for e in EPOCHS}:
        raise ValueError('Expected exactly 18 distinct checkpoints')
    rows, _, pooling, _ = load_collection(store, entries[0], with_embeddings=False)
    reference = dict(rows=digest(rows), pooling=digest(pooling))
    atlas_hashes = {name:file_digest(args.atlas / name) for name in ('beryl.npy', 'allen_structure_tree.csv')}
    plan = make_plan(rows, beryl_gray_mapping(args.atlas), args.min_neurons, args.min_animals)
    plan_path = args.work / 'plan.json'
    write_json(plan_path, plan)
    write_json(args.work / 'preflight.json', dict(reference=reference,
        training={k:{f:v[f] for f in ('classes','neurons','animals')} for k,v in plan['training'].items()},
        targets={k:{f:v[f] for f in ('neurons','animals')} for k,v in plan['targets'].items()},
        coverage=plan['eval_coverage'], animal_overlap=[], checkpoint_count=18,
        decoder_fits=72, eval_results=144, control_fits=4))
    if args.preflight_only:
        print(json.dumps(dict(state='preflight_passed', training={k:len(v['classes']) for k,v in plan['training'].items()})), flush=True)
        return
    recipe = dict(operation='pretrain_eval_region_decoding_v1', models=entries, reference=reference,
        plan_sha256=digest(plan), atlas_files=atlas_hashes,
        region_definition='Beryl gray matter; exclude root and grey; positive-rate neurons',
        selection=f'Training-only support: >= {args.min_neurons} neurons and >= {args.min_animals} animals per region, separately per training cohort',
        protocol='Fit on explicit pretrain partitions only; VB, VC, IBL and pooled Joint; test separately on fixed VB and IBL eval partitions',
        decoder='LDA lsqr, automatic covariance shrinkage, equal class priors, no tuning',
        metric='Primary: macro recall on eval regions supported by training; also report full gray-matter eval macro recall including unsupported regions',
        pooling='Joint concatenates neurons within the same encoder checkpoint; no dataset balancing beyond equal region priors',
        uncertainty='2000 paired eval-animal bootstrap draws, seed42; macro recall over classes present in each draw; fixed fitted encoders/decoders',
        runner_sha256=file_digest(__file__), reader_sha256=file_digest(Path(__file__).with_name('compare_e10_visual_regions.py')),
        implementation=implementation_stamp())
    status = dict(state='fitting', completed_checkpoints=0, total_checkpoints=18, slurm_job_id=os.environ.get('SLURM_JOB_ID'))
    write_json(args.work / 'status.json', status)
    with store.build('analyses', recipe, 'Four pretrain region decoders, separate VB and IBL eval, all 18 checkpoints',
                     [dict(kind='collections', id=e['collection_id']) for e in entries]) as (stage, aid):
        if stage is not None:
            status.update(analysis_id=aid, staging_path=str(stage))
            write_json(args.work / 'status.json', status)
            shutil.copyfile(__file__, stage / 'runner.py')
            write_json(stage / 'plan.json', plan)
            write_csv(stage / 'training_region_coverage.csv', plan['coverage'])
            write_csv(stage / 'eval_region_coverage.csv', plan['eval_coverage'])
            write_csv(stage / 'cohort.csv', [dict(index=i, unit_uid=r['unit_uid'], dataset=r['dataset_id'],
                session=r['session_id'], animal=r['subject_uid'], split=r['split'], source_region=r['brain_region'],
                beryl_region=plan['labels'][i], firing_rate_hz=r['firing_rate_hz']) for i,r in enumerate(rows)])
            rate = np.array([[r['firing_rate_hz']] for r in rows])
            records = fit_and_evaluate(rate, rows, plan, stage,
                                       dict(label=CONTROL, variant=CONTROL, epoch=0))
            tasks = [(str(store.root), entry, reference, str(plan_path), str(stage), str(args.work)) for entry in entries]
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
                futures = [pool.submit(evaluate, task) for task in tasks]
                for future in as_completed(futures):
                    records.extend(future.result())
                    status['completed_checkpoints'] += 1
                    status['elapsed_seconds'] = time.monotonic()-started
                    write_json(args.work / 'status.json', status)
                    print(f"CHECKPOINTS {status['completed_checkpoints']}/18", flush=True)
            status['state'] = 'summarizing'
            write_json(args.work / 'status.json', status)
            records.sort(key=lambda r:(r['eval_dataset'], r['training_cohort'], r['encoder'], r['epoch']))
            summarize(stage, entries, records)
            render(stage, records)
            if atlas_hashes != {name:file_digest(args.atlas / name) for name in atlas_hashes}:
                raise ValueError('Atlas changed during analysis')
            write_json(stage / 'index.json', dict(metrics='metrics.csv', paired_vs_rate='paired_vs_rate.csv',
                plots=[f'brain_region_{target}_eval.{ext}' for target in ('vb','ibl') for ext in ('png','pdf','svg')],
                checkpoint_count=18, decoder_fits=72, evaluations=144, control_fits=4, animal_overlap=[],
                caveats=['Region sets and eval coverage differ by decoder training cohort; compare encoders within each panel.',
                    'Joint encoder is 42M; single-dataset encoders are 10.5M.',
                    'Joint decoder pools neurons without equalizing dataset sizes within each region.',
                    'Zero-rate and non-gray-matter neurons are excluded; all-gray-eval scores include unsupported labels at zero recall.',
                    'No test-based tuning or epoch selection. Bootstrap conditions on fixed encoders and decoders.']))
    result = dict(state='completed', analysis_id=aid, path=str(store.path('analyses', aid)),
                  completed_checkpoints=18, decoder_fits=72, evaluations=144, elapsed_seconds=time.monotonic()-started)
    write_json(args.work / 'completed.json', result)
    write_json(args.work / 'status.json', result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--collections', type=Path, required=True)
    parser.add_argument('--atlas', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--min-neurons', type=int, default=50)
    parser.add_argument('--min-animals', type=int, default=5)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        parser.error('Run inside the explicitly authorized existing CPU allocation')
    if args.workers < 1 or args.workers > int(os.environ.get('SLURM_CPUS_PER_TASK', '1')):
        parser.error('Worker count exceeds allocated CPUs')
    if args.min_neurons < 2 or args.min_animals < 1:
        parser.error('Invalid region support threshold')
    args.work.mkdir(parents=True, exist_ok=True)
    try:
        run(args)
    except Exception as error:
        write_json(args.work / 'status.json', dict(state='failed', error=f'{type(error).__name__}: {error}'))
        raise


if __name__ == '__main__':
    main()
