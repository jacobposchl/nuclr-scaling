"""Directional cloud geometry and transport of an E5 tuned readout."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
import multiprocessing as mp
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from scripts.tune_allen_logistic_thresholds import tune_offsets
from .allen_vis_readouts import evaluate, head, logistic, logits
from .allen_vis_replication import table
from .store import ArtifactStore, file_digest, implementation_stamp, write_json


TABLES = ['metrics', 'per_class', 'paired_effects', 'directional_geometry',
          'variance', 'alignment', 'projection_samples', 'projection_thresholds']


def class_parameters(readout):
    weights, intercepts = readout['coef'], readout['intercept']
    if len(readout['classes']) == 2:
        weights = np.vstack((np.zeros_like(weights), weights))
        intercepts = np.r_[0., intercepts]
    return weights, intercepts


def contrast_basis(readout):
    weights, _ = class_parameters(readout)
    _, singular, vectors = np.linalg.svd(weights - weights.mean(0), full_matrices=False)
    if singular[0] <= 0:
        raise ValueError('A zero readout has no contrast subspace')
    rank = int(np.sum(singular > singular[0] * 1e-10))
    if rank > len(weights) - 1:
        raise ValueError('Unexpected decoder contrast rank')
    return vectors[:rank].T


def variance_components(x, basis):
    centered = x - x.mean(0)
    projected = centered @ basis
    total = float(np.square(centered).sum() / len(x))
    parallel = float(np.square(projected).sum() / len(x))
    perpendicular = float(np.square(centered - projected @ basis.T).sum() / len(x))
    np.testing.assert_allclose(total, parallel + perpendicular, atol=1e-10, rtol=1e-10)
    return dict(total_variance=total, parallel_variance=parallel,
                perpendicular_variance=perpendicular, parallel_fraction=parallel / total,
                rank=basis.shape[1])


def projected_geometry(x, y, a, b, direction, origin):
    values_a = (x[y == a] - origin) @ direction
    values_b = (x[y == b] - origin) @ direction
    mean_a, mean_b = float(values_a.mean()), float(values_b.mean())
    var_a, var_b = float(values_a.var()), float(values_b.var())
    sd = np.sqrt(.5 * (var_a + var_b))
    return dict(mean_a=mean_a, mean_b=mean_b, gap=mean_b - mean_a,
                variance_a=var_a, variance_b=var_b, pooled_sd=sd,
                standardized_gap=(mean_b - mean_a) / sd)


def prepare_anchor(source, folder, dataset):
    root = source / 'epochs' / dataset / 'E5'
    data = dict(np.load(root / 'cell_data.npz'))
    saved = dict(np.load(root / 'cell_type_tuned.npz'))
    oof = dict(np.load(root / 'tuning_oof.npz'))
    folds = pd.read_csv(source / 'cohorts' / f'{dataset}_tuning_folds.csv')
    neurons = pd.read_csv(source / 'cohorts' / 'neurons.csv')
    training = neurons.query('dataset == @dataset and task == "cell_type" and split == "pretrain"')
    for name, values in [('unit_uid', training.unit_uid), ('label', data['train_y'])]:
        np.testing.assert_array_equal(folds[name], values)
    np.testing.assert_array_equal(folds.fold, oof['folds'])
    if folds.groupby('animal').fold.nunique().max() != 1 or (folds.fold < 0).any():
        raise ValueError('Invalid animal-held-out folds')
    if set(folds.animal) & set(data['animals']):
        raise ValueError('Evaluation animals entered training')
    candidates = pd.read_csv(root / 'tuning_candidates.csv')
    selected = int(oof['selected'])
    penalty = float(candidates.iloc[selected].C)
    fold_heads = []
    for fold in sorted(folds.fold.unique()):
        train, valid = folds.fold.to_numpy() != fold, folds.fold.to_numpy() == fold
        model = head(logistic(data['training'][train], data['train_y'][train], penalty))
        np.testing.assert_array_equal(model['classes'], saved['classes'])
        np.testing.assert_allclose(logits(data['training'][valid], model),
                                   oof['logits'][selected, valid], atol=1e-9, rtol=1e-9)
        fold_heads.append(model)
    np.savez_compressed(folder / f'{dataset}_anchor.npz',
        **{k: saved[k] for k in ['coef', 'intercept', 'classes', 'offsets']},
        selected_C=penalty, folds=folds.fold.to_numpy(), animals=folds.animal.to_numpy(dtype=str),
        unit_uid=folds.unit_uid.to_numpy(dtype=str), train_y=data['train_y'],
        origin=data['training'].mean(0),
        fold_coef=np.array([h['coef'] for h in fold_heads]),
        fold_intercept=np.array([h['intercept'] for h in fold_heads]))


def transport_scores(training, anchor):
    """Apply fold-specific E5 heads to the same animals at a later epoch."""
    scores = np.full((len(training), len(anchor['classes'])), np.nan)
    for index, fold in enumerate(np.unique(anchor['folds'])):
        valid = anchor['folds'] == fold
        readout = dict(coef=anchor['fold_coef'][index], intercept=anchor['fold_intercept'][index],
                       classes=anchor['classes'])
        scores[valid] = logits(training[valid], readout)
    if not np.isfinite(scores).all():
        raise ValueError('Incomplete frozen-head OOF scores')
    return scores


def analyze_epoch(source, destination, entry, selected_epochs, repeats):
    source, destination = Path(source), Path(destination)
    dataset, epoch = entry['dataset'], entry['epoch']
    root = source / 'epochs' / dataset / f'E{epoch}'
    output = destination / 'epochs' / dataset / f'E{epoch}'
    output.mkdir(parents=True)
    data = dict(np.load(root / 'cell_data.npz'))
    current = dict(np.load(root / 'cell_type_tuned.npz'))
    oof = dict(np.load(root / 'tuning_oof.npz'))
    anchor = dict(np.load(destination / f'{dataset}_anchor.npz'))
    baseline = dict(np.load(source / 'epochs' / dataset / 'E5' / 'cell_data.npz'))
    classes, origin = anchor['classes'], anchor['origin']
    for name in ['truth', 'animals', 'unit_uid', 'train_y']:
        np.testing.assert_array_equal(data[name], baseline[name])
    np.testing.assert_array_equal(anchor['train_y'], data['train_y'])
    np.testing.assert_array_equal(current['classes'], classes)
    np.testing.assert_array_equal(oof['folds'], anchor['folds'])
    key = dict(dataset=dataset, epoch=epoch)
    tables = {name: [] for name in TABLES}
    with threadpool_limits(limits=1):
        frozen_oof = transport_scores(data['training'], anchor)
        retuned_offsets, _, _ = tune_offsets(frozen_oof, np.searchsorted(classes, data['train_y']),
                                            list(range(len(classes))))
        variants = dict(frozen=(anchor, anchor['offsets'], frozen_oof),
                        recalibrated=(anchor, retuned_offsets, frozen_oof),
                        refitted=(current, current['offsets'], oof['logits'][int(oof['selected'])]))
        if epoch == 5:
            np.testing.assert_allclose(retuned_offsets, anchor['offsets'], atol=1e-10)
        bootstraps, accuracies = {}, {}
        saved_arrays = dict(classes=classes, truth=data['truth'], animals=data['animals'],
                            unit_uid=data['unit_uid'], recalibrated_offsets=retuned_offsets,
                            transported_oof=frozen_oof)
        for method, (readout, offsets, tuning_scores) in variants.items():
            scores = logits(data['query'], readout) + offsets
            predicted = classes[scores.argmax(1)]
            stats, per_class, _, draws = evaluate(data['truth'], predicted, data['animals'], classes, repeats)
            if method == 'refitted' or epoch == 5:
                np.testing.assert_array_equal(predicted, current['prediction'])
            np.testing.assert_allclose(stats['balanced_accuracy'], balanced_accuracy_score(data['truth'], predicted))
            # The pooled labels select offsets/C: this is a tuning diagnostic, not a test estimate.
            selection_score = balanced_accuracy_score(data['train_y'], classes[(tuning_scores + offsets).argmax(1)])
            tables['metrics'].append(dict(**key, method=method, **stats,
                                          oof_selection_diagnostic=selection_score))
            tables['per_class'].extend(dict(**key, method=method, **row) for row in per_class)
            bootstraps[method], accuracies[method] = draws, stats['balanced_accuracy']
            saved_arrays[f'{method}_scores'] = scores
            saved_arrays[f'{method}_prediction'] = predicted
        for a, b in [('frozen', 'recalibrated'), ('recalibrated', 'refitted'), ('frozen', 'refitted')]:
            low, high = np.quantile(bootstraps[b] - bootstraps[a], [.025, .975])
            tables['paired_effects'].append(dict(**key, contrast=f'{b}_minus_{a}',
                delta_balanced_accuracy=accuracies[b] - accuracies[a], ci_low=low, ci_high=high))
        np.savez_compressed(output / 'readout_predictions.npz', **saved_arrays)

        weights_fixed, intercept_fixed = class_parameters(anchor)
        weights_current, intercept_current = class_parameters(current)
        means = {c: data['training'][data['train_y'] == c].mean(0) for c in classes}
        for i, j in combinations(range(len(classes)), 2):
            a, b = classes[i], classes[j]
            pair = f'{a}–{b}'
            vectors = dict(fixed=weights_fixed[j] - weights_fixed[i],
                           refitted=weights_current[j] - weights_current[i], centroid=means[b] - means[a])
            norms = {name: np.linalg.norm(vector) for name, vector in vectors.items()}
            if min(norms.values()) < 1e-14:
                raise ValueError('Undefined projection direction')
            directions = {name: vector / norms[name] for name, vector in vectors.items()}
            tables['alignment'].append(dict(**key, pair=pair,
                fixed_refitted_cosine=directions['fixed'] @ directions['refitted'],
                fixed_centroid_cosine=directions['fixed'] @ directions['centroid'],
                refitted_centroid_cosine=directions['refitted'] @ directions['centroid']))
            boundaries = dict(
                fixed=-(intercept_fixed[j] - intercept_fixed[i] + anchor['offsets'][j] - anchor['offsets'][i]) / norms['fixed'],
                recalibrated=-(intercept_fixed[j] - intercept_fixed[i] + retuned_offsets[j] - retuned_offsets[i]) / norms['fixed'],
                refitted=-(intercept_current[j] - intercept_current[i] + current['offsets'][j] - current['offsets'][i]) / norms['refitted'])
            for split, x, y, animals, uids in [
                ('pretrain', data['training'], data['train_y'], anchor['animals'], anchor['unit_uid']),
                ('eval', data['query'], data['truth'], data['animals'], data['unit_uid'])]:
                for name, direction in directions.items():
                    fields = dict(**key, split=split, pair=pair, axis=name)
                    tables['directional_geometry'].append(dict(**fields,
                        **projected_geometry(x, y, a, b, direction, origin)))
                    for c in [a, b]:
                        tables['variance'].append(dict(**fields, cell_type=c,
                            **variance_components(x[y == c], direction[:, None])))
                    if epoch in selected_epochs and name != 'centroid':
                        mask = np.isin(y, [a, b])
                        projections = (x[mask] - origin) @ direction
                        tables['projection_samples'].extend(dict(**fields, cell_type=c, animal=animal,
                            unit_uid=uid, projection=value) for c, animal, uid, value in
                            zip(y[mask], animals[mask], uids[mask], projections))
                        boundary = boundaries[name] - origin @ direction
                        tables['projection_thresholds'].append(dict(**fields, threshold=boundary,
                            recalibrated_threshold=boundaries['recalibrated'] - origin @ direction if name == 'fixed' else np.nan))
                        # Raw score difference and geometric threshold must encode exactly the same boundary.
                        readout = anchor if name == 'fixed' else current
                        margins = logits(x[mask], readout) + readout['offsets']
                        np.testing.assert_allclose((projections - boundary) * norms[name],
                                                   margins[:, j] - margins[:, i], atol=1e-9)
        for split, x, y in [('pretrain', data['training'], data['train_y']), ('eval', data['query'], data['truth'])]:
            for name, readout in [('fixed', anchor), ('refitted', current)]:
                basis = contrast_basis(readout)
                for c in classes:
                    tables['variance'].append(dict(**key, split=split, pair='all', axis=name, cell_type=c,
                                                  **variance_components(x[y == c], basis)))
    for name, rows in tables.items():
        if rows:
            table(output / f'{name}.csv', rows)
    return dataset, epoch


def validate(folder, source, entries):
    metrics = pd.read_csv(folder / 'metrics.csv')
    previous = pd.read_csv(source / 'metrics.csv').query('task == "cell_type" and method == "tuned"')
    merged = metrics.query('method == "refitted"').merge(previous, on=['dataset', 'epoch'], validate='one_to_one')
    if len(merged) != len(entries) or len(metrics) != 3 * len(entries):
        raise ValueError('Incomplete readout results')
    for metric in ['balanced_accuracy', 'macro_f1']:
        np.testing.assert_allclose(merged[metric + '_x'], merged[metric + '_y'], atol=1e-12)
    variance = pd.read_csv(folder / 'variance.csv')
    np.testing.assert_allclose(variance.total_variance, variance.parallel_variance + variance.perpendicular_variance)
    if not variance.parallel_fraction.between(-1e-12, 1 + 1e-12).all():
        raise ValueError('Invalid retained variance fraction')
    geometry = pd.read_csv(folder / 'directional_geometry.csv')
    if not np.isfinite(geometry[['gap', 'pooled_sd', 'standardized_gap']]).all().all():
        raise ValueError('Nonfinite projected geometry')
    np.testing.assert_allclose(geometry.standardized_gap, geometry.gap / geometry.pooled_sd)
    for dataset in ['VB', 'VC']:
        e5 = geometry.query('dataset == @dataset and epoch == 5')
        fixed, refitted = (e5.query('axis == @name').sort_values(['split', 'pair']) for name in ['fixed', 'refitted'])
        np.testing.assert_allclose(fixed.standardized_gap, refitted.standardized_gap)
    return dict(checkpoints=len(entries), heldout_readouts=len(metrics),
        original_tuned_results_reproduced=True, E5_frozen_recalibrated_refitted_identical=True,
        E5_fold_heads_reproduce_original_oof=True, eval_animals_excluded_from_all_fitting=True,
        variance_decomposition_verified=True, thresholds_match_pairwise_scores=True,
        intervals='Paired class-stratified animal bootstrap, conditional on fitted readouts',
        pretrain_scope='Geometry is descriptive. OOF selection diagnostics are not unbiased test performance.')


def run(store_path, source_id, workers):
    store = ArtifactStore(store_path)
    original = store.read('analyses', source_id, verify=True)['recipe']
    source = store.path('analyses', source_id)
    entries = original['entries']
    selected = {dataset: [5, 30, max(e['epoch'] for e in entries if e['dataset'] == dataset)]
                for dataset in ['VB', 'VC']}
    paths = [Path(__file__), Path('src/artifacts/allen_vis_directional_figures.py'),
             Path('scripts/analyze_allen_vis_directional_geometry.py'),
             Path('src/artifacts/allen_vis_readouts.py'), Path('scripts/tune_allen_logistic_thresholds.py')]
    recipe = dict(operation='allen_vis_directional_geometry_v1', source=source_id,
        regions=original['config']['regions'], distribution_epochs=selected,
        bootstrap_repeats=original['config']['bootstrap_repeats'],
        cohort='Same tagged six-region neurons at every epoch; raw 256-D embeddings; no untagged class',
        anchor='E5 tuned logistic head, including coefficients, intercepts and class offsets',
        recalibration='Keep E5 C, coefficients and intercepts; select fresh offsets on fold-specific E5 heads applied to current-epoch held-out pretrain animals',
        refitting='Exactly reuse the original jointly C/offset-tuned current-epoch head',
        selection='Same pretrain animal folds; no eval features or labels used to fit axes or offsets',
        oof_scope='OOF predictions exclude each animal from coefficient fitting; pooled labels select C/offsets. These are selection diagnostics, not unbiased test estimates; no pretrain accuracy figure.',
        geometry='Signed gap / equal-class pooled projected population SD. Unit axes exclude intercepts; full pretrain heads and centroids determine axes. Pretrain geometry is training-selected; eval is untouched.',
        variance='Per-class population variance along each unit axis and perpendicular; also full decoder contrast span, rank at most classes minus one',
        coordinates='Subtract the same E5 pretrain grand mean at all epochs; threshold coordinates transform identically. No per-epoch recentering or alignment.',
        distributions='One point per neuron, separate labeled animal lanes; pairwise thresholds for multiclass do not include third-class competition',
        source_hashes={str(p): file_digest(p) for p in paths}, implementation=implementation_stamp())
    with store.build('analyses', recipe, 'Directional cloud geometry and tuned E5 readout transport',
                     [dict(kind='analyses', id=source_id)]) as (folder, identity):
        if folder is not None:
            write_json(folder / 'recipe.json', recipe)
            for path in paths:
                relative = path.relative_to(Path.cwd()) if path.is_absolute() else path
                target = folder / 'sources' / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
            with threadpool_limits(limits=1):
                for dataset in ['VB', 'VC']:
                    prepare_anchor(source, folder, dataset)
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
                tasks = [pool.submit(analyze_epoch, str(source), str(folder), e, selected[e['dataset']],
                                     recipe['bootstrap_repeats']) for e in entries]
                for i, task in enumerate(as_completed(tasks), 1):
                    dataset, epoch = task.result()
                    if i % 10 == 0 or i == len(tasks):
                        print(f'Analyzed {i}/{len(tasks)} checkpoints; latest {dataset} E{epoch}', flush=True)
            for name in TABLES:
                frames = [pd.read_csv(path) for path in sorted((folder / 'epochs').glob(f'*/*/{name}.csv'))]
                pd.concat(frames, ignore_index=True).sort_values(['dataset', 'epoch']).to_csv(folder / f'{name}.csv', index=False)
            write_json(folder / 'validation.json', validate(folder, source, entries))
            from .allen_vis_directional_figures import render
            render(folder)
    store.read('analyses', identity, verify=True)
    output = store.path('analyses', identity)
    work = store.root / '.working' / 'allen-vis-directional-geometry'
    work.mkdir(exist_ok=True)
    write_json(work / 'latest.json', dict(artifact_id=identity, path=str(output)))
    return output
