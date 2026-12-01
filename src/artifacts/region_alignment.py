"""Cross-dataset regional specificity and matching with paired animal bootstraps."""

import csv
import itertools
import json

import numpy as np

from .collections import load_unit_means
from .rate_variant_comparison import matched_order
from .rd_comparison import DATASETS
from .store import implementation_stamp, write_json


MODEL_ORDER = ['Local NuCLR E10', 'Local NuCLR-RD E10',
               'Transferred NuCLR E30', 'Transferred NuCLR-RD E29']
DATASET_PAIRS = list(itertools.combinations(range(3), 2))
PAIR_LABELS = ['VB–VC', 'VB–IBL', 'VC–IBL']
METRICS = ['same_region_cosine', 'different_region_cosine', 'advantage', 'matching_accuracy']


def cross_dataset_scores(similarity):
    """Equal area weights, averaging both query directions; ties receive fractional credit."""
    similarity = np.asarray(similarity, dtype=np.float64)
    size = similarity.shape[-1]
    if similarity.shape[-2] != size or size < 2 or not np.isfinite(similarity).all():
        raise ValueError('Expected finite square cross-dataset cosine matrices')
    same = np.diagonal(similarity, axis1=-2, axis2=-1)
    row_other = (similarity.sum(axis=-1) - same) / (size - 1)
    column_other = (similarity.sum(axis=-2) - same) / (size - 1)
    row_ties = np.isclose(similarity, similarity.max(axis=-1, keepdims=True), rtol=0, atol=1e-12)
    column_ties = np.isclose(similarity, similarity.max(axis=-2, keepdims=True), rtol=0, atol=1e-12)
    row_credit = np.diagonal(row_ties, axis1=-2, axis2=-1) / row_ties.sum(axis=-1)
    column_credit = np.diagonal(column_ties, axis1=-2, axis2=-1) / column_ties.sum(axis=-2)
    return dict(same_region_cosine=same.mean(axis=-1),
        different_region_cosine=((row_other + column_other) / 2).mean(axis=-1),
        advantage=(same - (row_other + column_other) / 2).mean(axis=-1),
        matching_accuracy=((row_credit + column_credit) / 2).mean(axis=-1))


def animal_area_statistics(x, subjects, regions, areas):
    """Retain neuron sums/counts so whole-animal resampling preserves regional dependence."""
    animals, animal_indices = np.unique(subjects, return_inverse=True)
    area_indices = np.array([areas.index(region) for region in regions])
    counts = np.zeros((len(animals), len(areas)), dtype=np.int64)
    sums = np.zeros((*counts.shape, x.shape[1]), dtype=np.float64)
    np.add.at(counts, (animal_indices, area_indices), 1)
    np.add.at(sums, (animal_indices, area_indices), x)
    if np.any(counts.sum(axis=0) == 0):
        raise ValueError('Every dataset must contain every area')
    return animals, counts, sums


def draw_animal_weights(counts, repeats, rng):
    """Ordinary animal bootstrap conditional on retaining all compared areas."""
    accepted, remaining, rejected = [], repeats, 0
    while remaining:
        weights = rng.multinomial(len(counts), np.full(len(counts), 1 / len(counts)), remaining)
        valid = np.all(weights @ counts > 0, axis=1)
        accepted.append(weights[valid])
        rejected += int((~valid).sum())
        remaining -= int(valid.sum())
        if rejected > 10 * repeats:
            raise ValueError('Too many bootstrap draws lack an area; need more animal support')
    return np.concatenate(accepted), rejected


def scores_from_centroids(centroids):
    norms = np.linalg.norm(centroids, axis=-1, keepdims=True)
    if np.any(norms == 0) or not np.isfinite(centroids).all():
        raise ValueError('Need finite, nonzero regional centroids')
    normalized = centroids / norms
    scores = {metric: [] for metric in METRICS}
    for a, b in DATASET_PAIRS:
        cross = np.einsum('...id,...jd->...ij', normalized[..., a, :, :], normalized[..., b, :, :])
        values = cross_dataset_scores(np.clip(cross, -1., 1.))
        for metric in METRICS:
            scores[metric].append(values[metric])
    return {metric: np.stack(values, axis=-1) for metric, values in scores.items()}


def plot_alignment(folder, summary):
    import matplotlib.pyplot as plt

    colors = ['#386cb0', '#df8b34', '#1b9e77']
    specifications = [('advantage', 'Same-region cosine advantage', 'region_alignment_advantage.png'),
                      ('matching_accuracy', 'Closest-region matching accuracy (%)', 'region_matching_accuracy.png')]
    for metric, label, filename in specifications:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), layout='constrained', sharey=True)
        scale = 100 if metric == 'matching_accuracy' else 1
        for panel, names in enumerate([MODEL_ORDER[:2], MODEL_ORDER[2:]]):
            ax = axes[panel]
            for j, (pair, color) in enumerate(zip(PAIR_LABELS, colors)):
                rows = [next(r for r in summary if r['model'] == name and r['pair'] == pair and r['metric'] == metric)
                        for name in names]
                positions = np.arange(2) + (j - 1) * .055
                values = np.array([r['value'] for r in rows]) * scale
                ax.plot(positions, values, 'o-', color=color, label=pair, linewidth=2, markersize=6)
                ax.vlines(positions, [r['bootstrap_low'] * scale for r in rows],
                          [r['bootstrap_high'] * scale for r in rows], color=color, linewidth=1.2, alpha=.8)
            ax.axhline(20 if metric == 'matching_accuracy' else 0, linestyle='--', color='#808080', linewidth=1)
            ax.set(title='Local E10' if panel == 0 else 'Transferred E30 / E29', xlim=(-.25, 1.25),
                   xticks=[0, 1], xticklabels=[name.removeprefix('Local ').removeprefix('Transferred ') for name in names])
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='y', alpha=.12)
            if metric == 'matching_accuracy':
                ax.set_ylim(-3, 103)
        axes[0].set_ylabel(label)
        axes[0].legend(frameon=False, loc='best')
        fig.savefig(folder / filename, dpi=220, facecolor='white')
        plt.close(fig)


def analyze_region_alignment(store, source_analysis, repeats=2000, seed=42):
    if repeats < 100:
        raise ValueError('Use at least 100 animal bootstrap draws')
    source = store.read('analyses', source_analysis)
    if source['recipe']['operation'] != 'four_model_centroid_similarity_figures_v2':
        raise ValueError('Use the saved dataset-by-visual-area comparison')
    folder = store.path('analyses', source_analysis)
    index = json.loads((folder / 'index.json').read_text())
    models = {name: index['models'][name] for name in MODEL_ORDER}
    separation_id = index['source_analysis']
    store.read('analyses', separation_id)
    saved = {}
    for row in csv.DictReader((store.path('analyses', separation_id) / 'predictions.csv').open()):
        if row['model'] == MODEL_ORDER[0] and row['cohort'] == 'Shared visual areas':
            if row['unit_uid'] in saved:
                raise ValueError('Duplicate source neuron')
            saved[row['unit_uid']] = row
    areas = sorted({row['region'] for row in saved.values()})
    if len(areas) != 5 or any(not area.startswith('VIS') or area.startswith('VISC') for area in areas):
        raise ValueError('Expected the five shared visual areas')
    recipe = dict(operation='cross_dataset_region_alignment_v1', source_analysis=source_analysis, models=models,
        cohort='exact saved 4320-neuron shared visual-area subset',
        centroids='arithmetic mean of raw embeddings within dataset and area; no centering or feature scaling',
        advantage='matching-area cosine minus mean cosine to the other four areas in the target dataset',
        matching='matching area is the maximum-cosine target; fractional credit across ties within 1e-12',
        aggregation='equal area and dataset-pair weights; average both query directions per unordered dataset pair',
        bootstrap=dict(repeats=repeats, seed=seed, unit='animal, independently within each dataset',
            paired='same animal multiplicities across all models and all areas',
            missing_areas='reject and redraw samples missing any area; report rejection counts',
            intervals='2.5 and 97.5 percentile; model contrasts use paired draw differences'),
        implementation=implementation_stamp())
    with store.build('analyses', recipe, 'Cross-dataset same-region alignment advantage',
                     [dict(kind='analyses', id=source_analysis)]) as (stage, aid):
        if stage is None:
            return aid
        reference, weights, group_reference, bootstrap_info = None, {}, {}, []
        point_scores, bootstrap_scores, query_rows, coverage = {}, {}, [], []
        rng = np.random.default_rng(seed)
        source_centroids = np.load(folder / 'centroids.npz')
        source_labels = index['centroid_array_labels']['region']['Shared visual areas']
        for model_number, (name, collection) in enumerate(models.items()):
            print(f'Alignment and animal bootstrap: {name}', flush=True)
            x, rows = load_unit_means(store, [collection], max_rows=len(saved),
                                     row_filter=lambda row: row['unit_uid'] in saved)
            if reference is None:
                if len(rows) != len(saved) or {r['unit_uid'] for r in rows} != set(saved):
                    raise ValueError('Source and embedding cohorts differ')
                reference = rows
                for row in rows:
                    old = saved[row['unit_uid']]
                    if (row['dataset_id'], row['subject_uid']) != (old['dataset'], old['animal']):
                        raise ValueError('Source neuron annotations changed')
            else:
                x = x[matched_order(reference, rows)]
            centroids, bootstrap_centroids = [], []
            for dataset, short_name in DATASETS.items():
                selected = np.array([i for i, row in enumerate(reference) if row['dataset_id'] == dataset])
                subjects = np.array([reference[i]['subject_uid'] for i in selected])
                regions = [saved[reference[i]['unit_uid']]['region'] for i in selected]
                animals, counts, sums = animal_area_statistics(x[selected], subjects, regions, areas)
                if model_number == 0:
                    weights[dataset], rejected = draw_animal_weights(counts, repeats, rng)
                    group_reference[dataset] = animals, counts
                    bootstrap_info.append(dict(dataset=short_name, animals=len(animals), accepted=repeats, rejected=rejected))
                    for i, area in enumerate(areas):
                        coverage.append(dict(dataset=short_name, region=area, neurons=int(counts[:, i].sum()),
                                             animals=int(np.count_nonzero(counts[:, i]))))
                    print(f'  {short_name}: {len(animals)} animals, {repeats} accepted draws, {rejected} missing-area redraws', flush=True)
                else:
                    np.testing.assert_array_equal(animals, group_reference[dataset][0])
                    np.testing.assert_array_equal(counts, group_reference[dataset][1])
                means = sums.sum(axis=0) / counts.sum(axis=0)[:, None]
                expected_order = [source_labels.index(f'{short_name} {area}') for area in areas]
                np.testing.assert_allclose(means, source_centroids[f'region_cohort1_model{model_number}'][expected_order], atol=1e-12)
                draw_counts = weights[dataset] @ counts
                draw_sums = (weights[dataset] @ sums.reshape(len(animals), -1)).reshape(repeats, len(areas), -1)
                bootstrap_centroids.append(draw_sums / draw_counts[..., None])
                centroids.append(means)
            centroids = np.stack(centroids)
            point_scores[name] = scores_from_centroids(centroids)
            bootstrap_scores[name] = scores_from_centroids(np.stack(bootstrap_centroids, axis=1))
            normalized = centroids / np.linalg.norm(centroids, axis=-1, keepdims=True)
            for a, b in DATASET_PAIRS:
                for query_dataset, target_dataset in [(a, b), (b, a)]:
                    matrix = normalized[query_dataset] @ normalized[target_dataset].T
                    for i, area in enumerate(areas):
                        tied = np.flatnonzero(np.isclose(matrix[i], matrix[i].max(), rtol=0, atol=1e-12))
                        other = float(np.mean(np.delete(matrix[i], i)))
                        query_rows.append(dict(model=name, query_dataset=list(DATASETS.values())[query_dataset],
                            target_dataset=list(DATASETS.values())[target_dataset], region=area,
                            same_region_cosine=float(matrix[i, i]), different_region_cosine=other,
                            advantage=float(matrix[i, i] - other), nearest_regions=';'.join(areas[j] for j in tied),
                            matching_credit=float(i in tied) / len(tied)))
            print({metric: point_scores[name][metric].round(5).tolist() for metric in ['advantage', 'matching_accuracy']}, flush=True)
        summary, differences = [], []
        for name in models:
            for metric in METRICS:
                for pair_number, pair in enumerate([*PAIR_LABELS, 'Overall']):
                    point = point_scores[name][metric][pair_number] if pair_number < 3 else point_scores[name][metric].mean()
                    draws = bootstrap_scores[name][metric][:, pair_number] if pair_number < 3 else bootstrap_scores[name][metric].mean(axis=1)
                    low, high = np.quantile(draws, [.025, .975])
                    summary.append(dict(model=name, pair=pair, metric=metric, value=float(point),
                                        bootstrap_low=float(low), bootstrap_high=float(high)))
        for baseline, rd in [MODEL_ORDER[:2], MODEL_ORDER[2:]]:
            for metric in METRICS:
                for pair_number, pair in enumerate([*PAIR_LABELS, 'Overall']):
                    point_delta = point_scores[rd][metric] - point_scores[baseline][metric]
                    draw_delta = bootstrap_scores[rd][metric] - bootstrap_scores[baseline][metric]
                    point = point_delta[pair_number] if pair_number < 3 else point_delta.mean()
                    draws = draw_delta[:, pair_number] if pair_number < 3 else draw_delta.mean(axis=1)
                    low, high = np.quantile(draws, [.025, .975])
                    differences.append(dict(baseline=baseline, candidate=rd, pair=pair, metric=metric,
                        difference=float(point), bootstrap_low=float(low), bootstrap_high=float(high)))
        for filename, table in [('summary.csv', summary), ('paired_differences.csv', differences),
                                ('query_matches.csv', query_rows), ('cohort_counts.csv', coverage),
                                ('bootstrap_sampling.csv', bootstrap_info)]:
            with (stage / filename).open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
        np.savez_compressed(stage / 'bootstrap_scores.npz', **{
            f'model{i}_{metric}': bootstrap_scores[name][metric] for i, name in enumerate(models) for metric in METRICS})
        plot_alignment(stage, summary)
        write_json(stage / 'index.json', dict(models=models, model_order=MODEL_ORDER, dataset_pairs=PAIR_LABELS,
            regions=areas, neurons=len(reference), animals=len({r['subject_uid'] for r in reference}),
            bootstrap=repeats, plots=['region_alignment_advantage.png', 'region_matching_accuracy.png'],
            source_analysis=source_analysis, interpretation='Descriptive centroid comparison, not held-out decoding. '
            'Intervals quantify animal resampling conditional on the selected neurons and fixed checkpoints; '
            'they do not measure training-seed variation. The 30 directed matches are dependent. '
            'A positive advantage favors matching areas; an RD-minus-NuCLR increase favors improved specificity.'))
    return aid
