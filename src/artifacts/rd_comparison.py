"""Compare dataset separation and redundant rate encoding for matched NuCLR/RD pairs."""

import csv
import itertools
import json
from pathlib import Path
from .lifecycle import resolve_path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from .biological_neighbors import balanced_queries
from .brain_region_decoding import animal_folds, beryl_gray_mapping, paired_animal_bootstrap, region_cohorts, region_probe
from .collections import load_unit_means
from .rate_variant_comparison import matched_order
from .store import file_digest, implementation_stamp, write_json
from .vc_region_decoding import verify_pooling


DATASETS = {'allen_visual_behavior': 'VB', 'allen_visual_coding': 'VC', 'ibl_brain_wide_bench_2026': 'IBL'}
COHORTS = ['All regions', 'Shared visual areas']
PAIRS = list(itertools.combinations(range(3), 2))
COLORS = ['#386cb0', '#1b9e77', '#8261b3', '#df8b34']


def separation_geometry(means, variance):
    """Scale-invariant centroid metrics with equal dataset weights."""
    means, variance = np.asarray(means), np.asarray(variance)
    between = np.mean(np.sum((means - means.mean(axis=-2, keepdims=True)) ** 2, axis=-1), axis=-1)
    within = variance.mean(axis=-1)
    if np.any(within <= 0):
        raise ValueError('Dataset clouds need nonzero within-dataset variance')
    result = {'centroid_variance_fraction': between / (between + within),
              'total_rms_spread': np.sqrt(between + within)}
    for a, b in PAIRS:
        distance = np.linalg.norm(means[..., a, :] - means[..., b, :], axis=-1)
        result[f'{a}-{b}_distance'] = distance
        result[f'{a}-{b}_normalized'] = distance / np.sqrt((variance[..., a] + variance[..., b]) / 2)
    return result


def geometry_with_bootstrap(x, datasets, subjects, repeats=2000):
    """Resample animals within dataset, retaining neuron weighting within each draw."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(0)
    rng = np.random.default_rng(42)
    means, variances, sampled_means, sampled_variances = [], [], [], []
    for dataset in DATASETS:
        selected = datasets == dataset
        values = x[selected]
        _, groups = np.unique(subjects[selected], return_inverse=True)
        count = np.bincount(groups).astype(float)
        sums = np.zeros((len(count), x.shape[1]))
        np.add.at(sums, groups, values)
        squared = np.bincount(groups, weights=np.einsum('ij,ij->i', values, values))
        mean = values.mean(0)
        means.append(mean)
        variances.append(np.mean(np.sum((values - mean) ** 2, axis=1)))
        weights = rng.multinomial(len(count), np.full(len(count), 1 / len(count)), repeats)
        denominator = weights @ count
        draw_mean = (weights @ sums) / denominator[:, None]
        draw_variance = weights @ squared / denominator - np.sum(draw_mean ** 2, axis=1)
        sampled_means.append(draw_mean)
        sampled_variances.append(np.maximum(draw_variance, 0))
    return (separation_geometry(np.array(means), np.array(variances)),
            separation_geometry(np.stack(sampled_means, axis=1), np.stack(sampled_variances, axis=1)))


def shared_visual_cohort(rows, mapping):
    visual = [r for r in rows if (mapping[r['brain_region']] or '').startswith('VIS')]
    _, coverage = region_cohorts(visual, mapping)
    supported = [{r['region'] for r in coverage if r['dataset'] == ds and r['included']} for ds in DATASETS]
    shared = sorted(set.intersection(*supported))
    if len(shared) < 2:
        raise ValueError('Need at least two supported visual areas shared by all datasets')
    groups = np.array([r['subject_uid'] for r in rows])
    rng = np.random.default_rng(42)
    selected, counts = [], []
    for region in shared:
        members = {ds: np.array([i for i, r in enumerate(rows)
                    if r['dataset_id'] == ds and mapping[r['brain_region']] == region]) for ds in DATASETS}
        limit = min(map(len, members.values()))
        for ds, indices in members.items():
            selected.extend(balanced_queries(indices, groups, rng, maximum=limit))
            counts.append(dict(dataset=ds, region=region, available=len(indices), selected=limit))
    return np.sort(selected), counts


def plot_separation(folder, names, geometry, scores):
    import matplotlib.pyplot as plt

    labels = ['VB–VC', 'VB–IBL', 'VC–IBL']
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout='constrained', sharey='row')
    for row, cohort in enumerate(COHORTS):
        for column, models in enumerate([names[:2], names[2:]]):
            ax = axes[row, column]
            for j, name in enumerate(models):
                records = [next(r for r in geometry if r['cohort'] == cohort and r['model'] == name
                                and r['pair'] == pair) for pair in labels]
                y = np.array([r['normalized_distance'] for r in records])
                positions = np.arange(3) + (j - .5) * .32
                bars = ax.bar(positions, y, width=.3, color=COLORS[column * 2 + j], label=name)
                ax.vlines(positions, [r['bootstrap_low'] for r in records],
                           [r['bootstrap_high'] for r in records], color='#333333', linewidth=1)
                ax.bar_label(bars, fmt='%.2f', padding=7, fontsize=9)
            ax.set(title=f"{cohort} · {'local E10' if column == 0 else 'transferred E30/E29'}",
                   xticks=range(3), xticklabels=labels, ylim=(0, None))
            ax.margins(y=.2)
            ax.spines[['top', 'right']].set_visible(False)
            ax.legend(frameon=False, fontsize=8)
        axes[row, 0].set_ylabel('Centroid distance / within-dataset RMS spread')
    fig.savefig(folder / 'centroid_separation.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout='constrained')
    for row, cohort in enumerate(COHORTS):
        table = [next(r for r in scores if r['cohort'] == cohort and r['model'] == name) for name in names]
        for column, (key, label) in enumerate([
                ('centroid_variance_fraction', 'Variance associated with dataset centroids (%)'),
                ('dataset_balanced_accuracy', 'Held-out-animal dataset balanced accuracy (%)')]):
            ax = axes[row, column]
            bars = ax.bar(range(4), [100 * r[key] for r in table], color=COLORS)
            ax.bar_label(bars, fmt='%.1f%%', padding=3, fontsize=9)
            ax.set(title=cohort, xticks=range(4), xticklabels=[n.replace(' ', '\n', 1) for n in names],
                   ylabel=label, ylim=(0, 105 if column else max(5, max(r[key] for r in table) * 125)))
            ax.tick_params(axis='x', labelsize=8)
            if column:
                ax.axhline(100 / 3, color='#777777', linestyle='--', label='Chance')
                ax.legend(frameon=False, fontsize=8)
            ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(folder / 'dataset_separation_summary.png', dpi=180, bbox_inches='tight')
    plt.close(fig)


def analyze_separation(store, models, atlas_directory):
    names = list(models)
    if len(names) != 4:
        raise ValueError('Provide local baseline/RD and transferred baseline/RD, in that order')
    for cid in list(models.values())[1:]:
        verify_pooling(store, models[names[0]], cid, dataset=None)
    atlas = resolve_path(atlas_directory)
    mapping = beryl_gray_mapping(atlas)
    recipe = dict(operation='four_model_dataset_separation_v1', models=models,
        selection='same positive-rate neurons and windows across all models',
        cohorts=COHORTS, visual_control='Beryl VIS areas supported by >=50 neurons and >=5 animals in every dataset; '
        'equal neurons per area/dataset, sampled round-robin across animals seed42',
        geometry='raw within-model Euclidean distances; normalize by sqrt(mean pairwise within-dataset squared radius); '
        'centroid variance fraction uses equal weights for the three datasets',
        classifier='five stratified animal folds seed42; equal-prior auto-shrinkage LDA',
        uncertainty='2000 paired animal bootstrap draws; geometry stratified within datasets; prediction intervals condition on fitted OOF models',
        atlas_files={n: file_digest(atlas / n) for n in ['allen_structure_tree.csv', 'beryl.npy']},
        implementation=implementation_stamp())
    with store.build('analyses', recipe, 'NuCLR versus RD: dataset separation',
                     [dict(kind='collections', id=cid) for cid in models.values()]) as (stage, aid):
        if stage is None:
            return aid
        reference = None
        geometry, scores, differences, predicted_rows, folds_rows = [], [], [], [], []
        bootstrap, predictions, point_estimates = {}, {}, {}
        for model, cid in models.items():
            x, rows = load_unit_means(store, [cid], max_rows=200000, row_filter=lambda r: r['firing_rate_hz'] > 0)
            if reference is None:
                reference = rows
                unknown = {r['brain_region'] for r in rows} - mapping.keys()
                if unknown:
                    raise ValueError(f'Unknown atlas regions: {sorted(unknown)}')
                selected, coverage = shared_visual_cohort(rows, mapping)
                cohorts = {COHORTS[0]: np.arange(len(rows)), COHORTS[1]: selected}
                targets = np.array([r['dataset_id'] for r in rows])
                groups = np.array([r['subject_uid'] for r in rows])
                folds = {cohort: animal_folds(targets[sel], groups[sel]) for cohort, sel in cohorts.items()}
            else:
                x = x[matched_order(reference, rows)]
            if x.shape[1] != (255 if model in [names[1], names[3]] else 256):
                raise ValueError('RD must use 255 content coordinates; baseline must use 256 coordinates')
            for cohort, selected in cohorts.items():
                print(f'SEPARATION {model} / {cohort}: {len(selected):,} neurons', flush=True)
                values, y, g = x[selected].astype(np.float64), targets[selected], groups[selected]
                point, draws = geometry_with_bootstrap(values, y, g)
                point_estimates[cohort, model], bootstrap[cohort, model] = point, draws
                for a, b in PAIRS:
                    low, high = np.quantile(draws[f'{a}-{b}_normalized'], [.025, .975])
                    geometry.append(dict(cohort=cohort, model=model,
                        pair=f'{list(DATASETS.values())[a]}–{list(DATASETS.values())[b]}',
                        raw_distance=float(point[f'{a}-{b}_distance']), normalized_distance=float(point[f'{a}-{b}_normalized']),
                        bootstrap_low=float(low), bootstrap_high=float(high)))
                predicted, assignments, fold_records = region_probe(values, y, folds[cohort])
                predictions[cohort, model] = predicted
                record = dict(cohort=cohort, model=model, neurons=len(y), animals=len(set(g)),
                    centroid_variance_fraction=float(point['centroid_variance_fraction']),
                    total_rms_spread=float(point['total_rms_spread']),
                    dataset_balanced_accuracy=float(balanced_accuracy_score(y, predicted)))
                scores.append(record)
                print(json.dumps(record), flush=True)
                folds_rows.extend(dict(cohort=cohort, model=model, **r) for r in fold_records)
                predicted_rows.extend(dict(cohort=cohort, model=model, unit_uid=reference[i]['unit_uid'],
                    animal=g[j], dataset=y[j], region=mapping[reference[i]['brain_region']],
                    fold=int(assignments[j]), predicted=predicted[j]) for j, i in enumerate(selected))
        for cohort, selected in cohorts.items():
            for baseline, candidate in [names[:2], names[2:]]:
                for metric in ['0-1_normalized', '0-2_normalized', '1-2_normalized', 'centroid_variance_fraction']:
                    delta = bootstrap[cohort, candidate][metric] - bootstrap[cohort, baseline][metric]
                    low, high = np.quantile(delta, [.025, .975])
                    value = point_estimates[cohort, candidate][metric] - point_estimates[cohort, baseline][metric]
                    differences.append(dict(cohort=cohort, baseline=baseline, candidate=candidate, metric=metric,
                                            difference=float(value), bootstrap_low=float(low), bootstrap_high=float(high)))
                low, high = paired_animal_bootstrap(targets[selected], groups[selected], predictions[cohort, baseline], predictions[cohort, candidate])
                delta = balanced_accuracy_score(targets[selected], predictions[cohort, candidate]) - balanced_accuracy_score(targets[selected], predictions[cohort, baseline])
                differences.append(dict(cohort=cohort, baseline=baseline, candidate=candidate, metric='dataset_balanced_accuracy',
                                        difference=float(delta), bootstrap_low=float(low), bootstrap_high=float(high)))
        for filename, table in [('centroid_distances.csv', geometry), ('metrics.csv', scores),
                                ('paired_differences.csv', differences), ('predictions.csv', predicted_rows),
                                ('fold_metrics.csv', folds_rows), ('visual_cohort.csv', coverage)]:
            with (stage / filename).open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(table[0])); writer.writeheader(); writer.writerows(table)
        plot_separation(stage, names, geometry, scores)
        write_json(stage / 'index.json', dict(plots=['centroid_separation.png', 'dataset_separation_summary.png'],
            models=models, cohort_sizes={k: len(v) for k, v in cohorts.items()},
            interpretation='Lower separation does not establish biological alignment. Animal holdout is for probes, not encoders. '
            'Local and transferred runs use different batch settings; E30/E29 also differ by one epoch.'))
    return aid


def summarize_rate_redundancy(store, models, analyses):
    recipe = dict(operation='four_model_rate_redundancy_summary_v1', models=models, analyses=analyses,
                  interpretation='R2 at k removals comes from direction k+1 fitted on the residual space', implementation=implementation_stamp())
    with store.build('analyses', recipe, 'NuCLR versus RD: redundant firing-rate encoding',
                     [dict(kind='analyses', id=aid) for aid in analyses.values()]) as (stage, result):
        if stage is None:
            return result
        import matplotlib.pyplot as plt
        curves, summaries = [], []
        fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout='constrained')
        for color, (name, aid) in zip(COLORS, analyses.items()):
            with (store.path('analyses', aid) / 'sequential_direction_metrics.csv').open() as stream:
                rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(stream)]
            steps = np.array([int(r['direction']) for r in rows])
            r2 = np.array([r['held_animal_r2'] for r in rows])
            variance = np.array([r['embedding_variance_retained'] for r in rows])
            curves.extend(dict(model=name, **row) for row in rows)
            summary = dict(model=name, initial_r2=float(r2[0]), directions_fitted=len(rows))
            for threshold in [.5, .1, .01]:
                hits = np.flatnonzero(r2 < threshold)
                summary[f'first_removals_below_{threshold}'] = int(steps[hits[0]] - 1) if len(hits) else None
            for removed in [1, 2, 5, 10, 20]:
                summary[f'r2_after_{removed}_removals'] = float(r2[removed]) if len(rows) > removed else None
                summary[f'variance_kept_after_{removed}'] = float(variance[removed - 1]) if len(rows) >= removed else None
            summaries.append(summary)
            for column in range(2):
                axes[0, column].plot(steps - 1, r2, label=name, color=color, linewidth=1.8)
                axes[1, column].plot(np.r_[0, steps], np.r_[100, variance * 100], label=name, color=color, linewidth=1.8)
        for column in range(2):
            axes[0, column].set(title='First 30 removals' if column == 0 else 'Full sequence',
                               ylabel='Residual raw-Hz prediction · held-out-animal R²', ylim=(-.05, 1.02))
            axes[0, column].axhline(0, color='#777777', linestyle='--', linewidth=.8)
            axes[1, column].set(ylabel='Original embedding variance retained (%)', ylim=(-2, 102))
            axes[0, column].legend(frameon=False, fontsize=8)
            for ax in axes[:, column]:
                ax.set_xlabel('Directions removed')
                ax.set_xlim(0, 30 if column == 0 else max(r['directions_fitted'] for r in summaries))
                ax.spines[['top', 'right']].set_visible(False)
                ax.grid(axis='y', alpha=.15)
        fig.savefig(stage / 'rate_redundancy.png', dpi=180, bbox_inches='tight')
        plt.close(fig)
        for name, records in [('curves.csv', curves), ('summary.csv', summaries)]:
            with (stage / name).open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
        write_json(stage / 'index.json', dict(plots=['rate_redundancy.png'], summary='summary.csv', curves='curves.csv',
            interpretation='Each direction is fitted only on training animals. Later probes predict raw Hz from the embedding complement; '
            'this is not regression of a residual firing-rate target. Threshold counts are descriptive first crossings.'))
    return result
