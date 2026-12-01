"""Embedding scale, mean offset, and effective dimension on matched neuron cohorts."""

import csv
import json

import numpy as np

from .collections import load_unit_means
from .rate_variant_comparison import matched_order
from .rd_comparison import COLORS, COHORTS, DATASETS
from .region_alignment import MODEL_ORDER, scores_from_centroids
from .store import implementation_stamp, write_json


def entropy_rank(values):
    """Exponentiated entropy; zero singular values contribute zero in the limit."""
    values = np.asarray(values, dtype=np.float64)
    if np.any(values < 0) or not np.isfinite(values).all() or values.sum() <= 0:
        raise ValueError('Need a finite, nonnegative spectrum with positive total')
    probabilities = values[values > 0] / values.sum()
    return float(np.exp(-np.dot(probabilities, np.log(probabilities))))


def spectrum_metrics(mean, covariance):
    """RankMe uses singular values, unlike entropy of covariance eigenvalues."""
    mean, covariance = np.asarray(mean, dtype=np.float64), np.asarray(covariance, dtype=np.float64)
    if covariance.shape != (len(mean), len(mean)) or not np.isfinite(covariance).all():
        raise ValueError('Expected a finite covariance matching the mean dimension')
    spectra = {}
    for name, matrix in [('centered', covariance), ('raw', covariance + np.outer(mean, mean))]:
        eigenvalues = np.linalg.eigvalsh((matrix + matrix.T) / 2)[::-1]
        if not np.isfinite(eigenvalues).all() or eigenvalues[0] <= 0:
            raise ValueError('Cloud must have finite, positive variation')
        if eigenvalues[-1] < -1e-10 * eigenvalues[0]:
            raise ValueError('Second moment is not positive semidefinite')
        spectra[name] = np.maximum(eigenvalues, 0)
    centered, raw = spectra['centered'], spectra['raw']
    fraction = centered / centered.sum()
    mean_square = float(mean @ mean)
    metrics = dict(dimensions=len(mean), centered_rms_spread=float(np.sqrt(centered.sum())),
        raw_rms_norm=float(np.sqrt(raw.sum())), mean_norm=float(np.sqrt(mean_square)),
        mean_energy_fraction=mean_square / raw.sum(),
        rankme_raw=entropy_rank(np.sqrt(raw)), rankme_centered=entropy_rank(np.sqrt(centered)),
        covariance_entropy_rank=entropy_rank(centered), participation_ratio=float(1 / (fraction @ fraction)),
        pc1_variance_fraction=float(fraction[0]), pc10_variance_fraction=float(fraction[:10].sum()))
    metrics['rankme_centered_fraction'] = metrics['rankme_centered'] / len(mean)
    for threshold in [90, 95, 99]:
        metrics[f'pcs_for_{threshold}_percent'] = int(np.searchsorted(np.cumsum(fraction), threshold / 100) + 1)
    return metrics, spectra


def dataset_moments(embeddings, datasets):
    """Population covariance with equal neurons within each dataset."""
    moments = {}
    for dataset, label in DATASETS.items():
        values = np.asarray(embeddings[datasets == dataset], dtype=np.float64)
        if len(values) < 2 or not np.isfinite(values).all():
            raise ValueError('Each dataset needs at least two finite neuron embeddings')
        mean = values.mean(axis=0)
        values -= mean
        moments[label] = (mean, values.T @ values / len(values), len(values))
    mean = np.mean([item[0] for item in moments.values()], axis=0)
    covariance = np.mean([item[1] + np.outer(item[0] - mean, item[0] - mean)
                          for item in moments.values()], axis=0)
    moments['Pooled'] = (mean, covariance, len(embeddings))
    return moments


def plot_spectra(folder, summary, spectra):
    import matplotlib.pyplot as plt

    labels = ['Local\nNuCLR E10', 'Local\nNuCLR-RD E10',
              'Transferred\nNuCLR E30', 'Transferred\nNuCLR-RD E29']
    for cohort, suffix in zip(COHORTS, ['all_regions', 'shared_visual']):
        records = [next(row for row in summary if row['cohort'] == cohort and row['model'] == model
                        and row['dataset'] == 'Pooled') for model in MODEL_ORDER]
        fig, axes = plt.subplots(2, 2, figsize=(12.5, 9), layout='constrained')
        fig.suptitle(f'{cohort} · embedding scale and dimension', fontsize=17)
        specifications = [('centered_rms_spread', 'Cloud spread', 'RMS distance from cloud mean', 1),
                          ('rankme_centered', 'Centered RankMe', 'Effective dimensions (singular-value entropy)', 1),
                          ('mean_energy_fraction', 'Shared mean component', 'Fraction of squared norm in cloud mean (%)', 100)]
        for ax, (metric, title, ylabel, scale) in zip(axes.flat, specifications):
            values = [row[metric] * scale for row in records]
            bars = ax.bar(range(4), values, color=COLORS, width=.65)
            ax.bar_label(bars, fmt='%.1f', padding=4, fontsize=11)
            ax.set(title=title, ylabel=ylabel, xticks=range(4), xticklabels=labels,
                   ylim=(0, max(values) * 1.22))
            ax.tick_params(axis='x', labelsize=9)
            ax.axvline(1.5, color='#dddddd', linewidth=.8)
        ax = axes[1, 1]
        for name, color in zip(MODEL_ORDER, COLORS):
            values = spectra[cohort, name]
            ax.plot(np.arange(1, len(values) + 1), 100 * np.cumsum(values) / values.sum(),
                    label=name, color=color, linewidth=2)
        ax.axhline(90, color='#888888', linestyle='--', linewidth=.8)
        ax.set(title='Centered PCA spectrum', xlabel='Number of principal components',
               ylabel='Cumulative variance (%)', xscale='log', xlim=(1, 256), ylim=(0, 102),
               xticks=[1, 2, 5, 10, 20, 50, 100, 256], xticklabels=[1, 2, 5, 10, 20, 50, 100, 256])
        ax.legend(frameon=False, fontsize=9, loc='lower right')
        for ax in axes.flat:
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='y', alpha=.12)
            ax.set_axisbelow(True)
        fig.savefig(folder / f'embedding_spectrum_{suffix}.png', dpi=200, facecolor='white')
        plt.close(fig)


def analyze_embedding_spectrum(store, source_analysis):
    source = store.read('analyses', source_analysis)
    if source['recipe']['operation'] != 'four_model_centroid_similarity_figures_v2':
        raise ValueError('Use the saved dataset-by-visual-area comparison')
    source_folder = store.path('analyses', source_analysis)
    index = json.loads((source_folder / 'index.json').read_text())
    models = {name: index['models'][name] for name in MODEL_ORDER}
    separation = index['source_analysis']
    store.read('analyses', separation)
    saved = {cohort: {} for cohort in COHORTS}
    with (store.path('analyses', separation) / 'predictions.csv').open() as stream:
        for row in csv.DictReader(stream):
            if row['model'] == MODEL_ORDER[0]:
                if row['unit_uid'] in saved[row['cohort']]:
                    raise ValueError('Duplicate saved neuron')
                saved[row['cohort']][row['unit_uid']] = row
    with (store.path('analyses', separation) / 'metrics.csv').open() as stream:
        previous = {(row['cohort'], row['model']): float(row['total_rms_spread'])
                    for row in csv.DictReader(stream)}
    recipe = dict(operation='matched_embedding_scale_rankme_v1', source_analysis=source_analysis, models=models,
        cohorts='exact saved positive-rate all-region and shared visual-area neurons',
        weighting='equal datasets in pooled moments; equal neurons within each dataset; no feature or row scaling',
        rankme='exp entropy of normalized singular values; raw and globally centered; exact zero-log-zero limit',
        eigenvalues='float64 population covariance and raw second moments; clip only negative roundoff to zero',
        region_control='subtract one pooled neuron mean from all 15 dataset-area centroids; no per-dataset centering',
        reference='https://proceedings.mlr.press/v202/garrido23a.html',
        implementation=implementation_stamp())
    with store.build('analyses', recipe, 'Matched embedding scale and RankMe',
                     [dict(kind='analyses', id=source_analysis)]) as (stage, aid):
        if stage is None:
            return aid
        reference, selectors = None, {}
        summary, spectrum_rows, origin_rows, plotted = [], [], [], {}
        areas = sorted({row['region'] for row in saved['Shared visual areas'].values()})
        source_labels = index['centroid_array_labels']['region']['Shared visual areas']
        with np.load(source_folder / 'centroids.npz') as archive:
            source_centroids = {i: archive[f'region_cohort1_model{i}'] for i in range(4)}
        for model_number, (model, collection) in enumerate(models.items()):
            print(f'Embedding spectrum: {model}', flush=True)
            x, rows = load_unit_means(store, [collection], max_rows=len(saved['All regions']),
                                     row_filter=lambda row: row['unit_uid'] in saved['All regions'])
            if reference is None:
                if {row['unit_uid'] for row in rows} != set(saved['All regions']):
                    raise ValueError('Saved and loaded neuron cohorts differ')
                reference = rows
                datasets = np.array([row['dataset_id'] for row in rows])
                for cohort in COHORTS:
                    selectors[cohort] = np.array([i for i, row in enumerate(rows) if row['unit_uid'] in saved[cohort]])
                    if len(selectors[cohort]) != len(saved[cohort]):
                        raise ValueError('Missing cohort neurons')
                    for i in selectors[cohort]:
                        old = saved[cohort][rows[i]['unit_uid']]
                        if (rows[i]['dataset_id'], rows[i]['subject_uid']) != (old['dataset'], old['animal']):
                            raise ValueError('Saved neuron annotations changed')
            else:
                x = x[matched_order(reference, rows)]
            if x.shape[1] != (255 if model_number % 2 else 256):
                raise ValueError('Expected 256 baseline or 255 RD content coordinates')
            for cohort in COHORTS:
                selected = selectors[cohort]
                moments = dataset_moments(x[selected], datasets[selected])
                for dataset, (mean, covariance, count) in moments.items():
                    metrics, spectra = spectrum_metrics(mean, covariance)
                    summary.append(dict(cohort=cohort, model=model, dataset=dataset, neurons=count, **metrics))
                    if dataset == 'Pooled':
                        np.testing.assert_allclose(metrics['centered_rms_spread'], previous[cohort, model], rtol=1e-10)
                        plotted[cohort, model] = spectra['centered']
                        print(f"  {cohort}: RMS={metrics['centered_rms_spread']:.3f}, "
                              f"centered RankMe={metrics['rankme_centered']:.2f}, raw RankMe={metrics['rankme_raw']:.2f}, "
                              f"PC1={metrics['pc1_variance_fraction']:.1%}", flush=True)
                    for treatment, eigenvalues in spectra.items():
                        singular = np.sqrt(eigenvalues)
                        for component, value in enumerate(eigenvalues):
                            spectrum_rows.append(dict(cohort=cohort, model=model, dataset=dataset, treatment=treatment,
                                component=component + 1, eigenvalue=float(value),
                                variance_fraction=float(value / eigenvalues.sum()),
                                singular_probability=float(singular[component] / singular.sum())))
                if cohort == 'Shared visual areas':
                    pooled_mean, pooled_covariance, _ = moments['Pooled']
                    # Independent direct SVD checks the covariance route on the main cohort.
                    direct_singular = np.linalg.svd(x[selected].astype(np.float64) - pooled_mean, compute_uv=False)
                    np.testing.assert_allclose(entropy_rank(direct_singular),
                        spectrum_metrics(pooled_mean, pooled_covariance)[0]['rankme_centered'], rtol=1e-7)
                    centroids = np.stack([source_centroids[model_number][
                        [source_labels.index(f'{label} {area}') for area in areas]] for label in DATASETS.values()])
                    for treatment, values in [('Raw', centroids), ('Global mean removed', centroids - pooled_mean)]:
                        scores = scores_from_centroids(values)
                        for pair_number, pair in enumerate(['VB–VC', 'VB–IBL', 'VC–IBL', 'Overall']):
                            origin_rows.append(dict(model=model, treatment=treatment, pair=pair,
                                **{metric: float(values[pair_number] if pair_number < 3 else values.mean())
                                   for metric, values in scores.items()}))
        for filename, table in [('summary.csv', summary), ('spectra.csv', spectrum_rows),
                                ('region_origin_control.csv', origin_rows)]:
            with (stage / filename).open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
        plot_spectra(stage, summary, plotted)
        write_json(stage / 'index.json', dict(source_analysis=source_analysis, models=models,
            cohorts={cohort: len(saved[cohort]) for cohort in COHORTS},
            plots=['embedding_spectrum_shared_visual.png', 'embedding_spectrum_all_regions.png'],
            interpretation='Descriptive fixed-checkpoint geometry, not held-out decoding or training-seed inference. '
            'RankMe is singular-value entropy; centered RankMe removes a single global mean. '
            'All-region pooled spectra weight the datasets equally; shared visual datasets have equal neuron counts. '
            'RD excludes its dedicated firing-rate coordinate. Effective rank is not biological information. '
            'Raw embedding scale is model-dependent; cosine and RankMe are invariant to uniform scaling.'))
    return aid
