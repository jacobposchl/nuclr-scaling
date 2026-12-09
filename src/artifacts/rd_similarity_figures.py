"""Dataset and dataset-by-visual-area centroids for the four-model RD comparison."""

from collections import defaultdict
import csv
import json
from pathlib import Path
from .lifecycle import resolve_path

import numpy as np

from .brain_region_decoding import beryl_gray_mapping
from .collections import load_unit_means
from .rate_variant_comparison import matched_order
from .rd_comparison import COHORTS, COLORS, DATASETS
from .store import file_digest, implementation_stamp, write_json


def centroid_cosine(embeddings, labels, order=None):
    """Average raw neuron vectors first, then compute cosine between group means."""
    x = np.asarray(embeddings, dtype=np.float64)
    labels = np.asarray(labels)
    if x.ndim != 2 or len(x) != len(labels) or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected finite embeddings and one group per neuron')
    names = sorted(set(labels)) if order is None else list(order)
    if len(set(names)) != len(names) or set(names) != set(labels):
        raise ValueError('Group order must contain each observed group exactly once')
    positions = {name: i for i, name in enumerate(names)}
    groups = np.array([positions[name] for name in labels])
    counts = np.bincount(groups, minlength=len(names))
    means = np.zeros((len(names), x.shape[1]))
    np.add.at(means, groups, x)
    means /= counts[:, None]
    norms = np.linalg.norm(means, axis=1)
    if np.any(norms == 0):
        raise ValueError('A centroid has zero norm; cosine similarity is undefined')
    normalized = means / norms[:, None]
    similarity = np.clip(normalized @ normalized.T, -1., 1.)
    return names, counts, means, similarity


def draw_heatmap(ax, matrix, labels, title, lower):
    count = len(labels)
    points = ax.imshow(matrix, cmap='viridis', vmin=lower, vmax=1., interpolation='nearest')
    ax.set_title(title, fontsize=12, pad=10)
    ticks = np.arange(count)
    size = 10 if count <= 5 else 9
    ax.set_xticks(ticks, [labels[i] for i in ticks], rotation=90, fontsize=size)
    ax.set_yticks(ticks, [labels[i] for i in ticks], fontsize=size)
    ax.tick_params(length=0, pad=4)
    ax.spines[:].set_visible(False)
    if count <= 5:
        for i in range(count):
            for j in range(count):
                value = matrix[i, j]
                contrast = (value - lower) / (1 - lower)
                ax.text(j, i, f'{value:.3f}', ha='center', va='center', fontsize=8,
                        color='#161616' if contrast > .58 else 'white')
    return points


def plot_comparison_figures(folder, models, tables, geometry):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    names = list(models)
    lower = {kind: min(.95, max(-1., float(np.floor(min(tables[k]['similarity'].min()
              for k in tables if k[0] == kind) * 20) / 20))) for kind in ['dataset', 'region']}
    distance_limit = max(float(r['bootstrap_high']) for r in geometry) * 1.18
    plots = []
    for pair_id, pair in enumerate([names[:2], names[2:]]):
        prefix = 'local_e10' if pair_id == 0 else 'transferred_e30_e29'
        pair_title = 'Local E10' if pair_id == 0 else 'Transferred E30 / E29'
        for kind in ['dataset', 'region']:
            if kind == 'region':
                fig, axes = plt.subplots(1, 2, figsize=(17, 9.2), layout='constrained')
                fig.suptitle(f'{pair_title} · dataset × visual-area centroids', fontsize=19)
                for ax, name in zip(axes, pair):
                    table = tables[kind, COHORTS[1], name]
                    matrix = table['similarity']
                    points = draw_heatmap(ax, matrix, table['labels'],
                        name.removeprefix('Local ').removeprefix('Transferred '), lower[kind])
                    for start in range(0, len(matrix), 3):
                        ax.add_patch(Rectangle((start - .5, start - .5), 3, 3,
                                               fill=False, edgecolor='#252525', linewidth=1.3))
                        for i in range(start, start + 3):
                            for j in range(start, start + 3):
                                if i != j:
                                    value = matrix[i, j]
                                    contrast = (value - lower[kind]) / (1 - lower[kind])
                                    ax.text(j, i, f'{value:.3f}', ha='center', va='center', fontsize=7,
                                            color='#161616' if contrast > .58 else 'white')
                bar = fig.colorbar(points, ax=axes, orientation='horizontal', shrink=.55, pad=.04, aspect=45)
                bar.set_label('Cosine similarity', fontsize=12)
                filename = f'{prefix}_region_similarity.png'
                fig.savefig(folder / filename, dpi=220, facecolor='white')
                plt.close(fig)
                plots.append(filename)
                continue
            fig = plt.figure(figsize=(18, 9), layout='constrained')
            fig.suptitle(f'{pair_title} · dataset centroids', fontsize=19)
            panels = fig.subfigures(1, 2, wspace=.07)
            for column, cohort in enumerate(COHORTS):
                panel = panels[column]
                panel.suptitle(cohort, fontsize=16)
                grid = panel.add_gridspec(2, 2, height_ratios=[1.15, 1])
                if kind == 'dataset':
                    ax = panel.add_subplot(grid[0, :])
                    pairs = ['VB–VC', 'VB–IBL', 'VC–IBL']
                    for j, name in enumerate(pair):
                        records = [next(r for r in geometry if r['cohort'] == cohort and r['model'] == name
                                        and r['pair'] == label) for label in pairs]
                        positions = np.arange(3) + (j - .5) * .33
                        values = [float(r['normalized_distance']) for r in records]
                        ax.bar(positions, values, width=.31, color=COLORS[2 * pair_id + j],
                                      label=name.removeprefix('Local ').removeprefix('Transferred '))
                        high = [float(r['bootstrap_high']) for r in records]
                        ax.vlines(positions, [float(r['bootstrap_low']) for r in records], high,
                                  color='#303030', linewidth=1)
                        for position, value, upper in zip(positions, values, high):
                            ax.text(position, max(value, upper) + .012, f'{value:.2f}', ha='center', fontsize=10)
                    ax.set(xticks=range(3), xticklabels=pairs, ylim=(0, distance_limit),
                           ylabel='Centroid distance / within-dataset RMS spread')
                    ax.spines[['top', 'right']].set_visible(False)
                    ax.legend(frameon=False, fontsize=10, loc='upper left')
                    ax.tick_params(labelsize=11)
                heat_axes = []
                for j, name in enumerate(pair):
                    ax = panel.add_subplot(grid[1, j])
                    table = tables[kind, cohort, name]
                    points = draw_heatmap(ax, table['similarity'], table['labels'],
                        name.removeprefix('Local ').removeprefix('Transferred '), lower[kind])
                    heat_axes.append(ax)
                bar = panel.colorbar(points, ax=heat_axes, orientation='horizontal', shrink=.72, pad=.05, aspect=35)
                bar.set_label('Cosine similarity', fontsize=11)
                bar.ax.tick_params(labelsize=9)
            filename = f'{prefix}_{kind}_similarity.png'
            fig.savefig(folder / filename, dpi=220, facecolor='white')
            plt.close(fig)
            plots.append(filename)
    return plots, lower


def analyze_similarity_figures(store, source_analysis, atlas_directory):
    source = store.read('analyses', source_analysis)
    if source['recipe']['operation'] != 'four_model_dataset_separation_v1':
        raise ValueError('Use a four-model dataset-separation analysis as the source')
    source_folder = store.path('analyses', source_analysis)
    models = json.loads((source_folder / 'index.json').read_text())['models']
    required_order = ['Local NuCLR E10', 'Local NuCLR-RD E10',
                      'Transferred NuCLR E30', 'Transferred NuCLR-RD E29']
    models = {name: models[name] for name in required_order}
    atlas = resolve_path(atlas_directory)
    for name, checksum in source['recipe']['atlas_files'].items():
        if file_digest(atlas / name) != checksum:
            raise ValueError('Atlas differs from the original separation analysis')
    mapping = beryl_gray_mapping(atlas)
    recipe = dict(operation='four_model_centroid_similarity_figures_v2', source_analysis=source_analysis,
        models=models, cohorts='exact unit IDs from the saved dataset-separation predictions',
        averaging='mean of raw embeddings; equal weight per neuron; one regional centroid per dataset and visual area',
        region_grouping='dataset and Beryl visual area; only the five shared areas in the saved balanced cohort',
        similarity='uncentered cosine between centroids; no per-neuron normalization or coordinate rescaling',
        region_order='alphabetical visual areas; within each area VB, VC, IBL; identical across models',
        display='two dataset figures with original bars and cosine matrices; two region figures with cosine matrices; '
                'region figures show only shared visual areas with adjacent models and outlined same-area blocks',
        implementation=implementation_stamp())
    with store.build('analyses', recipe, 'NuCLR/RD dataset and regional centroid comparisons',
                     [dict(kind='analyses', id=source_analysis)]) as (stage, aid):
        if stage is None:
            return aid
        saved = {cohort: {} for cohort in COHORTS}
        for row in csv.DictReader((source_folder / 'predictions.csv').open()):
            if row['model'] == required_order[0]:
                if row['unit_uid'] in saved[row['cohort']]:
                    raise ValueError('Duplicate neuron in source cohort')
                saved[row['cohort']][row['unit_uid']] = row
        geometry = list(csv.DictReader((source_folder / 'centroid_distances.csv').open()))
        reference, tables, coverage, embeddings = None, {}, [], {}
        for model_number, (model, collection) in enumerate(models.items()):
            print(f'Averaging saved embeddings: {model}', flush=True)
            x, rows = load_unit_means(store, [collection], max_rows=200000,
                                     row_filter=lambda row: row['firing_rate_hz'] > 0)
            if reference is None:
                reference = rows
                if {r['unit_uid'] for r in rows} != set(saved[COHORTS[0]]):
                    raise ValueError('Source and embedding cohorts differ')
                selections = {cohort: np.array([i for i, row in enumerate(rows) if row['unit_uid'] in saved[cohort]])
                              for cohort in COHORTS}
                for cohort, selected in selections.items():
                    if len(selected) != len(saved[cohort]):
                        raise ValueError('Some source neurons are absent')
                    for i in selected:
                        row, old = rows[i], saved[cohort][rows[i]['unit_uid']]
                        if (row['dataset_id'], row['subject_uid'], mapping[row['brain_region']] or '') != (
                                old['dataset'], old['animal'], old['region']):
                            raise ValueError('Source neuron annotations changed')
            else:
                x = x[matched_order(reference, rows)]
            for cohort_number, (cohort, selected) in enumerate(selections.items()):
                selected_rows = [reference[i] for i in selected]
                for kind in ['dataset', 'region']:
                    if kind == 'region' and cohort != COHORTS[1]:
                        continue
                    if kind == 'dataset':
                        labels = [DATASETS[r['dataset_id']] for r in selected_rows]
                        order = list(DATASETS.values())
                    else:
                        areas = sorted({mapping[r['brain_region']] for r in selected_rows})
                        if len(areas) != 5 or any(not area.startswith('VIS') or area.startswith('VISC') for area in areas):
                            raise ValueError('Expected the five shared visual areas')
                        labels = [f"{DATASETS[r['dataset_id']]} {mapping[r['brain_region']]}" for r in selected_rows]
                        order = [f'{dataset} {area}' for area in areas for dataset in DATASETS.values()]
                    names, counts, means, similarity = centroid_cosine(x[selected], labels, order=order)
                    tables[kind, cohort, model] = dict(labels=names, counts=counts, similarity=similarity)
                    embeddings[f'{kind}_cohort{cohort_number}_model{model_number}'] = means
                    if model_number == 0:
                        members = defaultdict(list)
                        for r, label in zip(selected_rows, labels):
                            members[label].append(r)
                        for name, count in zip(names, counts):
                            group = members[name]
                            coverage.append(dict(grouping=kind, cohort=cohort, label=name, neurons=int(count),
                                animals=len({r['subject_uid'] for r in group}),
                                vb_neurons=sum(r['dataset_id'] == 'allen_visual_behavior' for r in group),
                                vc_neurons=sum(r['dataset_id'] == 'allen_visual_coding' for r in group),
                                ibl_neurons=sum(r['dataset_id'] == 'ibl_brain_wide_bench_2026' for r in group),
                                source_regions=';'.join(sorted({r['brain_region'] for r in group}))))
                    else:
                        baseline = tables[kind, cohort, required_order[0]]
                        if names != baseline['labels'] or not np.array_equal(counts, baseline['counts']):
                            raise ValueError('Centroid groups differ across models')
        group_counts, array_labels = {}, {}
        for kind in ['dataset', 'region']:
            group_counts[kind], array_labels[kind] = {}, {}
            for cohort in COHORTS:
                if (kind, cohort, required_order[0]) not in tables:
                    continue
                for model_number, model in enumerate(models):
                    table = tables[kind, cohort, model]
                    labels = table['labels']
                    filename = f'{kind}_cohort{COHORTS.index(cohort)}_model{model_number}_cosine.csv'
                    with (stage / filename).open('w', newline='') as stream:
                        writer = csv.writer(stream)
                        writer.writerow(['centroid', *labels])
                        writer.writerows([label, *values] for label, values in zip(labels, table['similarity']))
                group_counts[kind][cohort] = len(labels)
                array_labels[kind][cohort] = labels
                print(f'{kind} / {cohort}: {len(labels)} centroids', flush=True)
        np.savez(stage / 'centroids.npz', **embeddings)
        with (stage / 'centroid_groups.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(coverage[0]))
            writer.writeheader()
            writer.writerows(coverage)
        plots, limits = plot_comparison_figures(stage, models, tables, geometry)
        write_json(stage / 'index.json', dict(plots=plots, models=models, cohorts=COHORTS,
            cosine_color_minimum=limits, group_counts=group_counts, centroid_array_labels=array_labels,
            centroid_array_order='array labels as listed; model/cohort indices follow the order above',
            source_analysis=source_analysis, interpretation='Raw centroid cosine depends on the embedding origin. '
            'Each regional centroid pools only one dataset and visual area from the saved matched cohort. '
            'Outlined 3x3 blocks compare VB, VC, and IBL within the same area. All 15 labels are shown.'))
    return aid
