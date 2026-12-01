"""Compact geometry, PCA alignment, and biological readout comparisons."""

import csv
import itertools
import json

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from .collections import load_unit_means
from .embedding_spectrum import dataset_moments
from .rate_variant_comparison import matched_order
from .rd_comparison import COLORS, DATASETS
from .region_alignment import MODEL_ORDER
from .region_probe_directions import compare_weights
from .store import implementation_stamp, write_json


def pca_geometry(moments, components=(1, 2, 3, 5, 10, 20, 30, 50)):
    """Compare subspaces within one encoder; each dataset PCA uses its own mean."""
    systems = {}
    for dataset, (_, covariance, _) in moments.items():
        eigenvalues, vectors = np.linalg.eigh(covariance)
        if eigenvalues[-1] <= 0 or eigenvalues[0] < -1e-10 * eigenvalues[-1]:
            raise ValueError('Need a nonzero positive-semidefinite covariance')
        systems[dataset] = (np.maximum(eigenvalues[::-1], 0), vectors[:, ::-1])
    shared_pc1 = systems['Pooled'][1][:, 0]
    metrics = []
    for dataset, (mean, covariance, count) in moments.items():
        eigenvalues, _ = systems[dataset]
        total = eigenvalues.sum()
        metrics.append(dict(dataset=dataset, neurons=count, rms_spread=float(np.sqrt(total)),
            own_pc1_variance_fraction=float(eigenvalues[0] / total),
            pooled_pc1_variance_fraction=float(shared_pc1 @ covariance @ shared_pc1 / total),
            pcs_for_90_percent=int(np.searchsorted(np.cumsum(eigenvalues) / total, .9) + 1)))
    directions = []
    for left, right in itertools.combinations(DATASETS.values(), 2):
        left_values, left_vectors = systems[left]
        right_values, right_vectors = systems[right]
        for k in components:
            if not 1 <= k <= min(len(left_values), len(right_values)):
                raise ValueError('PCA component count is outside the embedding dimension')
            a, b = left_vectors[:, :k], right_vectors[:, :k]
            overlap = np.sum((a.T @ b) ** 2) / k
            left_on_right = np.trace(a.T @ moments[right][1] @ a)
            right_on_left = np.trace(b.T @ moments[left][1] @ b)
            directions.append(dict(pair=f'{left}–{right}', components=k, subspace_overlap=float(overlap),
                left_pcs_fraction_right_variance=float(left_on_right / right_values.sum()),
                right_pcs_fraction_left_variance=float(right_on_left / left_values.sum()),
                left_pcs_relative_to_right_best=float(left_on_right / right_values[:k].sum()),
                right_pcs_relative_to_left_best=float(right_on_left / left_values[:k].sum())))
    pooled_mean = moments['Pooled'][0]
    between = np.mean([(shared_pc1 @ (moments[label][0] - pooled_mean)) ** 2 for label in DATASETS.values()])
    return metrics, directions, float(between / systems['Pooled'][0][0])


def read_probe_sources(store, region_id, cell_id):
    cohorts, predictions, differences, coverage = {}, {}, [], []
    for task, aid in [('brain_region', region_id), ('cell_type', cell_id)]:
        manifest = store.read('analyses', aid)
        if manifest['recipe']['operation'] != 'four_model_cross_dataset_decoding_v1':
            raise ValueError('Expected an existing four-model transfer analysis')
        folder = store.path('analyses', aid)
        if task == 'brain_region':
            classes = json.loads((folder / 'index.json').read_text()).get('shared_visual_regions', [])
            if len(classes) != 5:
                raise ValueError('Region transfer must use the same five shared visual areas')
        records, by_task = {}, {}
        with (folder / 'predictions.csv').open() as stream:
            for row in csv.DictReader(stream):
                if row['task'] != task:
                    continue
                uid = row['unit_uid']
                record = {key: row[key] for key in ['animal', 'target', 'true_label']}
                if uid in records and records[uid] != record:
                    raise ValueError('Conflicting saved biological labels')
                records[uid] = record
                by_task.setdefault((row['source'], row['target']), {})[uid] = row
        cohorts[task], predictions[task] = records, by_task
        with (folder / 'paired_differences.csv').open() as stream:
            differences.extend(row for row in csv.DictReader(stream) if row['task'] == task
                               and row['baseline'] in MODEL_ORDER)
        for dataset in sorted({row['target'] for row in records.values()}):
            selected = [row for row in records.values() if row['target'] == dataset]
            for label in sorted({row['true_label'] for row in selected}):
                members = [row for row in selected if row['true_label'] == label]
                coverage.append(dict(task=task, dataset=DATASETS[dataset], label=label, neurons=len(members),
                                     animals=len({row['animal'] for row in members})))
    return cohorts, predictions, differences, coverage


def probe_directions(x, rows, cohorts, predictions, model_name):
    """Reproduce saved source-only probes; compare directions only within this encoder."""
    results = []
    for task, saved in cohorts.items():
        models, selections, labels = {}, {}, {}
        classes = sorted({row['true_label'] for row in saved.values()})
        datasets = [ds for ds in DATASETS if any(row['target'] == ds for row in saved.values())]
        for dataset in datasets:
            selection = np.array([i for i, row in enumerate(rows) if row['unit_uid'] in saved
                                  and row['dataset_id'] == dataset])
            if len(selection) != sum(row['target'] == dataset for row in saved.values()):
                raise ValueError('Missing biological cohort neurons')
            labels[dataset] = np.array([saved[rows[i]['unit_uid']]['true_label'] for i in selection])
            for i in selection:
                old = saved[rows[i]['unit_uid']]
                if (old['animal'], old['target']) != (rows[i]['subject_uid'], rows[i]['dataset_id']):
                    raise ValueError('Biological cohort annotations changed')
            models[dataset] = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto',
                priors=np.full(len(classes), 1 / len(classes))).fit(x[selection], labels[dataset])
            if list(models[dataset].classes_) != classes:
                raise ValueError('Inconsistent label order')
            selections[dataset] = selection
        for (source, target), saved_predictions in predictions[task].items():
            selected = selections[target]
            expected = np.array([saved_predictions[rows[i]['unit_uid']][model_name] for i in selected])
            np.testing.assert_array_equal(models[source].predict(x[selected]), expected)
        for left, right in itertools.combinations(datasets, 2):
            a, b = models[left].coef_, models[right].coef_
            if len(classes) == 2:
                cosine = float(np.dot(a[0], b[0]) / (np.linalg.norm(a) * np.linalg.norm(b)))
                overlap = cosine ** 2
            else:
                compared = compare_weights(a, b)
                cosine, overlap = compared['mean_cosine'], compared['subspace_overlap']
            results.append(dict(task=task, pair=f'{DATASETS[left]}–{DATASETS[right]}',
                labels=';'.join(classes), mean_direction_cosine=cosine, subspace_overlap=overlap))
    return results


def plot_summary(folder, geometry, pca, probes):
    import matplotlib.pyplot as plt

    groups = ['Pooled', *DATASETS.values()]
    group_labels = ['Combined', *DATASETS.values()]
    for family, names in enumerate([MODEL_ORDER[:2], MODEL_ORDER[2:]]):
        fig = plt.figure(figsize=(17.5, 10), layout='constrained')
        grid = fig.add_gridspec(2, 6)
        axes = [fig.add_subplot(grid[0, 2 * column:2 * column + 2]) for column in range(3)]
        axes.extend([fig.add_subplot(grid[1, :3]), fig.add_subplot(grid[1, 3:])])
        title = 'Local E10' if family == 0 else 'Transferred E30 / E29'
        fig.suptitle(f'{title} · embedding shape and direction alignment', fontsize=17)
        for column, (metric, panel_title, ylabel) in enumerate([
            ('rms_spread', 'A  Cloud spread', 'RMS distance from group mean'),
            ('pooled_pc1_variance_fraction', 'B  Variance along pooled PC1', 'Variance within each group (%)'),
            ('pcs_for_90_percent', 'C  PCs needed for 90% variance', 'Number of principal components')]):
            ax = axes[column]
            for j, name in enumerate(names):
                rows = [next(r for r in geometry if r['model'] == name and r['dataset'] == group) for group in groups]
                values = [row[metric] * (100 if column == 1 else 1) for row in rows]
                bars = ax.bar(np.arange(4) + (j - .5) * .36, values, width=.34,
                              color=COLORS[2 * family + j], label='NuCLR' if j == 0 else 'NuCLR-RD')
                ax.bar_label(bars, fmt='%.0f' if column == 2 else '%.1f', padding=3, fontsize=9)
            ax.set(title=panel_title, ylabel=ylabel, xticks=range(4), xticklabels=group_labels)
            ax.margins(y=.18)
            if column == 0:
                ax.legend(frameon=False)
        ax = axes[3]
        for j, name in enumerate(names):
            counts = sorted({r['components'] for r in pca if r['model'] == name})
            values = [100 * np.mean([r['subspace_overlap'] for r in pca
                                    if r['model'] == name and r['components'] == k]) for k in counts]
            ax.plot(counts, values, 'o-', color=COLORS[2 * family + j], linewidth=2,
                    label='NuCLR' if j == 0 else 'NuCLR-RD')
        ax.set(title='D  Shared PCA directions across datasets', xlabel='Top k PCs from each dataset',
               ylabel='Subspace overlap (%)', ylim=(0, 102), xscale='log',
               xticks=[1, 2, 5, 10, 20, 50], xticklabels=[1, 2, 5, 10, 20, 50])
        ax.legend(frameon=False)
        ax = axes[4]
        pairs = [('brain_region', pair) for pair in ['VB–VC', 'VB–IBL', 'VC–IBL']] + [('cell_type', 'VB–VC')]
        for j, name in enumerate(names):
            values = [next(r['mean_direction_cosine'] for r in probes if r['model'] == name
                           and (r['task'], r['pair']) == pair) for pair in pairs]
            bars = ax.bar(np.arange(4) + (j - .5) * .36, values, width=.34, color=COLORS[2 * family + j])
            ax.bar_label(bars, fmt='%.2f', padding=3, fontsize=9)
        ax.set(title='E  Biological readout directions', ylabel='Signed cosine of matching readouts',
               xticks=range(4), xticklabels=['Region\nVB–VC', 'Region\nVB–IBL', 'Region\nVC–IBL', 'Sst/Vip\nVB–VC'],
               ylim=(-.15, 1.03))
        ax.axhline(0, color='#888888', linewidth=.8)
        for ax in axes:
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='y', alpha=.12)
            ax.set_axisbelow(True)
        fig.savefig(folder / ('local_e10_summary.png' if family == 0 else 'transferred_e30_e29_summary.png'),
                    dpi=200, facecolor='white')
        plt.close(fig)


def render_pca_alignment(store, source_analysis):
    """Render panels A–E from verified saved tables without refitting any analysis."""
    source = store.read('analyses', source_analysis)
    if source['recipe']['operation'] != 'matched_pca_and_biological_alignment_v1':
        raise ValueError('Use the saved matched PCA and biological alignment analysis')
    folder = store.path('analyses', source_analysis)
    index = json.loads((folder / 'index.json').read_text())
    recipe = dict(operation='pca_alignment_figures_v1', source_analysis=source_analysis,
        panels=['cloud_spread', 'pooled_pc1_variance', 'pcs_for_90_percent',
                'pca_subspace_overlap', 'biological_readout_directions'],
        implementation=implementation_stamp())
    with store.build('analyses', recipe, 'Embedding shape and direction alignment: panels A–E',
                     [dict(kind='analyses', id=source_analysis)]) as (stage, aid):
        if stage is None:
            return aid
        tables = []
        for filename, strings in [('geometry.csv', {'model', 'dataset'}),
                                  ('pca_alignment.csv', {'model', 'pair'}),
                                  ('probe_directions.csv', {'model', 'task', 'pair', 'labels'})]:
            with (folder / filename).open() as stream:
                tables.append([{key: value if key in strings else float(value) for key, value in row.items()}
                               for row in csv.DictReader(stream)])
        plot_summary(stage, *tables)
        write_json(stage / 'index.json', dict(source_analysis=source_analysis, models=index['models'],
            geometry_neurons=index['geometry_neurons'], cohort_note=index['cohort_note'],
            plots=['local_e10_summary.png', 'transferred_e30_e29_summary.png'], panels=recipe['panels']))
    return aid


def analyze_pca_alignment(store, spectrum_id, region_id, cell_id):
    spectrum_manifest = store.read('analyses', spectrum_id)
    if spectrum_manifest['recipe']['operation'] != 'matched_embedding_scale_rankme_v1':
        raise ValueError('Use the matched embedding spectrum analysis')
    models = {name: spectrum_manifest['recipe']['models'][name] for name in MODEL_ORDER}
    similarity = store.read('analyses', spectrum_manifest['recipe']['source_analysis'])
    separation = similarity['recipe']['source_analysis']
    store.read('analyses', separation)
    saved = {}
    with (store.path('analyses', separation) / 'predictions.csv').open() as stream:
        for row in csv.DictReader(stream):
            if row['model'] == MODEL_ORDER[0] and row['cohort'] == 'Shared visual areas':
                if row['unit_uid'] in saved:
                    raise ValueError('Duplicate geometry neuron')
                saved[row['unit_uid']] = row
    cohorts, predictions, differences, coverage = read_probe_sources(store, region_id, cell_id)
    for aid in [region_id, cell_id]:
        if store.read('analyses', aid, verify=False)['recipe']['models'] != models:
            raise ValueError('Geometry and biological results use different checkpoints')
    wanted = set(saved).union(*(set(records) for records in cohorts.values()))
    recipe = dict(operation='matched_pca_and_biological_alignment_v1', models=models,
        source_spectrum=spectrum_id, source_region_transfer=region_id, source_cell_transfer=cell_id,
        geometry='Exact 4320-neuron shared visual-area cohort, balanced area counts across datasets',
        pca='Own-dataset centering and raw-coordinate PCA; pooled PC1 uses one global mean; no feature scaling',
        alignment='Mean squared principal-angle cosine for top k subspaces, equal average across 3 dataset pairs',
        components=[1, 2, 3, 5, 10, 20, 30, 50],
        probes='Refit saved source-only equal-prior auto-shrinkage LDA; require exact saved prediction reproduction; '
               'matching multiclass score contrasts or signed Vip-versus-Sst binary coefficient',
        cohorts='Geometry: matched 4320 visual neurons. Region probes: all neurons in five shared visual areas. '
                'Cell probes: all saved Sst/Vip neurons, no region restriction; VB optotagging versus VC LOLCAT.',
        interpretation='Within-model cross-dataset axes only; never compare raw coordinates between pretrained models. '
                       'PCA and direction cosines are descriptive; transfer intervals reuse target-animal bootstrap.',
        implementation=implementation_stamp())
    parents = [dict(kind='analyses', id=aid) for aid in [spectrum_id, region_id, cell_id]]
    with store.build('analyses', recipe, 'Shape, shared PCA directions, and biological transfer', parents) as (stage, aid):
        if stage is None:
            return aid
        geometry, pca_rows, probes, pc1_offsets = [], [], [], []
        reference = None
        for model_number, (name, collection) in enumerate(models.items()):
            print(f'PCA and biological readouts: {name}', flush=True)
            x, rows = load_unit_means(store, [collection], max_rows=len(wanted),
                                     row_filter=lambda row: row['unit_uid'] in wanted)
            if reference is None:
                reference = rows
                if {row['unit_uid'] for row in rows} != wanted:
                    raise ValueError('Missing requested neurons')
                selected = np.array([i for i, row in enumerate(rows) if row['unit_uid'] in saved])
                datasets = np.array([row['dataset_id'] for row in rows])
                for i in selected:
                    old = saved[rows[i]['unit_uid']]
                    if (old['animal'], old['dataset']) != (rows[i]['subject_uid'], rows[i]['dataset_id']):
                        raise ValueError('Geometry annotations changed')
            else:
                x = x[matched_order(reference, rows)]
            if x.shape[1] != (255 if model_number % 2 else 256):
                raise ValueError('Unexpected representation dimensions')
            x = x.astype(np.float64)
            metrics, directions, offset = pca_geometry(dataset_moments(x[selected], datasets[selected]))
            geometry.extend(dict(model=name, **row) for row in metrics)
            pca_rows.extend(dict(model=name, **row) for row in directions)
            pc1_offsets.append(dict(model=name, fraction_pc1_variance_between_dataset_means=offset))
            results = probe_directions(x, reference, cohorts, predictions, name)
            probes.extend(dict(model=name, **row) for row in results)
            print('  PC1 variance:', {row['dataset']: round(row['pooled_pc1_variance_fraction'], 3) for row in metrics}, flush=True)
            print('  Top-10 PCA overlap:', {row['pair']: round(row['subspace_overlap'], 3)
                                             for row in directions if row['components'] == 10}, flush=True)
            print('  Probe cosine:', {(row['task'], row['pair']): round(row['mean_direction_cosine'], 3)
                                       for row in results}, flush=True)
        for filename, table in [('geometry.csv', geometry), ('pca_alignment.csv', pca_rows),
                                ('probe_directions.csv', probes), ('pc1_dataset_offsets.csv', pc1_offsets),
                                ('transfer_changes.csv', differences), ('probe_cohorts.csv', coverage)]:
            with (stage / filename).open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
        plot_summary(stage, geometry, pca_rows, probes)
        write_json(stage / 'index.json', dict(models=models, geometry_neurons=len(saved),
            plots=['local_e10_summary.png', 'transferred_e30_e29_summary.png'],
            cohort_note=recipe['cohorts'],
            caveats=['PC1 fractions use within-group variance, not squared distance from the global mean.',
                'PCA overlap averages dataset pairs equally and is descriptive for the selected cohort.',
                'Low-dimensional clouds or nuisance signals can align without shared biological information.',
                'Probe weights depend on covariance and regularization; signed cosines are not unique encoding axes.',
                'Cell labels have different provenance; VB has only 44 labeled Vip neurons across 10 animals.',
                'Transfer holds target labels out of probe fitting, not target data out of encoder pretraining.',
                'Transfer intervals resample target animals conditional on the fitted source probe.',
                'Local and transferred runs differ in training settings; E30 and E29 differ by one epoch.']))
    return aid
