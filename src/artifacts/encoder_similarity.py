"""Compare independently trained encoders on exactly matched neurons."""

from collections import Counter
import csv
import json
from pathlib import Path
import re

import h5py
import numpy as np
from scipy.stats import spearmanr

from .store import ArtifactStore, digest, file_digest, write_json


DATASET_LABELS = {'ibl_brain_wide_bench_2026': 'IBL', 'allen_visual_behavior': 'VB'}
COHORT_LABELS = {'all': 'All regions', 'visual': 'Visual cortex', 'nonvisual_cortex': 'Non-visual neocortex',
                 'other_cortex': 'Other cortical structures', 'subcortical': 'Subcortical gray matter'}


def visual_area(region):
    if not region.startswith('VIS') or region.startswith('VISC'):
        return None
    return re.sub(r'^(VIS[a-z]*)(?:1|2/3|4|5|6a|6b)$', r'\1', region)


def atlas_cohort_mapping(atlas_file, cohort):
    """Use atlas ancestry, excluding non-gray labels and the original visual cohort."""
    if cohort not in COHORT_LABELS or cohort in ('all', 'visual'):
        raise ValueError('Expected a non-visual cohort')
    with Path(atlas_file).open() as stream:
        atlas = list(csv.DictReader(stream))
    ids = {r['acronym']: r['id'] for r in atlas}
    mapping = {}
    for row in atlas:
        region = row['acronym']
        ancestry = row['structure_id_path'].strip('/').split('/')
        area = None
        if not visual_area(region) and ids['grey'] in ancestry:
            isocortex = ids['Isocortex'] in ancestry
            cortex = ids['CTX'] in ancestry
            selected = ((cohort == 'nonvisual_cortex' and isocortex) or
                        (cohort == 'other_cortex' and cortex and not isocortex) or
                        (cohort == 'subcortical' and not cortex))
            if selected:
                # Strip layers only in neocortex: CA1 and CENT2 are distinct regions.
                area = re.sub(r'(?:1|2/3|4|5|6a|6b)$', '', region) if isocortex else region
        mapping[region] = area
    return mapping


def matched_embeddings(store, collection_ids, area_mapping=None, *,
                       dataset_id='ibl_brain_wide_bench_2026', all_regions=False):
    """Validate consumed payloads and require identical neurons and pooling windows."""
    if len(collection_ids) < 2 or dataset_id not in DATASET_LABELS:
        raise ValueError('Expected at least two encoder collections and a supported evaluation dataset')
    if all_regions and area_mapping is not None:
        raise ValueError('All-region selection cannot also use a cohort mapping')
    manifests = [store.read('collections', cid, verify=False) for cid in collection_ids]
    recipes = [{k: v for k, v in m['recipe'].items() if k != 'checkpoint_id'} for m in manifests]
    if any(recipe != recipes[0] for recipe in recipes[1:]):
        raise ValueError('Collection inputs or inference settings differ')
    matrices, reference, pooling_reference = [], None, None
    for cid, manifest in zip(collection_ids, manifests):
        root = store.path('collections', cid)

        def checked_file(relative):
            path = root / relative
            if file_digest(path) != manifest['files'][relative]:
                raise ValueError(f'Corrupt collection payload: {path}')
            return path

        index = json.loads(checked_file('index.json').read_text())
        rows, arrays, pooling = [], [], []
        for session in index['sessions']:
            if session['dataset_id'] != dataset_id:
                continue
            shard = session['shard']
            metadata = json.loads(checked_file(f'{shard}/units.json').read_text())
            bounds = json.loads(checked_file(f'{shard}/windows.json').read_text())
            if len(metadata) != session['units'] or len(bounds) != session['windows']:
                raise ValueError('Invalid session population or window count')
            if any(r['session_id'] != session['session_id'] or
                   r['dataset_id'] != session['dataset_id'] for r in metadata):
                raise ValueError('Incorrect session metadata')
            areas = [r['brain_region'] if all_regions else
                     visual_area(r['brain_region']) if area_mapping is None
                     else area_mapping[r['brain_region']] for r in metadata]
            selected = [i for i, r in enumerate(metadata) if areas[i] and r['firing_rate_hz'] > 0]
            if not selected:
                continue
            pooling.append(dict(session=session['session_id'], windows=digest(bounds)))
            with h5py.File(checked_file(f'{shard}/embeddings.h5'), 'r') as handle:
                values = handle['unit_mean'][selected]
                counts = handle['observation_count'][selected]
            if values.shape != (len(selected), index['dimension']) or not np.isfinite(values).all():
                raise ValueError('Invalid embedding matrix')
            if not np.all(counts == len(bounds)):
                raise ValueError('Incomplete window averaging')
            arrays.append(values.astype(np.float64))
            rows.extend(dict(metadata[i], area=areas[i]) for i in selected)
        if not rows or len({r['unit_uid'] for r in rows}) != len(rows):
            raise ValueError('Missing or duplicate neurons')
        if reference is not None and (rows != reference or pooling != pooling_reference):
            raise ValueError('Neuron identities, metadata, ordering, or time windows differ')
        reference, pooling_reference = rows, pooling
        matrices.append(np.concatenate(arrays))
    return matrices, reference, dict(neurons=digest(reference), windows=digest(pooling_reference))


def center_groups(values, groups):
    result = np.asarray(values, dtype=np.float64).copy()
    for group in np.unique(groups):
        selected = groups == group
        result[selected] -= result[selected].mean(axis=0)
    return result


def residualize(values, groups, rates=None):
    """Remove group means and optionally a shared cubic trend in log1p firing rate."""
    result = center_groups(values, groups)
    if rates is not None:
        rate = np.log1p(rates)
        if np.std(rate) > 0:
            rate = (rate - rate.mean()) / rate.std()
            design = center_groups(np.column_stack([rate ** p for p in (1, 2, 3)]), groups)
            result -= design @ np.linalg.lstsq(design, result, rcond=None)[0]
    return result


def linear_cka(x, y):
    """Biased linear CKA, invariant to independent rotations and uniform scaling."""
    x, y = x - x.mean(axis=0), y - y.mean(axis=0)
    denominator = np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)
    if denominator <= np.finfo(float).tiny:
        raise ValueError('CKA is undefined for a constant representation')
    return float(np.linalg.norm(x.T @ y) ** 2 / denominator)


def shuffle_comparison(x, y, groups, repeats, rng):
    x, y = x - x.mean(axis=0), y - y.mean(axis=0)
    denominator = np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)
    if denominator <= np.finfo(float).tiny:
        raise ValueError('CKA is undefined for a constant representation')
    blocks = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    controls = []
    for _ in range(repeats):
        order = np.arange(len(x))
        for block in blocks:
            order[block] = rng.permutation(block)
        controls.append(float(np.linalg.norm(x.T @ y[order]) ** 2 / denominator))
    return dict(cka=linear_cka(x, y),
                shuffle_mean=float(np.mean(controls)), shuffle_min=float(min(controls)),
                shuffle_max=float(max(controls)))


def distance_comparison(x, y, count, rng):
    """Sample distinct-neuron pairs with replacement; no independent-pair inference."""
    left = rng.integers(len(x), size=count)
    right = (left + rng.integers(1, len(x), size=count)) % len(x)
    distances = []
    for values in (x, y):
        distances.append(np.concatenate([
            np.linalg.norm(values[left[i:i+1000]] - values[right[i:i+1000]], axis=1)
            for i in range(0, count, 1000)]))
    return distances, float(spearmanr(*distances).statistic)


def plot_comparison(output, metrics, distances, rho, cohort='visual', max_regions=20,
                    dataset_id='ibl_brain_wide_bench_2026'):
    import matplotlib.pyplot as plt

    all_areas = [r for r in metrics if r['scope'] == 'area']
    per_area = sorted(sorted(all_areas, key=lambda r: -r['neurons'])[:max_regions], key=lambda r: r['area'])
    fig, axes = plt.subplots(1, 3, figsize=(17, max(5.7, 1.6 + .27 * len(per_area))), layout='constrained')
    overall = [r for r in metrics if r['scope'] == 'overall']
    labels = ['All neurons', 'Area means\nremoved', 'Recording × area\nmeans removed',
              'Recording × area\nand rate adjusted']
    for i, (row, label) in enumerate(zip(overall, labels)):
        axes[0].barh(i, row['cka'], color='#286d9e', height=.56)
        axes[0].plot(row['shuffle_mean'], i, 'o', color='#e18d3c', markersize=6,
                     label='Shuffled neuron identity' if i == 0 else None)
        axes[0].hlines(i, row['shuffle_min'], row['shuffle_max'], color='#e18d3c', linewidth=2)
        axes[0].text(row['cka'] + .015, i, f"{row['cka']:.3f}", va='center', fontsize=10)
    axes[0].set(yticks=range(len(labels)), yticklabels=labels, xlim=(0, 1.12),
                xlabel='Linear CKA', title='Matched embedding geometry')
    axes[0].invert_yaxis()
    axes[0].legend(frameon=False, fontsize=8, loc='lower right')
    for i, row in enumerate(per_area):
        axes[1].barh(i, row['cka'], color='#438b7b', height=.65)
        axes[1].plot(row['shuffle_mean'], i, 'o', color='#e18d3c', markersize=5)
        axes[1].text(row['cka'] + .015, i, f"{row['cka']:.3f}", va='center', fontsize=9)
    axes[1].set(yticks=range(len(per_area)),
                yticklabels=[f"{r['area']} (n={r['neurons']})" for r in per_area],
                xlim=(0, 1.12), xlabel='Linear CKA',
                title='Within each region' if len(all_areas) <= max_regions else f'{max_regions} largest eligible regions')
    axes[1].invert_yaxis()
    normalized = [d / np.median(d) for d in distances]
    density = axes[2].hexbin(*normalized, gridsize=45, mincnt=1, bins='log', cmap='Blues')
    axes[2].set(xlabel='VB-only distance / median', ylabel='VC-only distance / median',
                title=f'Neuron-pair distances · Spearman ρ = {rho:.3f}')
    fig.colorbar(density, ax=axes[2], label='Sampled pairs', shrink=.75)
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f'VB-only vs VC-only NuCLR · E10 · {DATASET_LABELS[dataset_id]} '
                 f'{COHORT_LABELS[cohort].lower()}', fontsize=15)
    fig.savefig(output / 'embedding_similarity.png', dpi=180, facecolor='white')
    plt.close(fig)


def compare_encoders(config):
    output = Path(config['output'])
    if output.exists():
        raise FileExistsError(f'Use a new output directory: {output}')
    repeats, pair_count = config['shuffle_repeats'], config['distance_pairs']
    if repeats < 1 or pair_count < 2:
        raise ValueError('Positive shuffle count and at least two distance pairs are required')
    store = ArtifactStore(config['store'])
    ids = [config['vb_collection'], config['vc_collection']]
    dataset_id = config.get('dataset_id', 'ibl_brain_wide_bench_2026')
    cohort = config.get('cohort', 'visual')
    if dataset_id not in DATASET_LABELS or cohort not in COHORT_LABELS:
        raise ValueError('Unknown evaluation dataset or anatomical cohort')
    mapping = None if cohort in ('all', 'visual') else atlas_cohort_mapping(config['atlas_file'], cohort)
    (x, y), rows, identities = matched_embeddings(store, ids, mapping,
        dataset_id=dataset_id, all_regions=cohort == 'all')
    if len(rows) < 3:
        raise ValueError('At least three matched neurons are required')
    print(f'{DATASET_LABELS[dataset_id]} {COHORT_LABELS[cohort].lower()}: '
          f'matched {len(rows):,} neurons, {x.shape[1]}/{y.shape[1]} dimensions', flush=True)
    areas = np.array([r['area'] for r in rows])
    local = np.array([r['session_uid'] + '|' + r['area'] for r in rows])
    rates = np.array([r['firing_rate_hz'] for r in rows])
    global_group = np.zeros(len(rows), dtype=int)
    rng = np.random.default_rng(config['seed'])
    metrics = []
    for adjustment, groups, remove_rate in (
            ('none', global_group, False), ('area', areas, False),
            ('recording_area', local, False), ('recording_area_rate', local, True)):
        a, b = [residualize(v, groups, rates if remove_rate else None) for v in (x, y)]
        metric = dict(scope='overall', area='all', adjustment=adjustment, neurons=len(rows),
                      **shuffle_comparison(a, b, groups, repeats, rng))
        metrics.append(metric)
        print(f"{adjustment}: CKA={metric['cka']:.4f}, shuffle={metric['shuffle_mean']:.4f}", flush=True)
    for area in sorted(set(areas)):
        selected = areas == area
        animals = {r['subject_uid'] for r, keep in zip(rows, selected) if keep}
        if selected.sum() < config.get('min_area_neurons', 3) or len(animals) < config.get('min_area_animals', 1):
            continue
        metrics.append(dict(scope='area', area=area, adjustment='none', neurons=int(selected.sum()),
                            **shuffle_comparison(x[selected], y[selected],
                                                 np.zeros(selected.sum(), dtype=int), repeats, rng)))
    distances, rho = distance_comparison(x, y, pair_count, rng)
    summary = dict(config=config, identity=identities, dataset_id=dataset_id, cohort=cohort, neurons=len(rows),
                   animals=len({r['subject_uid'] for r in rows}),
                   recordings=len({r['session_uid'] for r in rows}),
                   areas=dict(sorted(Counter(areas).items())), dimensions=[x.shape[1], y.shape[1]],
                   window_seconds=20, aggregation='full-recording arithmetic mean of 20-second windows',
                   selection=('positive firing rate; all source region labels retained without anatomical exclusions'
                              if cohort == 'all' else
                              'positive firing rate, VIS-prefixed atlas labels excluding VISC; cortical layers merged'
                              if cohort == 'visual' else
                              f'positive firing rate; atlas ancestry selects {cohort}; excludes visual cohort and non-gray labels; '
                              'neocortical layers merged, other atlas labels retained'),
                   distance_spearman=rho, metrics=metrics,
                   shuffle='VC neuron identities shuffled within the stated centering groups; '
                           'per-area controls shuffle within that area; no p-values or independent-pair intervals',
                   rate_adjustment='group-centered cubic polynomial in log1p(mean firing rate); descriptive residualization',
                   cka='biased linear CKA; shuffle controls expose finite-sample baseline',
                   method_reference='https://proceedings.mlr.press/v97/kornblith19a.html')
    output.mkdir(parents=True)
    with (output / 'metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    with (output / 'cohort.csv').open('w', newline='') as stream:
        fields = ['unit_uid', 'session_uid', 'subject_uid', 'brain_region', 'area', 'firing_rate_hz']
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / 'summary.json', summary)
    plot_comparison(output, metrics, distances, rho, cohort, config.get('max_plot_regions', 20), dataset_id)
    print(f'Distance Spearman={rho:.4f}; saved {output}', flush=True)
    return summary
