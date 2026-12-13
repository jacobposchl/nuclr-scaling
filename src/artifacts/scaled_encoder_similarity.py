"""Compare single-dataset and scaled NuCLR geometry on matched visual-cortex neurons."""

import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from .encoder_similarity import (
    DATASET_LABELS, distance_comparison, matched_embeddings, residualize, shuffle_comparison,
)
from .store import ArtifactStore, implementation_stamp, write_json


def plot_scaled_similarity(output, metrics, model_names, datasets):
    import matplotlib.pyplot as plt

    labels = [name.replace(' ', '\n', 1) for name in model_names]
    fig, axes = plt.subplots(len(datasets), 2, figsize=(13, 5 * len(datasets)),
                             layout='constrained', squeeze=False)
    for row_axes, dataset in zip(axes, datasets):
        for ax, adjustment, label in zip(row_axes, ('none', 'recording_area_rate'),
                                         ('Raw embeddings', 'Recording, region & rate adjusted')):
            matrix = np.eye(len(model_names))
            for row in metrics:
                if row['dataset_id'] == dataset and row['adjustment'] == adjustment:
                    i, j = model_names.index(row['model_a']), model_names.index(row['model_b'])
                    matrix[i, j] = matrix[j, i] = row['cka']
            display = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=1)
            for i in range(len(model_names)):
                for j in range(len(model_names)):
                    ax.text(j, i, '—' if i == j else f'{matrix[i, j]:.3f}',
                            ha='center', va='center', fontsize=12,
                            color='white' if matrix[i, j] > .65 else 'black')
            ax.set(xticks=range(len(model_names)), xticklabels=labels,
                   yticks=range(len(model_names)), yticklabels=labels,
                   title=f'{DATASET_LABELS[dataset]} · {label}')
            ax.tick_params(length=0)
    fig.colorbar(display, ax=axes, label='Linear CKA', shrink=.8)
    fig.suptitle('NuCLR E10 · Visual-cortex representation similarity', fontsize=17)
    fig.savefig(output / 'scaled_encoder_similarity.png', dpi=180, facecolor='white')
    plt.close(fig)


def compare_scaled_encoders(config):
    output = Path(config['output'])
    if output.exists():
        raise FileExistsError(f'Use a new output directory: {output}')
    models, datasets = config['models'], config['datasets']
    names = [model['name'] for model in models]
    ids = [model['collection_id'] for model in models]
    repeats, pair_count = config['shuffle_repeats'], config['distance_pairs']
    if (len(models) < 2 or len(set(names)) != len(names) or len(set(ids)) != len(ids)
            or not datasets or len(set(datasets)) != len(datasets)
            or any(dataset not in DATASET_LABELS for dataset in datasets)
            or repeats < 1 or pair_count < 2):
        raise ValueError('Expected distinct models/datasets and positive sampling counts')
    store = ArtifactStore(config['store'])
    provenance = []
    for model in models:
        source = store.read('collections', model['collection_id'], verify=False)
        checkpoint_id = source['recipe']['checkpoint_id']
        checkpoint = store.read('checkpoints', checkpoint_id)
        training = checkpoint['recipe']['training']
        if training['family'] != 'NuCLR' or training['completed_epochs'] != 10:
            raise ValueError('Expected original NuCLR E10 checkpoints')
        provenance.append(dict(**model, checkpoint_id=checkpoint_id))
    metrics, distances, cohorts, populations = [], [], [], []
    for dataset in datasets:
        print(f'{DATASET_LABELS[dataset]}: loading all four matched visual-cortex representations', flush=True)
        matrices, rows, identities = matched_embeddings(store, ids, dataset_id=dataset)
        if len(rows) < 3:
            raise ValueError('At least three neurons are required')
        areas = np.array([row['area'] for row in rows])
        groups = np.array([row['session_uid'] + '|' + row['area'] for row in rows])
        rates = np.array([row['firing_rate_hz'] for row in rows])
        animals = len({row['subject_uid'] for row in rows})
        recordings = len({row['session_uid'] for row in rows})
        populations.append(dict(dataset_id=dataset, neurons=len(rows), animals=animals,
            recordings=recordings, identity=identities,
            dimensions={name: matrix.shape[1] for name, matrix in zip(names, matrices)}))
        cohorts.extend(rows)
        pairs = list(combinations(range(len(models)), 2))
        for adjustment, centering_groups, remove_rate in (
                ('none', np.zeros(len(rows), dtype=int), False), ('area', areas, False),
                ('recording_area', groups, False), ('recording_area_rate', groups, True)):
            adjusted = [residualize(matrix, centering_groups, rates if remove_rate else None)
                        for matrix in matrices]
            for i, j in pairs:
                # Each pair sees the same within-group permutations for this adjustment.
                result = shuffle_comparison(adjusted[i], adjusted[j], centering_groups, repeats,
                                            np.random.default_rng(config['seed']))
                metrics.append(dict(dataset_id=dataset, model_a=names[i], model_b=names[j],
                    dimension_a=matrices[i].shape[1], dimension_b=matrices[j].shape[1],
                    adjustment=adjustment, neurons=len(rows), animals=animals, recordings=recordings, **result))
                print(f"  {adjustment}: {names[i]} / {names[j]} CKA={result['cka']:.4f}", flush=True)
        for i, j in pairs:
            # Resetting the generator uses the same sampled neuron pairs for every model comparison.
            _, rho = distance_comparison(matrices[i], matrices[j], pair_count,
                                          np.random.default_rng(config['seed']))
            distances.append(dict(dataset_id=dataset, model_a=names[i], model_b=names[j],
                                  neurons=len(rows), sampled_pairs=pair_count, spearman=rho))
    output.mkdir(parents=True)
    for filename, table in [('metrics.csv', metrics), ('distance_metrics.csv', distances)]:
        with (output / filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    with (output / 'cohorts.csv').open('w', newline='') as stream:
        fields = ['dataset_id', 'unit_uid', 'session_uid', 'subject_uid', 'brain_region', 'area', 'firing_rate_hz']
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(cohorts)
    write_json(output / 'summary.json', dict(config=config, models=provenance, populations=populations,
        implementation=implementation_stamp(),
        selection='Positive-rate VIS-prefixed labels excluding VISC, layers merged; exact same neurons and 20-second pooling windows across models.',
        representation='Full-recording mean embeddings; no dimensionality reduction or embedding rescaling. Linear CKA supports unequal widths.',
        adjustment='Remove recording-by-area means and a shared cubic polynomial in standardized log1p firing rate within each representation.',
        shuffle='Second model neuron identities shuffled within the stated groups; same permutations across model pairs; 20 draws are descriptive controls, not confidence intervals.',
        distance='20,000 sampled neuron pairs shared across all model comparisons within each dataset; raw Euclidean distance Spearman correlation.',
        exposure='VB/VC-only encoders transfer to IBL; scaled encoders include IBL and VB in their pretraining domain. This comparison does not hold those datasets out of scaled-model training.'))
    plot_scaled_similarity(output, metrics, names, datasets)
    print(f'COMPLETED {output}', flush=True)
    return output
