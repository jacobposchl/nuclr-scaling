"""Compare dataset-specific region readouts, animal stability, and direct transfer."""

import csv
import itertools
import json

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score

from .brain_region_decoding import paired_animal_bootstrap
from .checkpoint_decoding import DATASETS
from .collections import load_unit_means
from .rate_variant_comparison import matched_order
from .store import implementation_stamp, write_json


def compare_weights(left, right):
    """Remove the common-score gauge; compare oriented contrasts and row subspaces."""
    left, right = np.asarray(left), np.asarray(right)
    if left.shape != right.shape or left.ndim != 2 or len(left) < 3:
        raise ValueError('Expected matching multiclass coefficient matrices')
    pairs = list(itertools.combinations(range(len(left)), 2))
    a = np.array([left[i] - left[j] for i, j in pairs])
    b = np.array([right[i] - right[j] for i, j in pairs])
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    if np.any(norms <= 0):
        raise ValueError('Undefined direction for a zero class contrast')
    cosine = np.clip(np.einsum('ij,ij->i', a, b) / norms, -1, 1)
    bases = []
    for weights in (left, right):
        _, singular, vectors = np.linalg.svd(weights - weights.mean(axis=0), full_matrices=False)
        rank = int(np.sum(singular > singular[0] * max(weights.shape) * np.finfo(float).eps))
        if rank != len(weights) - 1:
            raise ValueError('Region score subspace has unexpected rank')
        bases.append(vectors[:rank].T)
    principal_cosines = np.clip(np.linalg.svd(bases[0].T @ bases[1], compute_uv=False), 0, 1)
    return dict(cosines=cosine, mean_cosine=float(cosine.mean()),
                angles_degrees=np.degrees(np.arccos(cosine)),
                principal_angles_degrees=np.degrees(np.arccos(principal_cosines)),
                subspace_overlap=float(np.mean(principal_cosines ** 2)))


def animal_halves(labels, groups, repeats=10):
    """Repeated disjoint animal halves, each containing every class."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    animals = np.unique(groups)
    classes = set(labels)
    rng = np.random.default_rng(42)
    result = []
    for _ in range(repeats):
        for attempt in range(1000):
            selected = rng.permutation(animals)[:len(animals) // 2]
            first = np.flatnonzero(np.isin(groups, selected))
            second = np.flatnonzero(~np.isin(groups, selected))
            if set(labels[first]) == classes and set(labels[second]) == classes:
                result.append((first, second))
                break
        else:
            raise ValueError('Cannot form animal halves containing every region')
    return result


def fit_region_readout(x, labels, classes):
    if set(labels) != set(classes):
        raise ValueError('Source fit is missing a shared region')
    model = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto',
                                       priors=np.full(len(classes), 1 / len(classes))).fit(x, labels)
    if list(model.classes_) != list(classes):
        raise ValueError('Classifier class ordering differs')
    return model


def plot_comparison(path, names, similarities, metrics, stability):
    import matplotlib.pyplot as plt

    datasets = list(DATASETS.values())
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), layout='constrained')
    for i, name in enumerate(names):
        cosines = np.eye(3)
        for row in similarities:
            if row['model'] == name:
                a, b = datasets.index(row['dataset_a']), datasets.index(row['dataset_b'])
                cosines[a, b] = cosines[b, a] = row['mean_cosine']
        scores = np.array([[next(row['balanced_accuracy'] for row in metrics if row['model'] == name
                                and row['source'] == source and row['target'] == target)
                            for target in datasets] for source in datasets]) * 100
        for j, (values, cmap, low, high) in enumerate([(cosines, 'coolwarm', -1, 1), (scores, 'Blues', 0, 100)]):
            ax = axes[i, j]
            picture = ax.imshow(values, cmap=cmap, vmin=low, vmax=high)
            for a in range(3):
                for b in range(3):
                    label = f'{values[a, b]:.2f}' if j == 0 else f'{values[a, b]:.1f}%'
                    ax.text(b, a, label, ha='center', va='center', fontsize=13,
                            color='white' if (abs(values[a, b]) > .65 if j == 0 else values[a, b] > 60) else 'black')
            ax.set(xticks=range(3), xticklabels=datasets, yticks=range(3), yticklabels=datasets,
                   xlabel='Dataset' if j == 0 else 'Test dataset',
                   ylabel='Dataset' if j == 0 else 'Probe training dataset',
                   title=f'{name}\n' + ('Mean contrast-direction cosine' if j == 0 else 'Region decoding · chance 20%'))
            fig.colorbar(picture, ax=ax, shrink=.75)
        ax = axes[i, 2]
        for j, dataset in enumerate(datasets):
            values = [row['mean_cosine'] for row in stability if row['model'] == name and row['dataset'] == dataset]
            ax.scatter(np.full(len(values), j) + np.linspace(-.08, .08, len(values)), values,
                       color='#386cb0' if i == 0 else '#1b9e77', s=28, alpha=.7)
            ax.plot([j - .18, j + .18], [np.mean(values)] * 2, color='black', linewidth=2)
        ax.set(xticks=range(3), xticklabels=datasets, ylim=(-1, 1), ylabel='Mean contrast-direction cosine',
               title=f'{name}\nWithin-dataset stability · disjoint animal halves')
        ax.axhline(0, color='#999999', linewidth=.8, linestyle='--')
        ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(path, dpi=180, facecolor='white', bbox_inches='tight')
    plt.close(fig)


def plot_contrasts(path, names, contrasts):
    import matplotlib.pyplot as plt

    pairs = [('VB', 'VC'), ('VB', 'IBL'), ('VC', 'IBL')]
    labels = list(dict.fromkeys(row['contrast'] for row in contrasts))
    fig, axes = plt.subplots(1, 2, figsize=(12, 8), layout='constrained')
    for ax, name in zip(axes, names):
        values = np.array([[next(row['cosine'] for row in contrasts if row['model'] == name
                                and (row['dataset_a'], row['dataset_b']) == pair and row['contrast'] == label)
                            for pair in pairs] for label in labels])
        pic = ax.imshow(values, cmap='coolwarm', vmin=-1, vmax=1, aspect='auto')
        for i in range(len(labels)):
            for j in range(3):
                ax.text(j, i, f'{values[i, j]:.2f}', ha='center', va='center',
                        color='white' if abs(values[i, j]) > .65 else 'black')
        ax.set(xticks=range(3), xticklabels=[f'{a}–{b}' for a, b in pairs],
               yticks=range(len(labels)), yticklabels=labels, title=name)
        fig.colorbar(pic, ax=ax, label='Signed cosine', shrink=.7)
    fig.savefig(path, dpi=180, facecolor='white', bbox_inches='tight')
    plt.close(fig)


def analyze_region_directions(store, source_decoding, repeats=10):
    source = store.read('analyses', source_decoding)
    source_dir = store.path('analyses', source_decoding)
    index = json.loads((source_dir / 'index.json').read_text())
    classes = index.get('shared_visual_regions')
    if not classes or len(classes) != 5 or source['recipe']['tasks'] != ['brain_region']:
        raise ValueError('Use the five-shared-region decoding analysis')
    collections = source['recipe']['models']
    names = list(collections)
    if len(names) != 2:
        raise ValueError('Expected two pretrained models')
    with (source_dir / 'predictions.csv').open() as stream:
        saved = list(csv.DictReader(stream))
    saved_by_model = {name: {r['unit_uid']: r for r in saved if r['model'] == name} for name in names}
    wanted = set(saved_by_model[names[0]])
    if not wanted or any(set(values) != wanted for values in saved_by_model.values()):
        raise ValueError('Saved model cohorts differ')
    recipe = dict(operation='shared_region_readout_directions_v1', source_decoding=source_decoding,
        models=collections, classes=classes, classifier=source['recipe']['classification'],
        directions='Signed cosine of corresponding class-score differences, full-source LDA fits',
        subspace='Mean squared cosine of principal angles between class-centered coefficient row spaces',
        stability=f'{repeats} repeated disjoint animal halves, every class in both halves, seed42',
        transfer='Full-source model including intercept, no target refit or normalization',
        diagonal='Reuse verified animal-held-out predictions from source analysis',
        uncertainty='2000 paired target-animal bootstrap draws on fixed predictions',
        representation='Original unscaled encoder coordinates; comparisons only within each encoder',
        implementation=implementation_stamp())
    with store.build('analyses', recipe, 'Shared region directions and cross-dataset transfer',
                     [dict(kind='analyses', id=source_decoding)]) as (stage, aid):
        if stage is None:
            return aid
        similarities, contrasts, stability, metrics, prediction_rows, differences = [], [], [], [], [], []
        weights, transfer_predictions, reference, selections, splits = {}, {}, None, None, {}
        pair_indices = list(itertools.combinations(range(len(classes)), 2))
        for model_number, (name, collection) in enumerate(collections.items()):
            x, rows = load_unit_means(store, [collection], max_rows=50000, row_filter=lambda row: row['unit_uid'] in wanted)
            if reference is None:
                reference = rows
                if {row['unit_uid'] for row in rows} != wanted:
                    raise ValueError('Collection is missing saved decoding neurons')
                selections = {label: np.array([i for i, row in enumerate(rows) if row['dataset_id'] == dataset])
                              for dataset, label in DATASETS.items()}
                y = np.array([saved_by_model[names[0]][row['unit_uid']]['true_label'] for row in rows])
                groups = np.array([row['subject_uid'] for row in rows])
                for label, selected in selections.items():
                    splits[label] = animal_halves(y[selected], groups[selected], repeats)
                for a, b in itertools.combinations(selections, 2):
                    if set(groups[selections[a]]) & set(groups[selections[b]]):
                        raise ValueError('Cross-dataset animals overlap')
            else:
                x = x[matched_order(reference, rows)]
            if not np.isfinite(x).all():
                raise ValueError('Nonfinite embeddings')
            x = x.astype(np.float64)
            for row in reference:
                previous = saved_by_model[names[0]][row['unit_uid']]
                current = saved_by_model[name][row['unit_uid']]
                for field in ['true_label', 'fold', 'animal', 'dataset', 'source_region']:
                    if previous[field] != current[field]:
                        raise ValueError(f'Saved cohorts differ in {field}')
                if (current['animal'] != row['subject_uid'] or current['dataset'] != row['dataset_id']
                        or current['source_region'] != row['brain_region']):
                    raise ValueError('Saved predictions do not match collection metadata')
            models, centroid_weights = {}, {}
            for dataset, selected in selections.items():
                print(f'FIT {name} {dataset}: full readout + {repeats} disjoint-animal stability splits', flush=True)
                values, labels = x[selected], y[selected]
                models[dataset] = fit_region_readout(values, labels, classes)
                centroid_weights[dataset] = np.array([values[labels == label].mean(0) for label in classes])
                half_weights = []
                for repeat, (a, b) in enumerate(splits[dataset]):
                    first = fit_region_readout(values[a], labels[a], classes)
                    second = fit_region_readout(values[b], labels[b], classes)
                    result = compare_weights(first.coef_, second.coef_)
                    stability.append(dict(model=name, dataset=dataset, repeat=repeat,
                        mean_cosine=result['mean_cosine'], subspace_overlap=result['subspace_overlap'],
                        neurons_a=len(a), neurons_b=len(b),
                        animals_a=len(set(groups[selected][a])), animals_b=len(set(groups[selected][b]))))
                    half_weights.append([first.coef_, second.coef_])
                weights[f'model_{model_number}_{dataset}_coefficients'] = models[dataset].coef_
                weights[f'model_{model_number}_{dataset}_intercepts'] = models[dataset].intercept_
                weights[f'model_{model_number}_{dataset}_half_coefficients'] = np.array(half_weights)
            for a, b in itertools.combinations(selections, 2):
                result = compare_weights(models[a].coef_, models[b].coef_)
                means = compare_weights(centroid_weights[a], centroid_weights[b])
                record = dict(model=name, dataset_a=a, dataset_b=b, mean_cosine=result['mean_cosine'],
                    min_cosine=float(result['cosines'].min()), max_cosine=float(result['cosines'].max()),
                    mean_angle_degrees=float(result['angles_degrees'].mean()),
                    subspace_overlap=result['subspace_overlap'], centroid_contrast_cosine=means['mean_cosine'])
                record.update({f'principal_angle_{i+1}': float(value)
                               for i, value in enumerate(result['principal_angles_degrees'])})
                similarities.append(record)
                print(json.dumps(record), flush=True)
                for k, (i, j) in enumerate(pair_indices):
                    contrasts.append(dict(model=name, dataset_a=a, dataset_b=b,
                        contrast=f'{classes[i]} − {classes[j]}', cosine=float(result['cosines'][k]),
                        angle_degrees=float(result['angles_degrees'][k]),
                        centroid_cosine=float(means['cosines'][k])))
            transfer_predictions[name] = {}
            for source_dataset, model in models.items():
                for target, selected in selections.items():
                    if source_dataset == target:
                        predicted = np.array([saved_by_model[name][reference[i]['unit_uid']]['predicted'] for i in selected])
                    else:
                        predicted = model.predict(x[selected])
                    transfer_predictions[name][source_dataset, target] = predicted
                    record = dict(model=name, source=source_dataset, target=target,
                        evaluation='five_animal_folds' if source_dataset == target else 'cross_dataset_no_refit',
                        neurons=len(selected), animals=len(set(groups[selected])),
                        balanced_accuracy=float(balanced_accuracy_score(y[selected], predicted)))
                    metrics.append(record)
                    print(json.dumps(record), flush=True)
                    prediction_rows.extend(dict(model=name, source=source_dataset, target=target,
                        unit_uid=reference[i]['unit_uid'], animal=groups[i], true_label=y[i], predicted=predicted[j])
                        for j, i in enumerate(selected))
        for source_dataset in selections:
            for target, selected in selections.items():
                baseline = transfer_predictions[names[0]][source_dataset, target]
                candidate = transfer_predictions[names[1]][source_dataset, target]
                low, high = paired_animal_bootstrap(y[selected], groups[selected], baseline, candidate)
                differences.append(dict(source=source_dataset, target=target,
                    difference=float(balanced_accuracy_score(y[selected], candidate) - balanced_accuracy_score(y[selected], baseline)),
                    bootstrap_low=float(low), bootstrap_high=float(high)))
        for filename, table in [('direction_similarity.csv', similarities), ('region_contrasts.csv', contrasts),
                                ('animal_stability.csv', stability), ('transfer_metrics.csv', metrics),
                                ('transfer_differences.csv', differences), ('predictions.csv', prediction_rows)]:
            with (stage / filename).open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
        np.savez(stage / 'readout_weights.npz', **weights)
        plot_comparison(stage / 'directions_and_transfer.png', names, similarities, metrics, stability)
        plot_contrasts(stage / 'region_direction_cosines.png', names, contrasts)
        write_json(stage / 'index.json', dict(models=names, classes=classes,
            neurons={dataset: len(selected) for dataset, selected in selections.items()},
            plots=['directions_and_transfer.png', 'region_direction_cosines.png'],
            caveats=['These are decoder weights, not unique biological encoding axes; covariance affects weights.',
                'Cosines compare datasets within each model only; separately trained encoder axes are not aligned.',
                'Transfer includes source intercepts; shifts or calibration changes can impair transfer despite aligned directions.',
                'Within-dataset stability uses disjoint animal halves; source training sets are smaller than full-source fits.',
                'Stability repeats overlap each other and are descriptive, not independent uncertainty estimates.',
                'Transfer bootstrap resamples target animals only, conditional on fixed source fits.',
                'Datasets differ in neuron counts and region sampling; no sample-size matching was performed.',
                'Encoder pretraining included all three datasets; transfer holds target labels out of decoder training only.',
                'Baseline epoch 30 and RD epoch 29 differ in training length.']))
    return aid
