"""Verified cell types in raw Allen regions whose acronyms start with VIS."""
import csv
from itertools import combinations
from pathlib import Path
from urllib.parse import unquote

DATASET_TYPES = {'allen_visual_behavior': ('Sst', 'Vip'),
                 'allen_visual_coding': ('Pvalb', 'Sst', 'Vip')}


def cohort_rows(annotated, annotations):
    """Preserve the existing label subset; broaden only region prefix and classes."""
    datasets = {r['dataset_id'] for r in annotated}
    if len(datasets) != 1 or not datasets.issubset(DATASET_TYPES):
        raise ValueError('Expected exactly one Allen dataset')
    dataset = next(iter(datasets))
    selected, cohort = [], []
    for i, row in enumerate(annotated):
        if (not row['brain_region'].startswith('VIS') or row['firing_rate_hz'] <= 0
                or row['cell_type'] not in DATASET_TYPES[dataset]):
            continue
        if dataset == 'allen_visual_behavior':
            positive, genotype = row.get('optotagging_cre_positive'), row.get('optotagged_cell_type')
        else:
            unit = unquote(row['unit_uid'].rsplit('/', 1)[-1]).split('/')[-1]
            annotation = annotations[row['session_id'], unit]
            positive, genotype = annotation['optotagging_cre_positive'], annotation['optotagging_genotype']
        if positive != 'True' or genotype != row['cell_type']:
            raise ValueError('Cell-type label lacks matching positive optotagging evidence')
        selected.append(i)
        cohort.append(dict(unit_uid=row['unit_uid'], dataset=dataset, animal=row['subject_uid'],
                           area=row['brain_region'], cell_type=row['cell_type']))
    if {r['cell_type'] for r in cohort} != set(DATASET_TYPES[dataset]):
        raise ValueError('An expected labeled cell type is missing')
    return selected, cohort


def cell_type_folds(labels, groups):
    import numpy as np
    from sklearn.model_selection import StratifiedKFold
    subjects = np.unique(groups)
    subject_labels = []
    for subject in subjects:
        values = np.unique(labels[groups == subject])
        if len(values) != 1:
            raise ValueError('Expected one optotagged genotype per animal')
        subject_labels.append(values[0])
    subject_labels = np.array(subject_labels)
    classes = set(labels)
    if len(classes) < 2 or min(sum(subject_labels == label) for label in classes) < 5:
        raise ValueError('Need at least five animals per cell type')
    folds = []
    for train, test in StratifiedKFold(5, shuffle=True, random_state=42).split(subjects, subject_labels):
        train_indices = np.flatnonzero(np.isin(groups, subjects[train]))
        test_indices = np.flatnonzero(np.isin(groups, subjects[test]))
        if set(groups[train_indices]) & set(groups[test_indices]):
            raise ValueError('Animal leakage')
        if any(set(labels[indices]) != classes for indices in (train_indices, test_indices)):
            raise ValueError('A fold lacks a cell type')
        folds.append((train_indices, test_indices))
    return folds


def select_cohort(rows, labels_path):
    import numpy as np
    from src.artifacts.embedding_overview import add_coding_labels
    annotated = add_coding_labels(rows, labels_path)
    with Path(labels_path).open() as stream:
        annotations = {(r['session_id'], r['unit_id']):r for r in csv.DictReader(stream)}
    selected, cohort = cohort_rows(annotated, annotations)
    y = np.array([r['cell_type'] for r in cohort])
    groups = np.array([r['animal'] for r in cohort])
    folds = cell_type_folds(y, groups)
    assignments = np.full(len(y), -1, dtype=int)
    for fold, (_, test) in enumerate(folds):
        assignments[test] = fold
    if np.any(assignments < 0):
        raise ValueError('Incomplete animal holdout')
    for row, fold in zip(cohort, assignments):
        row['fold'] = int(fold)
    return np.array(selected), cohort, y, groups, folds, assignments


def bootstrap_scores(labels, groups, predictions, repeats=2000):
    """Paired animal resampling within type, with equal weight for every class."""
    import numpy as np
    subjects, indices = np.unique(groups, return_inverse=True)
    subject_types = []
    for subject in subjects:
        values = np.unique(labels[groups == subject])
        if len(values) != 1:
            raise ValueError('Expected one verified genotype per animal')
        subject_types.append(values[0])
    subject_types = np.array(subject_types)
    classes = np.unique(labels)
    if len(classes) < 2:
        raise ValueError('At least two cell types are required')
    rng = np.random.default_rng(42)
    totals = np.bincount(indices, minlength=len(subjects))
    draws = {model:np.zeros(repeats) for model in predictions}
    for label in classes:
        selected = np.flatnonzero(subject_types == label)
        weights = rng.multinomial(len(selected), np.full(len(selected), 1/len(selected)), repeats)
        denominator = weights @ totals[selected]
        for model, predicted in predictions.items():
            correct = np.bincount(indices, weights=(predicted == labels).astype(float), minlength=len(subjects))
            draws[model] += (1/len(classes)) * (weights @ correct[selected]) / denominator
    intervals = {model:list(map(float, np.quantile(values, [.025, .975]))) for model, values in draws.items()}
    differences = []
    for baseline, candidate in combinations(predictions, 2):
        low, high = np.quantile(draws[candidate] - draws[baseline], [.025, .975])
        differences.append(dict(baseline=baseline, candidate=candidate, bootstrap_low=float(low), bootstrap_high=float(high)))
    return intervals, differences
