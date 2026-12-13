"""Neuron-weighted variance explained by categorical animal, session and region means."""

import csv
import json
from pathlib import Path

import numpy as np

from .encoder_residual_probes import ridge_path
from .encoder_similarity import DATASET_LABELS, matched_embeddings
from .store import ArtifactStore, write_json


def categorical_variance(values, groups):
    """OLS additive group effects; return total multivariate explained sum of squares."""
    blocks = []
    for group in groups:
        _, codes = np.unique(group, return_inverse=True)
        blocks.append(np.eye(codes.max() + 1)[codes])
    design = np.column_stack(blocks)
    coefficients, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
    total = np.sum((values - values.mean(0)) ** 2)
    if total <= 0 or len(values) <= rank:
        raise ValueError('Variance decomposition needs positive variance and residual degrees of freedom')
    fraction = 1 - np.sum((values - design @ coefficients) ** 2) / total
    return dict(explained_fraction=float(fraction),
                adjusted_fraction=float(1 - (1 - fraction) * (len(values) - 1) / (len(values) - rank)),
                random_label_expected_fraction=float((rank - 1) / (len(values) - 1)), rank=int(rank))


def analyze_group_variance(source, output):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    metadata = json.loads((source / 'summary.json').read_text())
    config = metadata['source_config']
    store = ArtifactStore(config['store'])
    records, components = [], []
    for dataset in config['datasets']:
        name = DATASET_LABELS[dataset]
        print(f'{name}: loading matched embeddings', flush=True)
        (x, y), rows, identity = matched_embeddings(store, config['collections'], dataset_id=dataset)
        saved = next(p for p in metadata['populations'] if p['dataset'] == name)
        if identity != saved['identity']:
            raise ValueError('Population differs from plotted residuals')
        residual = y - ridge_path(x, y, x, [saved['penalty']])[0]
        fraction = np.var(residual, axis=0).sum() / np.var(y, axis=0).sum()
        np.testing.assert_allclose(fraction, saved['residual_variance_fraction'], rtol=1e-10)
        animals = np.array([r['subject_uid'] for r in rows])
        sessions = np.array([r['session_uid'] for r in rows])
        regions = np.array([r['area'] for r in rows])
        if any(len(set(animals[sessions == session])) != 1 for session in set(sessions)):
            raise ValueError('Sessions are not nested within animals')
        for representation, values in [('VB-only', x), ('10M scaled', y), ('Scaled residual', residual)]:
            fits = {}
            for label, groups in [('animal', [animals]), ('session', [sessions]), ('region', [regions]),
                                  ('animal + region', [animals, regions]), ('session + region', [sessions, regions])]:
                result = categorical_variance(values, groups)
                fits[label] = result['explained_fraction']
                records.append(dict(dataset=name, representation=representation, model=label,
                                    neurons=len(rows), **result))
            components.append(dict(dataset=name, representation=representation,
                animal=fits['animal'], session_within_animal=fits['session'] - fits['animal'],
                within_session=1 - fits['session'],
                animal_beyond_region=fits['animal + region'] - fits['region'],
                session_beyond_region=fits['session + region'] - fits['region'],
                region_beyond_session=fits['session + region'] - fits['session']))
            print(representation, components[-1], flush=True)
    output.mkdir(parents=True)
    for filename, table in [('variance.csv', records), ('components.csv', components)]:
        with (output / filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    write_json(output / 'method.json', dict(source=str(source),
        definition='Sum of squared Euclidean deviations over all neurons and all 256 features; neuron-weighted. Explained fraction = 1 - SSE/SST. Animal/session models fit group means; joint models fit additive group and region offsets.',
        residual='Exact same full-cohort mapping and ridge penalty as saved visualization; neuron and window identity checked.',
        random_baseline='Expected explained fraction under unrestricted permutation of neuron rows relative to the fixed design is (rank - 1)/(N - 1). Adjusted fraction corrects this degrees-of-freedom baseline.',
        interpretation='Descriptive variance decomposition, not held-out decoding, causal attribution or total identity information. Session includes animal effects. Animal and region overlap; conditional increments use nested additive fits. Covariance or nonlinear group structure can persist after mean subtraction.'))
