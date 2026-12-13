"""Descriptive spatial variance in the exact residuals used for visualization."""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import PolynomialFeatures

from .encoder_residual_probes import ridge_path
from .encoder_similarity import DATASET_LABELS, matched_embeddings
from .store import ArtifactStore, file_digest, write_json


def explained_variance(values, design):
    coefficients, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
    total = np.sum((values - values.mean(0)) ** 2)
    if total <= 0 or len(values) <= rank:
        raise ValueError('Insufficient variance or residual degrees of freedom')
    explained = 1 - np.sum((values - design @ coefficients) ** 2) / total
    return dict(explained_fraction=float(explained), rank=int(rank),
                adjusted_fraction=float(1 - (1 - explained) * (len(values) - 1) / (len(values) - rank)))


def quantify_ccf_variance(source, output):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    saved = json.loads((source / 'summary.json').read_text())
    config = saved['source_config']
    store = ArtifactStore(config['store'])
    records, components, provenance = [], [], []
    for dataset in config['datasets']:
        name = DATASET_LABELS[dataset]
        print(f'{name}: loading matched residuals', flush=True)
        (x, y), rows, identity = matched_embeddings(store, config['collections'], dataset_id=dataset)
        population = next(p for p in saved['populations'] if p['dataset'] == name)
        if identity != population['identity']:
            raise ValueError('Population differs from plotted residuals')
        residual = y - ridge_path(x, y, x, [population['penalty']])[0]
        np.testing.assert_allclose(np.var(residual, axis=0).sum() / np.var(y, axis=0).sum(),
                                   population['residual_variance_fraction'], rtol=1e-10)
        ccf_path = source / f'{name.lower()}_ccf_colors.csv'
        with ccf_path.open() as stream:
            coordinates = list(csv.DictReader(stream))
        if [r['unit_uid'] for r in coordinates] != [r['unit_uid'] for r in rows]:
            raise ValueError('CCF neuron ordering mismatch')
        usable = np.array([r['usable'] == 'True' for r in coordinates])
        ccf = np.array([[float(r[f'{axis}_um']) for axis in ('dv', 'ml', 'ap')] for r in coordinates])[usable]
        if not np.isfinite(ccf).all() or np.any(ccf.std(0) == 0):
            raise ValueError('Invalid CCF coordinates')
        values = residual[usable]
        ccf = (ccf - ccf.mean(0)) / ccf.std(0)
        sessions = np.array([r['session_uid'] for r in rows])[usable]
        _, codes = np.unique(sessions, return_inverse=True)
        session_design = np.eye(codes.max() + 1)[codes]
        intercept = np.ones((len(values), 1))
        linear = ccf
        cubic = PolynomialFeatures(3, include_bias=False).fit_transform(ccf)
        designs = {axis: np.column_stack((intercept, ccf[:, i])) for i, axis in enumerate(('DV', 'ML', 'AP'))}
        designs.update({'CCF linear': np.column_stack((intercept, linear)),
                        'CCF cubic': np.column_stack((intercept, cubic)),
                        'Session': session_design,
                        'Session + CCF linear': np.column_stack((session_design, linear)),
                        'Session + CCF cubic': np.column_stack((session_design, cubic))})
        fits = {}
        for label, design in designs.items():
            fit = explained_variance(values, design)
            fits[label] = fit['explained_fraction']
            records.append(dict(dataset=name, model=label, neurons=len(values),
                                sessions=len(np.unique(sessions)), **fit))
        for model in ('linear', 'cubic'):
            extra = fits[f'Session + CCF {model}'] - fits['Session']
            components.append(dict(dataset=name, spatial_model=model,
                ccf_fraction=fits[f'CCF {model}'], session_fraction=fits['Session'],
                joint_fraction=fits[f'Session + CCF {model}'],
                ccf_beyond_session_fraction=extra,
                ccf_fraction_of_within_session_variance=extra / (1 - fits['Session'])))
        provenance.append(dict(dataset=name, coordinate_sha256=file_digest(ccf_path),
                               valid_neurons=len(values), excluded_neurons=int((~usable).sum())))
        print([r for r in records if r['dataset'] == name], flush=True)
    output.mkdir(parents=True)
    for filename, table in [('variance.csv', records), ('components.csv', components)]:
        with (output / filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    write_json(output / 'method.json', dict(source=str(source), provenance=provenance,
        method='CCF -> all 256 residual features by OLS with intercept. Sum of squared deviations, neuron-weighted. Native unfurled AP/DV/ML coordinates. Identical valid-coordinate cohort for all models per dataset.',
        nonlinear='Prespecified total-degree-three polynomial with interactions, 19 spatial terms; no tuning.',
        conditional='Session dummy variables + spatial terms. Increment over session-only fit divided by total residual variance; also reported relative to within-session variance.',
        interpretation='Descriptive in-sample explained variance, not coordinate decoding accuracy or causal attribution. Adjusted R2 accounts for design rank. Linear and cubic models do not exhaust nonlinear spatial structure.'))
