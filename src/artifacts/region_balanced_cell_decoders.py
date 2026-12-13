"""Region-by-class loss balancing with fixed animal folds and evaluation cohort."""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .cell_logistic_tuning import choose_threshold
from .collections import load_unit_means
from .store import ArtifactStore, digest, file_digest, write_json
from .tuned_cell_retention import VARIANTS, bootstrap_difference
from .vc_region_decoding import verify_pooling


def loss_weights(labels, regions, mode):
    """Equal class mass, optionally equal region mass within each class; mean one."""
    weights = np.empty(len(labels))
    groups = np.unique(regions) if mode == 'region_balanced' else [None]
    for label in (0, 1):
        for region in groups:
            mask = labels == label
            if region is not None:
                mask &= regions == region
            if not mask.any():
                raise ValueError(f'Missing class/region support: {label}, {region}')
            weights[mask] = len(labels) / (2 * len(groups) * mask.sum())
    np.testing.assert_allclose(weights.sum(), len(labels))
    return weights


def fit(values, labels, weights, scaling, penalty, config):
    steps = [StandardScaler()] if scaling == 'standardized' else []
    steps.append(LogisticRegression(C=penalty, solver='newton-cg', class_weight=None,
        tol=config['tolerance'], max_iter=config['max_iter'], random_state=42))
    model = make_pipeline(*steps)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        # The scaler is unweighted in both arms; only the logistic loss changes.
        model.fit(values, labels, logisticregression__sample_weight=weights)
    return model


def tune(values, labels, regions, folds, mode, config):
    candidates, scores = [], []
    for scaling in config['scalings']:
        for penalty in sorted(config['inverse_penalties']):
            oof = np.full(len(labels), np.nan)
            iterations = []
            for fold in np.unique(folds):
                train, valid = folds != fold, folds == fold
                weights = loss_weights(labels[train], regions[train], mode)
                model = fit(values[train], labels[train], weights, scaling, penalty, config)
                oof[valid] = model.decision_function(values[valid])
                iterations.append(int(model[-1].n_iter_.max()))
            if not np.isfinite(oof).all():
                raise ValueError('Incomplete OOF scores')
            threshold, accuracy = choose_threshold(labels, oof)
            candidates.append(dict(scaling=scaling, C=penalty, threshold=threshold,
                cv_default_bacc=balanced_accuracy_score(labels, oof > 0),
                cv_tuned_bacc=accuracy, cv_auc=roc_auc_score(labels, oof),
                maximum_iterations=max(iterations)))
            scores.append(oof)
    selected = {}
    for variant, metric in [('tuned_default', 'cv_default_bacc'), ('tuned_threshold', 'cv_tuned_bacc')]:
        best = max(row[metric] for row in candidates)
        tied = [i for i, row in enumerate(candidates) if np.isclose(row[metric], best, rtol=0, atol=1e-12)]
        selected[variant] = min(tied, key=lambda i: (candidates[i]['C'], config['scalings'].index(candidates[i]['scaling'])))
    return candidates, np.array(scores), selected


def analyze(reference, geometry, output):
    reference, geometry, output = map(Path, (reference, geometry, output))
    if output.exists():
        raise FileExistsError(output)
    provenance = json.loads((reference / 'provenance.json').read_text())
    config, entries = provenance['config'], provenance['collections']
    training = pd.read_csv(reference / 'training_folds.csv')
    previous = pd.read_csv(reference / 'predictions.csv')
    evaluation = previous.query('epoch == 5 and method == "tuned_default"').reset_index(drop=True)
    if set(training.animal) & set(evaluation.animal) or training.unit_uid.duplicated().any():
        raise ValueError('Invalid training/evaluation cohort')
    for fold in training.fold.unique():
        if set(training.loc[training.fold == fold, 'animal']) & set(training.loc[training.fold != fold, 'animal']):
            raise ValueError('Animal leakage between folds')
    old_readouts = np.load(reference / 'selected_readouts.npz', allow_pickle=False)
    matrices = np.load(geometry / 'geometry.npz', allow_pickle=False)
    store = ArtifactStore(config['store'])
    metrics, predictions, selections, candidate_rows, differences, alignment = [], [], [], [], [], []
    archive, oof_archive = {}, {}
    output.mkdir(parents=True)
    for entry in entries:
        epoch = entry['epoch']
        verify_pooling(store, entries[0]['collection_id'], entry['collection_id'], dataset=None)
        values, rows = load_unit_means(store, [entry['collection_id']], max_rows=10000,
            row_filter=lambda r: r['cell_type'] in {'Sst', 'Vip'} and r['firing_rate_hz'] > 0)
        for row in rows:
            row.pop('collection_id')
        if digest(rows) != provenance['metadata_identity']:
            raise ValueError('Metadata changed from the original tuning run')
        lookup = {row['unit_uid']: i for i, row in enumerate(rows)}
        if epoch == entries[0]['epoch']:
            training['region'] = [rows[lookup[u]]['brain_region'] for u in training.unit_uid]
            evaluation['region'] = [rows[lookup[u]]['brain_region'] for u in evaluation.unit_uid]
            support = training.groupby(['region', 'true_label']).agg(neurons=('unit_uid', 'size'), animals=('animal', 'nunique')).reset_index()
            support.to_csv(output / 'training_region_support.csv', index=False)
            # Same support criterion as the prior region-matched mean analysis.
            counts = support.pivot(index='region', columns='true_label', values='neurons').fillna(0)
            animals = support.pivot(index='region', columns='true_label', values='animals').fillna(0)
            regions = counts.index[(counts.Sst >= 10) & (counts.Vip >= 3) & (animals.Vip >= 2)].tolist()
            cohort = training[training.region.isin(regions)].reset_index(drop=True)
            labels = (cohort.true_label.to_numpy() == 'Vip').astype(int)
            region_ids, folds = cohort.region.to_numpy(), cohort.fold.to_numpy()
            for mode in ('matched_control', 'region_balanced'):
                cohort[f'{mode}_weight'] = loss_weights(labels, region_ids, mode)
                for fold in np.unique(folds):
                    loss_weights(labels[folds != fold], region_ids[folds != fold], mode)
            cohort.to_csv(output / 'training_cohort.csv', index=False)
            evaluation[['unit_uid', 'animal', 'true_label', 'region']].to_csv(output / 'evaluation_cohort.csv', index=False)
            print(f'Common regions: {regions}; training {len(cohort)} neurons, {labels.sum()} VIP', flush=True)
        x = values[[lookup[u] for u in cohort.unit_uid]].astype(float)
        test = values[[lookup[u] for u in evaluation.unit_uid]].astype(float)
        truth = (evaluation.true_label.to_numpy() == 'Vip').astype(int)
        fitted = {}
        for mode in ('matched_control', 'region_balanced'):
            candidates, oof, selected = tune(x, labels, region_ids, folds, mode, config)
            oof_archive[f'e{epoch}_{mode}'] = oof
            candidate_rows.extend(dict(epoch=epoch, mode=mode, candidate=i, **row) for i, row in enumerate(candidates))
            for variant, index in selected.items():
                row = candidates[index]
                threshold = row['threshold'] if variant == 'tuned_threshold' else 0.0
                selections.append(dict(epoch=epoch, mode=mode, variant=variant, candidate=index, **row, applied_threshold=threshold))
                pd.DataFrame(selections).to_csv(output / 'selection.csv', index=False)
                model = fit(x, labels, loss_weights(labels, region_ids, mode), row['scaling'], row['C'], config)
                coef, intercept = model[-1].coef_[0].copy(), float(model[-1].intercept_[0])
                if row['scaling'] == 'standardized':
                    coef /= model[0].scale_
                    intercept -= model[0].mean_ @ coef
                np.testing.assert_allclose(test @ coef + intercept, model.decision_function(test), atol=1e-10)
                fitted[variant, mode] = (coef, intercept, threshold)
                key = f'e{epoch}_{mode}_{variant}'
                archive.update({f'{key}_coef': coef, f'{key}_intercept': np.array(intercept), f'{key}_threshold': np.array(threshold)})
        for variant in VARIANTS:
            for mode, source in [('original_refit', epoch), ('retain_e5', 5)]:
                key = f'e{source}_{variant}'
                fitted[variant, mode] = tuple(old_readouts[f'{key}_{field}'] for field in ('coef', 'intercept', 'threshold'))
            epoch_predictions = {}
            for mode in ('original_refit', 'retain_e5', 'matched_control', 'region_balanced'):
                coef, intercept, threshold = fitted[variant, mode]
                score = test @ coef + intercept
                predicted = (score > threshold).astype(int)
                epoch_predictions[mode] = predicted
                if mode == 'original_refit':
                    expected = previous.query('epoch == @epoch and method == @variant').set_index('unit_uid').loc[evaluation.unit_uid]
                    np.testing.assert_allclose(score, expected.score, atol=1e-10)
                for subset, mask in [('all', np.ones(len(truth), dtype=bool)), ('common_regions', evaluation.region.isin(regions).to_numpy())]:
                    y, p = truth[mask], predicted[mask]
                    metrics.append(dict(epoch=epoch, variant=variant, mode=mode, subset=subset,
                        balanced_accuracy=balanced_accuracy_score(y, p), auc=roc_auc_score(y, score[mask]),
                        sst_recall=float(np.mean(p[y == 0] == 0)), vip_recall=float(np.mean(p[y == 1] == 1)),
                        vip_correct=int(p[y == 1].sum()), vip_total=int(y.sum()), neurons=int(mask.sum())))
                for row, pred, value in zip(evaluation.itertuples(), predicted, score):
                    predictions.append(dict(epoch=epoch, variant=variant, mode=mode, unit_uid=row.unit_uid,
                        animal=row.animal, true_label=row.true_label, region=row.region, prediction='Vip' if pred else 'Sst', score=float(value)))
                unit = coef / np.linalg.norm(coef)
                early = old_readouts[f'e5_{variant}_coef']
                record = dict(epoch=epoch, variant=variant, mode=mode, cosine_original_e5=float(unit @ early / np.linalg.norm(early)))
                for name in ('region_between', 'sst_region_between'):
                    _, vectors = np.linalg.eigh(matrices[f'e{epoch}_{name}'])
                    record[f'{name}_top5_overlap'] = float(np.sum((vectors[:, -5:].T @ unit) ** 2))
                alignment.append(record)
            for baseline in ('matched_control', 'original_refit', 'retain_e5'):
                differences.append(dict(epoch=epoch, variant=variant, baseline=baseline,
                    **bootstrap_difference(truth, evaluation.animal.to_numpy(), epoch_predictions[baseline], epoch_predictions['region_balanced'])))
        print(f'E{epoch} complete', flush=True)
    for name, records in [('metrics', metrics), ('predictions', predictions), ('cv_candidates', candidate_rows),
                          ('paired_differences', differences), ('alignment', alignment)]:
        pd.DataFrame(records).to_csv(output / f'{name}.csv', index=False)
    np.savez_compressed(output / 'selected_readouts.npz', **archive)
    np.savez_compressed(output / 'candidate_oof_scores.npz', **oof_archive)
    write_json(output / 'provenance.json', dict(reference=str(reference.resolve()), geometry=str(geometry.resolve()),
        config=config, regions=regions, collections=entries,
        sources={str(p): file_digest(p) for p in [reference / 'provenance.json', reference / 'selected_readouts.npz', geometry / 'geometry.npz', Path(__file__)]},
        protocol='Fixed training-only common support: >=10 SST, >=3 VIP in >=2 VIP animals per region. Original five animal folds restricted to this cohort. Matched control has equal class mass; region-balanced arm has equal mass in every class-region cell. All weights recomputed within each training fold and normalized to mean one. StandardScaler remains unweighted and fold-local.',
        tuning='Both arms use the original 20 candidates and pooled unweighted OOF balanced accuracy on the matched cohort. Threshold tuning also uses only these OOF scores. This isolates training-loss weighting; validation is not region-reweighted. Support uses only training metadata and is verified in every fold.',
        evaluation='Same 212 external neurons as original results; additionally report common-region subset. No evaluation-dependent selection. Previously inspected evaluation animals: exploratory, not a new untouched test.',
        uncertainty='Paired 2000 animal bootstrap draws stratified by class; only three SST and two VIP evaluation animals. Conditional on selected fits, no multiplicity adjustment.'))
    render(output, pd.DataFrame(metrics), pd.DataFrame(alignment))


def render(output, metrics, alignment):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    styles = [('original_refit', 'Original refit', '#777777', '-'),
              ('matched_control', 'Same-region cohort control', '#0072B2', '-'),
              ('region_balanced', 'Region-balanced refit', '#009E73', '-'),
              ('retain_e5', 'Retain original E5', '#E69F00', '--')]
    for table, metric, ylabel, filename, factor in [
        (metrics.query('subset == "all"'), 'balanced_accuracy', 'Balanced accuracy (%)', 'region_balanced_accuracy.png', 100),
        (metrics.query('subset == "all"'), 'auc', 'ROC AUC (%)', 'region_balanced_auc.png', 100),
        (alignment, 'cosine_original_e5', 'Cosine similarity to original E5 decoder', 'region_balanced_directions.png', 1)]:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout='constrained', sharey=True)
        for ax, (variant, title) in zip(axes, VARIANTS.items()):
            for mode, label, color, style in styles:
                selected = table.query('variant == @variant and mode == @mode')
                ax.plot(selected.epoch, selected[metric] * factor, marker='o', markersize=4,
                        color=color, linestyle=style, label=label)
            ax.set(title=title, xlabel='Embedding checkpoint epoch', ylabel=ylabel, xticks=[5, 10, 20, 30, 40, 50])
            ax.grid(axis='y', alpha=.15)
            ax.spines[['top', 'right']].set_visible(False)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside upper center', ncol=4, frameon=False, fontsize=9)
        fig.savefig(output / filename, dpi=200)
        plt.close(fig)
