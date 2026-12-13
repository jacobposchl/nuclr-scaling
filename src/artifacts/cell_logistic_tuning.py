"""Animal-held-out selection of scaling, L2 strength, and binary score cutoff."""

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .collections import load_unit_means
from .store import ArtifactStore, digest, file_digest, implementation_stamp, write_json
from .vc_region_decoding import verify_pooling


def choose_threshold(labels, scores):
    """Maximize pooled OOF balanced accuracy; break ties toward zero logit."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    if set(labels) != {0, 1} or not np.isfinite(scores).all():
        raise ValueError('Threshold selection needs both binary classes and finite scores')
    order = np.argsort(scores, kind='stable')
    ordered_scores, ordered_labels = scores[order], labels[order]
    ends = np.r_[np.flatnonzero(np.diff(ordered_scores) != 0) + 1, len(scores)]
    positives = np.r_[0, np.cumsum(ordered_labels)[ends - 1]]
    negatives = np.r_[0, np.cumsum(1 - ordered_labels)[ends - 1]]
    # Prediction is score > threshold, matching sklearn's zero-logit rule.
    thresholds = np.r_[np.nextafter(ordered_scores[0], -np.inf), ordered_scores[ends - 1]]
    accuracy = .5 * (1 - positives / labels.sum() + negatives / (len(labels) - labels.sum()))
    thresholds = np.r_[thresholds, 0.0]
    accuracy = np.r_[accuracy, balanced_accuracy_score(labels, scores > 0)]
    ties = np.flatnonzero(np.isclose(accuracy, accuracy.max(), rtol=0, atol=1e-12))
    best = ties[np.argmin(np.abs(thresholds[ties]))]
    return float(thresholds[best]), float(accuracy[best])


def fit_model(values, labels, scaling, inverse_penalty, config):
    steps = []
    if scaling == 'standardized':
        steps.append(StandardScaler())
    elif scaling != 'raw':
        raise ValueError(f'Unknown scaling: {scaling}')
    steps.append(LogisticRegression(solver='newton-cg', C=inverse_penalty,
        class_weight='balanced', tol=config['tolerance'], max_iter=config['max_iter'], random_state=42))
    model = make_pipeline(*steps)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(values, labels)
    return model


def select_candidates(values, labels, animals, folds, config):
    """Only pretraining inputs enter model/threshold selection."""
    candidates, scores = [], []
    for scaling in config['scalings']:
        for inverse_penalty in sorted(config['inverse_penalties']):
            oof = np.full(len(labels), np.nan)
            iterations = []
            for fold in sorted(set(folds)):
                fit, valid = folds != fold, folds == fold
                if set(animals[fit]) & set(animals[valid]) or set(labels[fit]) != {0, 1}:
                    raise ValueError('Animal leakage or missing training class')
                model = fit_model(values[fit], labels[fit], scaling, inverse_penalty, config)
                oof[valid] = model.decision_function(values[valid])
                iterations.append(int(model[-1].n_iter_.max()))
            if not np.isfinite(oof).all():
                raise ValueError('Incomplete or nonfinite OOF scores')
            threshold, tuned_accuracy = choose_threshold(labels, oof)
            candidates.append(dict(scaling=scaling, C=inverse_penalty, threshold=threshold,
                cv_default_bacc=float(balanced_accuracy_score(labels, oof > 0)),
                cv_tuned_bacc=tuned_accuracy, cv_auc=float(roc_auc_score(labels, oof)),
                maximum_iterations=max(iterations)))
            scores.append(oof)
    # Ties prefer stronger regularization, then the configured scaling order.
    selections = {}
    for name, metric in [('tuned_default', 'cv_default_bacc'), ('tuned_threshold', 'cv_tuned_bacc')]:
        best = max(r[metric] for r in candidates)
        ties = [i for i, r in enumerate(candidates) if np.isclose(r[metric], best, rtol=0, atol=1e-12)]
        selections[name] = min(ties, key=lambda i: (candidates[i]['C'], config['scalings'].index(candidates[i]['scaling'])))
    selections['original'] = next(i for i, r in enumerate(candidates) if r['scaling'] == 'raw' and r['C'] == 1)
    selections['threshold_only'] = selections['original']
    return candidates, np.array(scores), selections


def analyze(config):
    output = Path(config['output'])
    if output.exists():
        raise FileExistsError(output)
    if 'raw' not in config['scalings'] or 1 not in config['inverse_penalties'] or any(c <= 0 for c in config['inverse_penalties']):
        raise ValueError('A positive C grid including raw C=1 is required')
    reference_path = Path(config['reference']) / 'predictions.csv'
    reference = pd.read_csv(reference_path)
    reference = reference.query('task == "cell_type" and epoch == 5')
    training = reference.query('protocol == "pretrain_animal_cv"').reset_index(drop=True)
    evaluation = reference.query('protocol == "unseen_eval_animals"').reset_index(drop=True)
    if set(training.animal) & set(evaluation.animal) or set(training.fold) != set(range(5)):
        raise ValueError('Invalid saved animal folds')
    prior_logistic = pd.read_csv(Path(config['logistic_reference']) / 'predictions.csv').query('method == "refit"')
    prior_lda = pd.read_csv(Path(config['lda_reference']) / 'predictions.csv').query('method == "refit"')
    entries = sorted(json.loads(Path(config['collections']).read_text()), key=lambda r: r['epoch'])
    store = ArtifactStore(config['store'])
    output.mkdir(parents=True)
    metrics, predictions, selections, candidate_rows, differences = [], [], [], [], []
    archive, oof_archive = {}, {}
    training[['unit_uid', 'animal', 'true_label', 'fold']].to_csv(output / 'training_folds.csv', index=False)
    identity = None
    for entry in entries:
        started = time.monotonic()
        epoch = entry['epoch']
        verify_pooling(store, entries[0]['collection_id'], entry['collection_id'], dataset=None)
        values, rows = load_unit_means(store, [entry['collection_id']], max_rows=10000,
            row_filter=lambda r: r['cell_type'] in {'Sst', 'Vip'} and r['firing_rate_hz'] > 0)
        for row in rows:
            row.pop('collection_id')
        if identity is not None and digest(rows) != identity:
            raise ValueError('Neuron metadata/order changed across epochs')
        identity = digest(rows)
        lookup = {r['unit_uid']: i for i, r in enumerate(rows)}
        if len(lookup) != len(rows):
            raise ValueError('Duplicate neuron IDs')
        for table, split in [(training, 'pretrain'), (evaluation, 'eval')]:
            for row in table.itertuples():
                metadata = rows[lookup[row.unit_uid]]
                if (metadata['subject_uid'], metadata['cell_type'], metadata['split']) != (row.animal, row.true_label, split):
                    raise ValueError('Saved cohort disagrees with embeddings')
        x = values[[lookup[u] for u in training.unit_uid]].astype(float)
        y = (training.true_label.to_numpy() == 'Vip').astype(int)
        print(f'E{epoch}: tuning 20 candidates in five fixed animal folds', flush=True)
        candidates, oof, selected = select_candidates(x, y, training.animal.to_numpy(), training.fold.to_numpy(), config)
        candidate_rows.extend(dict(epoch=epoch, candidate=i, **r) for i, r in enumerate(candidates))
        oof_archive[f'e{epoch}'] = oof
        selected_rows = []
        for method, index in selected.items():
            candidate = candidates[index]
            threshold = candidate['threshold'] if method in {'threshold_only', 'tuned_threshold'} else 0.0
            selected_rows.append(dict(epoch=epoch, method=method, candidate=index, **candidate,
                                      applied_threshold=threshold))
        selections.extend(selected_rows)
        # Persist training-only decisions before scoring any evaluation neurons.
        pd.DataFrame(selections).to_csv(output / 'selection.csv', index=False)
        models = {i: fit_model(x, y, candidates[i]['scaling'], candidates[i]['C'], config) for i in set(selected.values())}
        test_values = values[[lookup[u] for u in evaluation.unit_uid]].astype(float)
        truth = (evaluation.true_label.to_numpy() == 'Vip').astype(int)
        epoch_predictions = {}
        for selection in selected_rows:
            method, index = selection['method'], selection['candidate']
            model = models[index]
            score = model.decision_function(test_values)
            predicted = (score > selection['applied_threshold']).astype(int)
            # Save an equivalent readout in native embedding coordinates for audit/reuse.
            coef, intercept = model[-1].coef_[0].copy(), float(model[-1].intercept_[0])
            if candidates[index]['scaling'] == 'standardized':
                coef /= model[0].scale_
                intercept -= model[0].mean_ @ coef
            np.testing.assert_allclose(test_values @ coef + intercept, score, rtol=1e-10, atol=1e-10)
            key = f'e{epoch}_{method}'
            archive[f'{key}_coef'] = coef
            archive[f'{key}_intercept'] = np.array(intercept)
            archive[f'{key}_threshold'] = np.array(selection['applied_threshold'])
            epoch_predictions[method] = (predicted, score)
        original = prior_logistic.query('epoch == @epoch').set_index('unit_uid').loc[evaluation.unit_uid]
        np.testing.assert_array_equal(epoch_predictions['original'][0], (original.prediction == 'Vip').astype(int))
        lda = prior_lda.query('epoch == @epoch').set_index('unit_uid').loc[evaluation.unit_uid]
        if not np.array_equal(lda.true_label.to_numpy(), evaluation.true_label.to_numpy()):
            raise ValueError('LDA reference labels changed')
        epoch_predictions['lda'] = ((lda.prediction.to_numpy() == 'Vip').astype(int), lda.vip_score.to_numpy())
        for method, (predicted, score) in epoch_predictions.items():
            metrics.append(dict(epoch=epoch, method=method, balanced_accuracy=float(balanced_accuracy_score(truth, predicted)),
                auc=float(roc_auc_score(truth, score)), sst_recall=float(np.mean(predicted[truth == 0] == 0)),
                vip_recall=float(np.mean(predicted[truth == 1] == 1)), vip_correct=int(np.sum(predicted[truth == 1] == 1)),
                neurons=len(truth), animals=evaluation.animal.nunique()))
            for row, pred, value in zip(evaluation.itertuples(), predicted, score):
                predictions.append(dict(epoch=epoch, method=method, unit_uid=row.unit_uid, animal=row.animal,
                    true_label=row.true_label, prediction='Vip' if pred else 'Sst', score=float(value)))
        # Stratify animal resampling by class so both cell types are in every draw.
        rng = np.random.default_rng(42)
        for method in ('threshold_only', 'tuned_default', 'tuned_threshold'):
            delta = (epoch_predictions[method][0] == truth).astype(float) - (epoch_predictions['lda'][0] == truth).astype(float)
            samples = []
            for label in (0, 1):
                mask = truth == label
                subjects = np.unique(evaluation.animal.to_numpy()[mask])
                totals = np.array([np.sum(mask & (evaluation.animal.to_numpy() == a)) for a in subjects])
                gains = np.array([np.sum(delta[mask & (evaluation.animal.to_numpy() == a)]) for a in subjects])
                weights = rng.multinomial(len(subjects), np.full(len(subjects), 1 / len(subjects)), 2000)
                samples.append(weights @ gains / (weights @ totals))
            low, high = np.quantile(np.mean(samples, axis=0), [.025, .975])
            difference = np.mean([delta[truth == label].mean() for label in (0, 1)])
            differences.append(dict(epoch=epoch, method=method, reference='lda', difference=difference,
                                    bootstrap_low=low, bootstrap_high=high))
        for name, table in [('metrics', metrics), ('predictions', predictions), ('cv_candidates', candidate_rows), ('paired_differences', differences)]:
            pd.DataFrame(table).to_csv(output / f'{name}.csv', index=False)
        np.savez_compressed(output / 'selected_readouts.npz', **archive)
        np.savez_compressed(output / 'candidate_oof_scores.npz', **oof_archive)
        print(f'E{epoch} complete in {time.monotonic() - started:.1f}s: ' + ', '.join(
            f'{r["method"]}={100*r["balanced_accuracy"]:.2f}%' for r in metrics if r['epoch'] == epoch), flush=True)
    write_json(output / 'provenance.json', dict(config=config, collections=entries, metadata_identity=identity,
        implementation=implementation_stamp(), reference_predictions_sha256=file_digest(reference_path),
        selection='Separate per-epoch selection by pooled out-of-fold balanced accuracy in the original five pretraining-animal folds. Scaling is fit inside each fold. Threshold optimized on OOF logits only. Ties favor smaller C, then raw scaling; threshold ties favor closest to zero.',
        evaluation='All pretraining neurons used for final refits. Fixed eval animals excluded from scaling, fitting, C selection, and threshold selection. This is exploratory reuse of a previously inspected evaluation cohort, not a new untouched test set.',
        uncertainty='2000 paired animal bootstraps stratified by cell type, conditional on fitted models. Only three SST and two VIP eval animals; not an equivalence test.',
        caveat='OOF scores used to select models and thresholds are tuning scores, not unbiased generalization estimates. A cutoff selected across fold models may transfer imperfectly to the full-data refit.'))
    render(output, pd.DataFrame(metrics), pd.DataFrame(candidate_rows))


def render_refit_slide(metrics, output):
    """Single-panel comparison of independently refitted evaluation decoders."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    styles = [
        ('original', 'Logreg · C = 1', '#287DB5'),
        ('lda', 'LDA · shrinkage', '#808080'),
        ('tuned_default', 'Logreg · tuned scaling + C', '#DE891B'),
        ('tuned_threshold', 'Logreg · tuned scaling + C + threshold', '#7C5BA7'),
    ]
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 16,
                         'text.color': '#292929', 'axes.labelcolor': '#333333',
                         'xtick.color': '#505050', 'ytick.color': '#505050'}):
        fig, ax = plt.subplots(figsize=(10.8, 8.6))
        fig.subplots_adjust(left=.13, right=.97, top=.86, bottom=.25)
        epochs = None
        for method, label, color in styles:
            selected = metrics.loc[metrics.method == method].sort_values('epoch')
            if selected.empty or selected.epoch.duplicated().any():
                raise ValueError(f'Missing or duplicate refit metrics: {method}')
            if epochs is not None and not np.array_equal(epochs, selected.epoch):
                raise ValueError('Refit methods have different checkpoints')
            epochs = selected.epoch.to_numpy()
            ax.plot(epochs, selected.balanced_accuracy * 100, label=label,
                    color=color, linewidth=3.2, marker='o', markersize=7.5,
                    markeredgecolor='white', markeredgewidth=1.2)
        ax.set(title='VB cell type · SST / VIP', xlabel='Pretraining epoch',
               ylabel='Balanced accuracy (%)', ylim=(50, 100),
               xlim=(3, 52), xticks=[5, 10, 20, 30, 40, 50],
               yticks=np.arange(50, 101, 10))
        ax.set_title('VB cell type · SST / VIP', fontsize=22, pad=22)
        ax.xaxis.labelpad = 9
        ax.yaxis.labelpad = 12
        ax.spines[['top', 'right']].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color('#B0B0B0')
            ax.spines[side].set_linewidth(1.2)
        ax.tick_params(length=5, width=1.2, color='#B0B0B0', pad=7)
        ax.grid(axis='y', color='#E8E8E8', linewidth=1.2)
        ax.set_axisbelow(True)
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -.19), ncol=2,
                  frameon=False, fontsize=13.5, columnspacing=1.8, handlelength=2.5,
                  labelspacing=.9)
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=220, facecolor='white')
        plt.close(fig)


def render(output, metrics, candidates):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    styles = [('lda', 'LDA · auto shrinkage', '#777777', '-'),
              ('original', 'Logreg · original C=1', '#D55E00', '-'),
              ('threshold_only', 'Logreg · threshold only', '#D55E00', '--'),
              ('tuned_default', 'Logreg · scaling + C', '#0072B2', '-'),
              ('tuned_threshold', 'Logreg · scaling + C + threshold', '#009E73', '-')]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
    for method, label, color, linestyle in styles:
        table = metrics.query('method == @method')
        for ax, metric in zip(axes, ('balanced_accuracy', 'auc')):
            ax.plot(table.epoch, table[metric] * 100, marker='o', markersize=4, color=color, linestyle=linestyle, label=label)
    for ax, ylabel in zip(axes, ('Balanced accuracy (%)', 'ROC AUC (%)')):
        ax.set(xlabel='Embedding checkpoint epoch', ylabel=ylabel, xticks=[5, 10, 20, 30, 40, 50])
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.15)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=3, frameon=False, fontsize=9)
    axes[0].set_title('Cell-type classification · evaluation animals')
    axes[1].set_title('Cell-type ranking · evaluation animals')
    fig.savefig(output / 'tuned_logistic_epochs.png', dpi=200)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout='constrained', sharex=True, sharey=True)
    for ax, epoch in zip(axes.flat, (5, 10, 20, 30, 40, 50)):
        for scaling, color in [('raw', '#0072B2'), ('standardized', '#E69F00')]:
            table = candidates.query('epoch == @epoch and scaling == @scaling').sort_values('C')
            for metric, linestyle, suffix in [('cv_default_bacc', '-', 'zero cutoff'), ('cv_tuned_bacc', '--', 'tuned cutoff')]:
                ax.plot(table.C, table[metric] * 100, color=color, linestyle=linestyle, label=f'{scaling} · {suffix}')
        ax.set(title=f'E{epoch}', xscale='log', xlabel='Inverse regularization strength (C)', ylabel='Pretraining OOF balanced accuracy (%)')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.savefig(output / 'training_selection_curves.png', dpi=200)
    plt.close(fig)
