"""Retain both tuned logistic readout families without any target-side fitting."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from .collections import load_unit_means
from .store import ArtifactStore, digest, file_digest, implementation_stamp, write_json
from .vc_region_decoding import verify_pooling


VARIANTS = {'tuned_default': 'Tune scaling + C',
            'tuned_threshold': 'Tune scaling + C + threshold'}


def bootstrap_difference(truth, animals, baseline, candidate):
    """Paired animal resampling within class, conditional on fitted readouts."""
    delta = (candidate == truth).astype(float) - (baseline == truth).astype(float)
    rng = np.random.default_rng(42)
    samples = []
    for label in (0, 1):
        mask = truth == label
        subjects = np.unique(animals[mask])
        totals = np.array([np.sum(mask & (animals == a)) for a in subjects])
        gains = np.array([delta[mask & (animals == a)].sum() for a in subjects])
        weights = rng.multinomial(len(subjects), np.full(len(subjects), 1 / len(subjects)), 2000)
        samples.append(weights @ gains / (weights @ totals))
    low, high = np.quantile(np.mean(samples, axis=0), [.025, .975])
    return dict(difference=float(np.mean([delta[truth == c].mean() for c in (0, 1)])),
                bootstrap_low=float(low), bootstrap_high=float(high))


def analyze(reference, output, anchors):
    reference, output = Path(reference), Path(output)
    if output.exists():
        raise FileExistsError(output)
    provenance = json.loads((reference / 'provenance.json').read_text())
    entries = sorted(provenance['collections'], key=lambda r: r['epoch'])
    if not set(anchors) <= {e['epoch'] for e in entries}:
        raise ValueError('An anchor is missing from the tuned reference')
    readouts = np.load(reference / 'selected_readouts.npz', allow_pickle=False)
    previous = pd.read_csv(reference / 'predictions.csv')
    cohort = previous[(previous.epoch == entries[0]['epoch']) & (previous.method == 'tuned_default')]
    cohort = cohort.reset_index(drop=True)
    if cohort.unit_uid.duplicated().any() or cohort.empty:
        raise ValueError('Invalid evaluation cohort')
    truth = (cohort.true_label.to_numpy() == 'Vip').astype(int)
    animals = cohort.animal.to_numpy()
    if any(len(set(cohort.loc[cohort.animal == a, 'true_label'])) != 1 for a in set(animals)):
        raise ValueError('Class-stratified animal bootstrap expects single-class animals')
    training = pd.read_csv(reference / 'training_folds.csv')
    if set(training.animal) & set(animals):
        raise ValueError('Training/evaluation animal overlap')
    store = ArtifactStore(provenance['config']['store'])
    metrics, predictions, differences = [], [], []
    cache = {}
    for entry in entries:
        epoch = entry['epoch']
        verify_pooling(store, entries[0]['collection_id'], entry['collection_id'], dataset=None)
        values, rows = load_unit_means(store, [entry['collection_id']], max_rows=10000,
            row_filter=lambda r: r['cell_type'] in {'Sst', 'Vip'} and r['firing_rate_hz'] > 0)
        for row in rows:
            row.pop('collection_id')
        if digest(rows) != provenance['metadata_identity']:
            raise ValueError('Neuron metadata differs from tuned reference')
        lookup = {r['unit_uid']: i for i, r in enumerate(rows)}
        for row in cohort.itertuples():
            metadata = rows[lookup[row.unit_uid]]
            if (metadata['subject_uid'], metadata['cell_type'], metadata['split']) != (row.animal, row.true_label, 'eval'):
                raise ValueError('Evaluation neuron identity changed')
        x = values[[lookup[u] for u in cohort.unit_uid]].astype(float)
        for variant in VARIANTS:
            methods = [('refit', epoch)] + [(f'retain_e{source}', source) for source in anchors if source <= epoch]
            for method, source in methods:
                key = f'e{source}_{variant}'
                # Native-coordinate coefficients include the source scaler's mean/SD.
                score = x @ readouts[f'{key}_coef'] + readouts[f'{key}_intercept']
                predicted = (score > readouts[f'{key}_threshold']).astype(int)
                if source == epoch:
                    expected = previous.query('epoch == @epoch and method == @variant').set_index('unit_uid').loc[cohort.unit_uid]
                    np.testing.assert_array_equal(predicted, (expected.prediction == 'Vip').astype(int))
                    np.testing.assert_allclose(score, expected.score, atol=1e-10, rtol=1e-10)
                cache[variant, method, epoch] = predicted
                metrics.append(dict(variant=variant, method=method, source_epoch=source, epoch=epoch,
                    balanced_accuracy=float(balanced_accuracy_score(truth, predicted)),
                    auc=float(roc_auc_score(truth, score)),
                    sst_recall=float(np.mean(predicted[truth == 0] == 0)),
                    vip_recall=float(np.mean(predicted[truth == 1] == 1)),
                    vip_correct=int(np.sum(predicted[truth == 1] == 1)), neurons=len(truth), animals=len(set(animals))))
                for row, pred, value in zip(cohort.itertuples(), predicted, score):
                    predictions.append(dict(variant=variant, method=method, source_epoch=source, epoch=epoch,
                        unit_uid=row.unit_uid, animal=row.animal, true_label=row.true_label,
                        prediction='Vip' if pred else 'Sst', score=float(value)))
                if method != 'refit':
                    for comparison, baseline in [('against_current_refit', cache[variant, 'refit', epoch]),
                                                  ('against_own_source', cache[variant, method, source])]:
                        differences.append(dict(variant=variant, method=method, source_epoch=source, epoch=epoch,
                            comparison=comparison, **bootstrap_difference(truth, animals, baseline, predicted)))
        print(f'E{epoch}: evaluated both tuned families, including {sum(s <= epoch for s in anchors)} retained decoders', flush=True)
    output.mkdir(parents=True)
    for name, records in [('metrics', metrics), ('predictions', predictions), ('paired_differences', differences)]:
        pd.DataFrame(records).to_csv(output / f'{name}.csv', index=False)
    write_json(output / 'provenance.json', dict(reference=str(reference.resolve()), anchors=anchors, collections=entries,
        reference_files={name: file_digest(reference / name) for name in ['provenance.json', 'selected_readouts.npz', 'selection.csv', 'predictions.csv']},
        implementation=implementation_stamp(),
        protocol='Reuse the source epoch decoder, including source scaling, weights, intercept and cutoff. Native-coordinate coefficients already incorporate source standardization. No fitting, target normalization, alignment, or threshold adjustment.',
        selection='Each source decoder was selected using only pretraining-animal OOF scores. All prespecified source epochs are reported; no source is selected using evaluation labels.',
        validation='All refit predictions/scores and source-epoch retained predictions reproduce the previous tuning run.',
        uncertainty='2000 paired animal bootstraps stratified by cell type, conditional on models, with three SST and two VIP evaluation animals. Intervals are descriptive and not adjusted for multiple comparisons.',
        caveat='Exploratory reuse of the previously inspected evaluation animals.'))
    render(output, pd.DataFrame(metrics), anchors)


def render_retention_slides(metrics, output):
    """Separate slide figures for refits and the two early retained readouts."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    styles = [('refit', 'Refit each epoch', '#808080'),
              ('retain_e5', 'Retain E5 decoder', '#287DB5'),
              ('retain_e10', 'Retain E10 decoder', '#DE891B')]
    selected = metrics[metrics.method.isin([row[0] for row in styles])]
    lower = 5 * np.floor((100 * selected.balanced_accuracy.min() - 2) / 5)
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 16,
                         'text.color': '#292929', 'axes.labelcolor': '#333333',
                         'xtick.color': '#505050', 'ytick.color': '#505050'}):
        for variant in ('tuned_threshold', 'tuned_default'):
            fig, ax = plt.subplots(figsize=(10.8, 8.6))
            fig.subplots_adjust(left=.13, right=.97, top=.82, bottom=.22)
            for method, label, color in styles:
                table = selected.query('variant == @variant and method == @method').sort_values('epoch')
                expected = np.arange(10 if method == 'retain_e10' else 5, 51, 5)
                np.testing.assert_array_equal(table.epoch, expected)
                if method != 'refit':
                    source = int(method.removeprefix('retain_e'))
                    refit = selected.query('variant == @variant and method == "refit" and epoch == @source')
                    np.testing.assert_allclose(table.balanced_accuracy.iloc[0], refit.balanced_accuracy.iloc[0])
                ax.plot(table.epoch, table.balanced_accuracy * 100, color=color, label=label,
                        linewidth=3.2, marker='o', markersize=7.5,
                        markeredgecolor='white', markeredgewidth=1.2)
                if method in ('refit', 'retain_e5'):
                    endpoint = table.iloc[-1]
                    ax.annotate(f'{100 * endpoint.balanced_accuracy:.1f}%',
                                xy=(endpoint.epoch, 100 * endpoint.balanced_accuracy),
                                xytext=(-7, -22 if method == 'refit' else 12),
                                textcoords='offset points', ha='right', color=color, fontsize=15)
            title = 'Logreg · tuned scaling + C' + (' + threshold' if variant == 'tuned_threshold' else '')
            ax.set_title(f'VB cell type · SST / VIP\n{title}', fontsize=21, pad=22, linespacing=1.5)
            ax.set(xlabel='Pretraining epoch', ylabel='Balanced accuracy (%)',
                   xlim=(3, 52), ylim=(lower, 100), xticks=[5, 10, 20, 30, 40, 50],
                   yticks=np.arange(lower, 101, 5))
            ax.xaxis.labelpad = 9
            ax.yaxis.labelpad = 12
            ax.spines[['top', 'right']].set_visible(False)
            for side in ('left', 'bottom'):
                ax.spines[side].set_color('#B0B0B0')
                ax.spines[side].set_linewidth(1.2)
            ax.tick_params(length=5, width=1.2, color='#B0B0B0', pad=7)
            ax.grid(axis='y', color='#E8E8E8', linewidth=1.2)
            ax.set_axisbelow(True)
            ax.legend(loc='upper center', bbox_to_anchor=(.5, -.19), ncol=3,
                      frameon=False, fontsize=13.5, columnspacing=1.5, handlelength=2.5)
            fig.savefig(output / f'vb_cell_retention_{variant}.png', dpi=220, facecolor='white')
            plt.close(fig)


def render(output, metrics, anchors):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#D55E00', '#6A3D9A']
    for metric, ylabel, filename in [('balanced_accuracy', 'Balanced accuracy (%)', 'tuned_decoder_retention.png'),
                                     ('auc', 'ROC AUC (%)', 'tuned_decoder_retention_auc.png')]:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained', sharey=True)
        for ax, (variant, title) in zip(axes, VARIANTS.items()):
            table = metrics.query('variant == @variant and method == "refit"')
            ax.plot(table.epoch, 100 * table[metric], 'o-', color='#777777', linewidth=3, label='Refit each epoch')
            for source, color in zip(anchors, colors):
                method = f'retain_e{source}'
                table = metrics.query('variant == @variant and method == @method')
                ax.plot(table.epoch, 100 * table[metric], color=color, linewidth=1.8,
                    marker='D' if len(table) == 1 else 'o', markersize=8 if len(table) == 1 else 4,
                    markerfacecolor='none' if len(table) == 1 else color, label=f'Retain E{source}')
            ax.set(title=title, xlabel='Embedding checkpoint epoch', ylabel=ylabel,
                   xticks=[5, 10, 20, 30, 40, 50], xlim=(3, 52))
            ax.grid(axis='y', alpha=.15)
            ax.spines[['top', 'right']].set_visible(False)
        values = 100 * metrics[metric]
        axes[0].set_ylim(np.floor(values.min() - 1), min(100, np.ceil(values.max() + 1)))
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside upper center', ncol=7, frameon=False, fontsize=9)
        fig.savefig(output / filename, dpi=200)
        plt.close(fig)
