"""Transfer fixed cell-type decoder weights directly between checkpoint embeddings."""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from .brain_region_decoding import paired_animal_bootstrap
from .collections import load_unit_means
from .region_probe_directions import fit_region_readout
from .store import ArtifactStore, digest, file_digest, implementation_stamp, write_json
from .vb_pretrain_epoch_decoding import write_table
from .vc_region_decoding import verify_pooling


def fit_readouts(matrices, labels, train):
    """Fit only the explicitly selected pretraining neurons at each epoch."""
    classes = np.unique(labels[train])
    if list(classes) != ['Sst', 'Vip']:
        raise ValueError('Expected Sst/Vip binary task')
    return {epoch: fit_region_readout(x[train].astype(float), labels[train], classes)
            for epoch, x in matrices.items()}


def analyze(collections_path, baseline_path, output, store_root='artifacts'):
    entries = sorted(json.loads(Path(collections_path).read_text()), key=lambda row: row['epoch'])
    if {5, 10} - {entry['epoch'] for entry in entries}:
        raise ValueError('E5 and E10 anchors are required')
    baseline_path, output = Path(baseline_path), Path(output)
    if output.exists():
        raise ValueError('Choose a new output directory')
    baseline_digest = file_digest(baseline_path / 'predictions.csv')
    with (baseline_path / 'predictions.csv').open() as stream:
        previous = {(int(r['epoch']), r['unit_uid']): r for r in csv.DictReader(stream)
                    if r['task'] == 'cell_type' and r['protocol'] == 'unseen_eval_animals' and int(r['epoch']) > 0}
    store = ArtifactStore(store_root)
    rows, matrices = None, {}
    for entry in entries:
        verify_pooling(store, entries[0]['collection_id'], entry['collection_id'], dataset=None)
        x, current = load_unit_means(store, [entry['collection_id']], max_rows=10000,
            row_filter=lambda r: r['cell_type'] in {'Sst', 'Vip'} and r['firing_rate_hz'] > 0)
        for row in current:
            row.pop('collection_id')
        if rows is not None and digest(rows) != digest(current):
            raise ValueError('Neuron identities, order, or metadata changed')
        rows = current
        matrices[entry['epoch']] = x
    labels = np.array([r['cell_type'] for r in rows])
    animals = np.array([r['subject_uid'] for r in rows])
    splits = np.array([r['split'] for r in rows])
    train, test = np.flatnonzero(splits == 'pretrain'), np.flatnonzero(splits == 'eval')
    if set(splits) != {'pretrain', 'eval'} or set(animals[train]) & set(animals[test]):
        raise ValueError('Invalid animal partitions')
    if len(previous) != len(test)*len(entries):
        raise ValueError('Reference prediction coverage differs')
    models = fit_readouts(matrices, labels, train)
    metrics, predictions, differences = [], [], []
    cache, archive = {}, {}
    truth, groups = labels[test], animals[test]
    for epoch, x in matrices.items():
        for method, source in [('refit', epoch), ('frozen_e5', 5), ('frozen_e10', 10)]:
            model = models[source]
            # Both weights and intercept remain frozen. No alignment or recentering.
            scores = model.decision_function(x[test].astype(float))
            predicted = model.classes_[(scores > 0).astype(int)]
            if not np.array_equal(predicted, model.predict(x[test].astype(float))):
                raise ValueError('Score sign and classifier predictions disagree')
            if method == 'refit':
                for i, prediction in zip(test, predicted):
                    old = previous[epoch, rows[i]['unit_uid']]
                    if old['prediction'] != prediction or old['true_label'] != labels[i] or old['animal'] != animals[i]:
                        raise ValueError('Refitted decoder does not reproduce saved baseline predictions')
            cache[epoch, method] = predicted
            metrics.append(dict(epoch=epoch, method=method, decoder_epoch=source, neurons=len(test),
                animals=len(set(groups)), balanced_accuracy=float(balanced_accuracy_score(truth, predicted)),
                sst_recall=float(np.mean(predicted[truth == 'Sst'] == 'Sst')),
                vip_recall=float(np.mean(predicted[truth == 'Vip'] == 'Vip')),
                vip_predictions=int(np.sum(predicted == 'Vip')),
                auc=float(roc_auc_score(truth == 'Vip', scores))))
            for i, prediction, score in zip(test, predicted, scores):
                predictions.append(dict(epoch=epoch, method=method, decoder_epoch=source,
                    unit_uid=rows[i]['unit_uid'], animal=animals[i], true_label=labels[i],
                    prediction=prediction, vip_score=float(score)))
            print(f"E{epoch} {method}: BA={metrics[-1]['balanced_accuracy']:.4f}, "
                  f"VIP recall={metrics[-1]['vip_recall']:.4f}, AUC={metrics[-1]['auc']:.4f}", flush=True)
        archive[f'e{epoch}_weights'] = models[epoch].coef_
        archive[f'e{epoch}_intercept'] = models[epoch].intercept_
    for epoch in matrices:
        for method, source in [('frozen_e5', 5), ('frozen_e10', 10)]:
            for reference, baseline in [('refit_same_epoch', cache[epoch, 'refit']),
                                         ('frozen_at_source_epoch', cache[source, method])]:
                candidate = cache[epoch, method]
                low, high = paired_animal_bootstrap(truth, groups, baseline, candidate)
                differences.append(dict(epoch=epoch, method=method, reference=reference,
                    difference=float(balanced_accuracy_score(truth, candidate)-balanced_accuracy_score(truth, baseline)),
                    bootstrap_low=float(low), bootstrap_high=float(high)))
    if file_digest(baseline_path / 'predictions.csv') != baseline_digest:
        raise ValueError('Reference predictions changed during analysis')
    output.mkdir(parents=True)
    for name, records in [('metrics', metrics), ('predictions', predictions), ('paired_differences', differences)]:
        write_table(output / f'{name}.csv', records)
    np.savez_compressed(output / 'decoder_weights.npz', classes=np.array(['Sst','Vip']), **archive)
    write_json(output / 'provenance.json', dict(collections=entries, implementation=implementation_stamp(),
        reference_predictions=dict(path=str(baseline_path/'predictions.csv'), sha256=baseline_digest),
        protocol='Fit LDA auto shrinkage equal priors on pretraining labeled neurons; direct transfer of fixed weights and intercept to eval animals; no alignment, normalization, recalibration, or eval fitting',
        selection='Positive-rate Sst/Vip neurons; matched neurons and pooling across all epochs',
        verified_baseline_predictions=len(previous), metadata_identity=digest(rows),
        training_neurons=len(train), training_animals=len(set(animals[train])),
        evaluation_neurons=len(test), evaluation_animals=len(set(groups)),
        uncertainty='2000 paired animal bootstrap draws; fixed predictions; no multiple comparison adjustment'))
    render(output, metrics)


def render(output, metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout='constrained')
    for method, label, color in [('refit','Refit each epoch','#555555'),
                                  ('frozen_e5','Frozen E5 decoder','#2878b5'),
                                  ('frozen_e10','Frozen E10 decoder','#df8324')]:
        table = [r for r in metrics if r['method'] == method]
        for ax, field in zip(axes, ('balanced_accuracy','sst_recall','vip_recall')):
            ax.plot([r['epoch'] for r in table], [100*r[field] for r in table], 'o-', color=color, label=label)
    for ax, title in zip(axes, ('Cell-type balanced accuracy','SST recall (198 neurons)','VIP recall (14 neurons)')):
        ax.set(title=title, xlabel='Embedding checkpoint epoch', ylabel='Percent', ylim=(0,103), xticks=list(range(5,51,5)))
        ax.spines[['top','right']].set_visible(False)
    axes[0].axhline(50, color='#999999', linestyle=':', linewidth=1)
    axes[0].legend(fontsize=9)
    fig.savefig(Path(output)/'frozen_cell_decoding.png', dpi=200)
    plt.close(fig)
