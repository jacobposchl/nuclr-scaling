"""Retained LDA region decoders on the established held-out animal cohort."""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import recall_score

from .collections import load_unit_means
from .region_probe_directions import fit_region_readout
from .store import ArtifactStore, digest, file_digest, write_json
from .vb_pretrain_epoch_decoding import write_table
from .vc_region_decoding import verify_pooling


def analyze(collections_path, reference, previous, output, anchors):
    reference, previous, output = Path(reference), Path(previous), Path(output)
    if output.exists():
        raise ValueError('Choose a new output directory')
    entries = sorted(json.loads(Path(collections_path).read_text()), key=lambda r: r['epoch'])
    if not set(anchors).issubset({r['epoch'] for r in entries}):
        raise ValueError('Missing requested decoder checkpoint')
    with (reference / 'predictions.csv').open() as stream:
        records = [r for r in csv.DictReader(stream) if r['task'] == 'brain_region' and int(r['epoch']) == 5]
    train_rows = [r for r in records if r['protocol'] == 'pretrain_animal_cv']
    test_rows = [r for r in records if r['protocol'] == 'unseen_eval_animals']
    if set(r['animal'] for r in train_rows) & set(r['animal'] for r in test_rows):
        raise ValueError('Animal overlap')
    labels = np.array([r['true_label'] for r in train_rows])
    truth = np.array([r['true_label'] for r in test_rows])
    classes, evaluated = np.unique(labels), np.unique(truth)
    with previous.open() as stream:
        expected = {(int(r['epoch']), r['method']): float(r['balanced_accuracy']) for r in csv.DictReader(stream)}
    store = ArtifactStore()
    models, metrics, predictions, identity = {}, [], [], None
    for entry in entries:
        epoch = entry['epoch']
        verify_pooling(store, entries[0]['collection_id'], entry['collection_id'], dataset=None)
        values, rows = load_unit_means(store, [entry['collection_id']], max_rows=100000)
        for row in rows:
            row.pop('collection_id')
        current = digest(rows)
        if identity is not None and current != identity:
            raise ValueError('Neuron identities or metadata changed across epochs')
        identity = current
        lookup = {r['unit_uid']: i for i, r in enumerate(rows)}
        train = np.array([lookup[r['unit_uid']] for r in train_rows])
        test = np.array([lookup[r['unit_uid']] for r in test_rows])
        for split, indices, cohort in [('pretrain', train, train_rows), ('eval', test, test_rows)]:
            if any(rows[i]['split'] != split or rows[i]['subject_uid'] != r['animal'] for i, r in zip(indices, cohort)):
                raise ValueError('Reference cohort changed')
        if epoch in anchors:
            models[epoch] = fit_region_readout(values[train].astype(float), labels, classes)
        for source, model in models.items():
            predicted = model.predict(values[test].astype(float))
            score = float(recall_score(truth, predicted, labels=evaluated, average='macro'))
            key = epoch, 'refit' if source == epoch else f'fixed_e{source}'
            if key in expected:
                np.testing.assert_allclose(score, expected[key], atol=1e-14, rtol=0)
            metrics.append(dict(epoch=epoch, decoder_epoch=source, balanced_accuracy=score,
                                neurons=len(test), animals=len(set(r['animal'] for r in test_rows))))
            predictions.extend(dict(epoch=epoch, decoder_epoch=source, unit_uid=r['unit_uid'],
                                    animal=r['animal'], true_label=r['true_label'], prediction=p)
                               for r, p in zip(test_rows, predicted))
        print(f'E{epoch}: evaluated {len(models)} retained region decoders', flush=True)
    output.mkdir(parents=True)
    write_table(output / 'metrics.csv', metrics)
    write_table(output / 'predictions.csv', predictions)
    write_json(output / 'provenance.json', dict(collections=entries, decoder_epochs=anchors,
        protocol='Equal-prior LDA, lsqr, automatic covariance shrinkage; fit pretraining animals only',
        retention='Freeze coefficients and intercept; apply to source epoch and later raw embeddings',
        metadata_identity=identity, reference_predictions_sha256=file_digest(reference / 'predictions.csv'),
        validation='All source-epoch scores and existing E5/E10 curves reproduce the prior region analysis'))
    render(output, metrics, anchors)


def render(output, metrics, anchors):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4.6), layout='constrained')
    colors = ['#1b9e77', '#e6ab02', '#7570b3', '#d95f02', '#1f78b4', '#e7298a']
    for source, color in zip(anchors, colors):
        table = [r for r in metrics if r['decoder_epoch'] == source]
        single = len(table) == 1
        ax.plot([r['epoch'] for r in table], [100*r['balanced_accuracy'] for r in table],
                color=color, linestyle='-', marker='D' if single else 'o',
                markersize=6 if single else 4, label=f'Retain E{source}')
    ax.set(title='Region decoding on held-out animals', ylabel='Balanced accuracy (%)',
           xlabel='Pretraining epoch', xticks=anchors, ylim=(47, 59))
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc='lower right', ncol=2)
    fig.savefig(Path(output) / 'region_decoder_retention.png', dpi=220)
    plt.close(fig)
