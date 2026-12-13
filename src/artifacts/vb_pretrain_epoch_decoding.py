"""Matched epoch probes with an explicit encoder-pretraining animal boundary."""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, recall_score

from .brain_region_decoding import animal_folds, beryl_gray_mapping, paired_animal_bootstrap, region_cohorts, region_probe
from .collections import load_unit_means
from .store import ArtifactStore, digest, file_digest, implementation_stamp, write_json
from .vc_region_decoding import verify_pooling


def write_table(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(collections, store_root, output, atlas_directory):
    store = ArtifactStore(store_root)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    entries = sorted(collections, key=lambda entry: entry['epoch'])
    mapping = beryl_gray_mapping(Path(atlas_directory))
    first = entries[0]['collection_id']
    matrices, rows = {}, None
    for entry in entries:
        verify_pooling(store, first, entry['collection_id'], dataset=None)
        values, current = load_unit_means(store, [entry['collection_id']], max_rows=1_000_000)
        for row in current:
            row.pop('collection_id')
        if rows is not None and digest(current) != digest(rows):
            raise ValueError('Neuron metadata or ordering changed across epochs')
        rows = current
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite embeddings')
        matrices[entry['epoch']] = values
    splits = np.array([r['split'] for r in rows])
    animals = np.array([r['subject_uid'] for r in rows])
    if set(splits) != {'pretrain', 'eval'} or set(animals[splits == 'pretrain']) & set(animals[splits == 'eval']):
        raise ValueError('Invalid or overlapping animal partitions')
    pretrain = np.flatnonzero(splits == 'pretrain')
    cohorts, coverage = region_cohorts([rows[i] for i in pretrain], mapping)
    region_indices = pretrain[cohorts['allen_visual_behavior']]
    allowed_regions = {mapping[rows[i]['brain_region']] for i in region_indices}
    definitions = {
        'brain_region': np.array([i for i, r in enumerate(rows) if r['firing_rate_hz'] > 0
                                  and mapping[r['brain_region']] in allowed_regions]),
        'cell_type': np.array([i for i, r in enumerate(rows) if r['firing_rate_hz'] > 0
                               and r['cell_type'] in {'Sst', 'Vip'}]),
    }
    metrics, recalls, differences, predictions, counts = [], [], [], [], []
    for task, selected in definitions.items():
        labels = np.array([mapping[rows[i]['brain_region']] if task == 'brain_region' else rows[i]['cell_type']
                           for i in selected])
        train = np.flatnonzero(splits[selected] == 'pretrain')
        test = np.flatnonzero(splits[selected] == 'eval')
        classes = np.unique(labels[train])
        if not set(labels[test]).issubset(classes):
            raise ValueError('Evaluation contains a class absent from probe training')
        folds = animal_folds(labels[train], animals[selected[train]])
        for split in ('pretrain', 'eval'):
            for label in classes:
                members = selected[(splits[selected] == split) & (labels == label)]
                counts.append(dict(task=task, split=split, label=label, neurons=len(members),
                                   animals=len(set(animals[members]))))
        cache = {}
        for epoch in [0, *matrices]:
            x = (np.array([[r['firing_rate_hz']] for r in rows]) if epoch == 0 else matrices[epoch])[selected]
            cv, fold_ids, _ = region_probe(x[train].astype(float), labels[train], folds)
            model = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto',
                                               priors=np.full(len(classes), 1 / len(classes)))
            model.fit(x[train].astype(float), labels[train])
            heldout = model.predict(x[test].astype(float))
            for protocol, indices, predicted, ids in (
                ('pretrain_animal_cv', train, cv, fold_ids),
                ('unseen_eval_animals', test, heldout, np.full(len(test), -1)),
            ):
                truth = labels[indices]
                metric = dict(task=task, protocol=protocol, epoch=epoch,
                              representation='firing_rate' if epoch == 0 else 'embedding',
                              neurons=len(indices), animals=len(set(animals[selected[indices]])),
                              classes=len(classes), evaluated_classes=len(set(truth)),
                              balanced_accuracy=float(balanced_accuracy_score(truth, predicted)))
                metrics.append(metric)
                cache[protocol, epoch] = predicted
                for label, recall in zip(classes, recall_score(truth, predicted, labels=classes,
                                                               average=None, zero_division=0)):
                    recalls.append(dict(task=task, protocol=protocol, epoch=epoch, label=label,
                                        recall=float(recall), neurons=int((truth == label).sum())))
                for index, prediction, fold in zip(indices, predicted, ids):
                    row = rows[selected[index]]
                    predictions.append(dict(task=task, protocol=protocol, epoch=epoch,
                        unit_uid=row['unit_uid'], animal=row['subject_uid'], fold=int(fold),
                        true_label=labels[index], prediction=prediction))
                print(f"{task} {protocol} E{epoch}: {metric['balanced_accuracy']:.4f}", flush=True)
        for protocol, indices in [('pretrain_animal_cv', train), ('unseen_eval_animals', test)]:
            for epoch in list(matrices)[1:]:
                baseline, candidate = cache[protocol, entries[0]['epoch']], cache[protocol, epoch]
                low, high = paired_animal_bootstrap(labels[indices], animals[selected[indices]], baseline, candidate)
                differences.append(dict(task=task, protocol=protocol, reference_epoch=entries[0]['epoch'],
                    epoch=epoch, difference=float(balanced_accuracy_score(labels[indices], candidate)
                        - balanced_accuracy_score(labels[indices], baseline)), bootstrap_low=float(low), bootstrap_high=float(high)))
    for name, table in [('metrics', metrics), ('class_recall', recalls), ('epoch_differences', differences),
                        ('predictions', predictions), ('cohort_counts', counts), ('region_coverage', coverage)]:
        write_table(output / f'{name}.csv', table)
    write_json(output / 'provenance.json', dict(collections=entries, implementation=implementation_stamp(),
        probe='LDA lsqr automatic shrinkage, equal priors; no tuning',
        validation='Five stratified animal folds seed42 within pretraining; separate fit on all pretraining to predict eval',
        region_selection='Beryl gray matter >=50 neurons and >=5 animals in pretraining only; positive firing rate',
        cell_selection='Optotagged Sst/Vip, positive firing rate',
        metadata_identity=digest(rows), atlas_files={name: file_digest(Path(atlas_directory)/name)
            for name in ('allen_structure_tree.csv', 'beryl.npy')},
        uncertainty='2000 paired animal bootstrap draws versus E5; fixed predictions, no multiplicity adjustment'))
    render(output, metrics)
    write_json(output / 'completed.json', dict(state='complete', checkpoints=len(entries)))


def render(output, metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    for ax, task, title in zip(axes, ('cell_type', 'brain_region'), ('Cell type (Sst / Vip)', 'Brain region (Beryl)')):
        for protocol, label, color in [('pretrain_animal_cv', 'Pretraining animals: animal CV', '#3265a8'),
                                       ('unseen_eval_animals', 'Unseen evaluation animals', '#d47720')]:
            table = [r for r in metrics if r['task'] == task and r['protocol'] == protocol]
            epochs = [r for r in table if r['epoch'] > 0]
            ax.plot([r['epoch'] for r in epochs], [100*r['balanced_accuracy'] for r in epochs], 'o-', label=label, color=color)
            ax.axhline(100*table[0]['balanced_accuracy'], color=color, linestyle=':', alpha=.7)
        ax.set(title=title, xlabel='Pretraining epoch', ylabel='Balanced accuracy (%)', xticks=list(range(5,51,5)))
        ax.spines[['top','right']].set_visible(False)
        ax.legend(fontsize=8)
    fig.savefig(output / 'decoding_epochs.png', dpi=200)
    plt.close(fig)
