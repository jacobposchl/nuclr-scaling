"""Plain inductive VB probes, class geometry, and sequential direction removal.

Run only inside an authorized Slurm CPU step. Cached raw embeddings are reused;
all probes and geometric summaries are newly computed, without tuning.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import warnings

import numpy as np
from scipy.linalg import null_space
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score

from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
from src.artifacts.tracking import read_receipt, tracked_execution

EMBEDDINGS = 'a2b18d7c39d595dbb94ba86cb1c478e1089234f9766775efc6fdbc1717c94358'
REFERENCE = '42b135974cafc7a7407361c3e0822727d931472169b263c2234ed00999e750ce'
EPOCHS = (5, 10, 15, 20, 25, 30)
CLASSES = np.array(['Sst', 'Vip'])
PARAMETERS = dict(C=1.0, class_weight=None, solver='newton-cg', max_iter=1000, tol=1e-4)


def csv_write(path, records):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def fit(x, y):
    model = LogisticRegression(**PARAMETERS)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(x, y)
    np.testing.assert_array_equal(model.classes_, CLASSES)
    if model.n_iter_[0] >= PARAMETERS['max_iter']:
        raise RuntimeError('Logistic regression reached its iteration limit')
    return model


def evaluate(y, predictions, scores):
    recalls = recall_score(y, predictions, labels=CLASSES, average=None)
    return dict(balanced_accuracy=float(balanced_accuracy_score(y, predictions)),
                sst_recall=float(recalls[0]), vip_recall=float(recalls[1]),
                roc_auc=float(roc_auc_score(y == 'Vip', scores)))


def bootstrap(y, animals, predictions, repeats=2000):
    """Paired animal resampling within cell type; conditional on fitted heads."""
    subjects, inverse = np.unique(animals, return_inverse=True)
    labels = []
    for subject in subjects:
        values = np.unique(y[animals == subject])
        if len(values) != 1:
            raise ValueError('Expected one optotagged genotype per animal')
        labels.append(values[0])
    labels = np.array(labels)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(42)
    draws = np.zeros((repeats, len(predictions)))
    for label in CLASSES:
        selected = np.flatnonzero(labels == label)
        weights = rng.multinomial(len(selected), np.full(len(selected), 1 / len(selected)), repeats)
        total = weights @ counts[selected]
        for j, prediction in enumerate(predictions):
            correct = np.bincount(inverse, weights=(prediction == y).astype(float))
            draws[:, j] += .5 * (weights @ correct[selected]) / total
    return draws


def geometry(x):
    """Population covariance trace and participation ratio, without scaling."""
    centered = x - x.mean(axis=0)
    scatter = centered @ centered.T if len(x) < x.shape[1] else centered.T @ centered
    trace = float(np.sum(centered * centered))
    denominator = float(np.sum(scatter * scatter))
    return dict(total_variance=trace / len(x),
                participation_ratio=trace * trace / denominator if denominator > 0 else 0.)


def remove_direction(basis, coefficients):
    unit = coefficients / np.linalg.norm(coefficients)
    direction = basis @ unit
    remaining = basis @ null_space(unit[None, :])
    return remaining, direction


def validate_math():
    """Independent known-geometry and projection checks on a compute node."""
    rng = np.random.default_rng(17)
    one = np.arange(-3., 4.)[:, None] * np.array([[1., 2., -1.]])
    np.testing.assert_allclose(geometry(one)['participation_ratio'], 1.)
    isotropic = np.vstack((np.eye(4), -np.eye(4)))
    np.testing.assert_allclose(geometry(isotropic)['participation_ratio'], 4.)
    rot, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    np.testing.assert_allclose(list(geometry(isotropic).values()), list(geometry(isotropic @ rot).values()))
    basis = np.eye(12)
    removed = []
    x = rng.normal(size=(40, 12))
    for _ in range(4):
        basis, direction = remove_direction(basis, rng.normal(size=basis.shape[1]))
        removed.append(direction)
    directions = np.array(removed)
    np.testing.assert_allclose(directions @ directions.T, np.eye(4), atol=1e-12)
    np.testing.assert_allclose(directions @ basis, 0., atol=1e-12)
    np.testing.assert_allclose(basis.T @ basis, np.eye(8), atol=1e-12)
    np.testing.assert_allclose((x @ basis) @ basis.T, x - (x @ directions.T) @ directions, atol=1e-12)
    np.testing.assert_allclose(np.sum(x*x), np.sum((x@basis)**2) + np.sum((x@directions.T)**2))
    return dict(known_rank_one=True, isotropic_rank_four=True, rotation_invariance=True,
                sequential_projection_identity=True, orthogonality=True, energy_decomposition=True)


def load_inputs(store, output):
    source = store.path('analyses', EMBEDDINGS)
    manifest = store.read('analyses', EMBEDDINGS, verify=False)
    refpath = store.path('analyses', REFERENCE)
    refmanifest = store.read('analyses', REFERENCE, verify=False)
    data, entries, hashes = {}, [], {}
    original_cohort = None
    for epoch in EPOCHS:
        prefix = f'E{epoch}'
        for relative in (f'{prefix}/data.npz', f'{prefix}/cohort.csv', f'{prefix}/provenance.json'):
            actual = file_digest(source / relative)
            if actual != manifest['files'][relative]:
                raise ValueError('Cached input checksum mismatch: ' + relative)
            hashes[relative] = actual
        with np.load(source / prefix / 'data.npz', allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in
                      ('train_features', 'eval_features', 'labels', 'animals', 'splits', 'unit_uid')}
        with (source / prefix / 'cohort.csv').open() as stream:
            cohort = list(csv.DictReader(stream))
        if original_cohort is None:
            original_cohort = cohort
            shutil.copy2(source / prefix / 'cohort.csv', output / 'cohort.csv')
        elif original_cohort != cohort:
            raise ValueError('Cohort order differs across epochs')
        for key, field in (('labels', 'cell_type'), ('animals', 'subject_uid'),
                           ('splits', 'split'), ('unit_uid', 'unit_uid')):
            np.testing.assert_array_equal(arrays[key], [row[field] for row in cohort])
        train = arrays['splits'] == 'pretrain'
        test = arrays['splits'] == 'eval'
        if not np.all(train | test) or set(arrays['animals'][train]) & set(arrays['animals'][test]):
            raise ValueError('Invalid split or animal leakage')
        if (len(set(arrays['animals'][train])), len(set(arrays['animals'][test]))) != (27, 5):
            raise ValueError('Unexpected animal counts')
        if arrays['train_features'].shape != (1190, 256) or arrays['eval_features'].shape != (212, 256):
            raise ValueError('Unexpected cached embedding shape')
        if (int(train.sum()), int(test.sum())) != (1190, 212):
            raise ValueError('Unexpected partition counts')
        for key in ('train_features', 'eval_features'):
            arrays[key] = np.asarray(arrays[key], dtype=np.float64)
            if not np.isfinite(arrays[key]).all():
                raise ValueError('Nonfinite features')
        entry = json.loads((source / prefix / 'provenance.json').read_text())['entry']
        if entry['variant'] != 'VB-only 10.5M' or entry['epoch'] != epoch:
            raise ValueError('Wrong encoder or epoch')
        expected = next(e for e in refmanifest['recipe']['entries'] if
                        e['run_id'] == '1s30rxzc' and e['epoch'] == epoch)
        if entry['collection_id'] != expected['collection_id']:
            raise ValueError('Reference run uses different embeddings')
        arrays['train_labels'] = arrays['labels'][train]
        arrays['test_labels'] = arrays['labels'][test]
        arrays['test_animals'] = arrays['animals'][test]
        arrays['test_ids'] = arrays['unit_uid'][test]
        data[epoch] = arrays
        entries.append(expected)
    # Independently audit encoder session exclusion from the preserved training split.
    relative = 'encoder_training_splits.json'
    if file_digest(refpath / relative) != refmanifest['files'][relative]:
        raise ValueError('Training split evidence checksum mismatch')
    training = next(e for e in json.loads((refpath / relative).read_text()) if e['run_id'] == '1s30rxzc')
    trained = {(d['dataset_id'], str(s)) for d in training['split']['partitions']['pretrain'] for s in d['sessions']}
    heldout = {('allen_visual_behavior', row['session_id']) for row in original_cohort if row['split'] == 'eval'}
    fitting = {('allen_visual_behavior', row['session_id']) for row in original_cohort if row['split'] == 'pretrain'}
    if trained & heldout:
        raise ValueError('Encoder saw held-out sessions')
    if not fitting <= trained:
        raise ValueError('Probe training sessions are outside the encoder pretraining split')
    write_json(output / 'inputs.json', dict(embedding_cache=EMBEDDINGS, reference=REFERENCE,
               entries=entries, consumed_cache_sha256=hashes, encoder_training=training,
               heldout_session_overlap=[], cached_fitted_heads_used=False))
    return data, entries, refmanifest


def readout_analysis(data, folder, store, refmanifest):
    folder.mkdir()
    models, records, all_predictions = {}, [], []
    for epoch in EPOCHS:
        d = data[epoch]
        model = fit(d['train_features'], d['train_labels'])
        models[epoch] = model
        predictions = model.predict(d['eval_features'])
        scores = model.decision_function(d['eval_features'])
        # Require exact agreement with the independently published plain-probe result.
        relative = f'1s30rxzc/E{epoch}/VB_cell_type/predictions.npz'
        path = store.path('analyses', REFERENCE) / relative
        if file_digest(path) != refmanifest['files'][relative]:
            raise ValueError('Plain reference checksum mismatch')
        with np.load(path, allow_pickle=False) as reference:
            np.testing.assert_array_equal(reference['unit_uid'], d['test_ids'])
            np.testing.assert_array_equal(reference['truth'], d['test_labels'])
            np.testing.assert_array_equal(reference['predicted'], predictions)
        np.savez_compressed(folder / f'E{epoch}_head.npz', coef=model.coef_, intercept=model.intercept_,
                            classes=model.classes_, iterations=model.n_iter_)
        frozen = models[5]
        retained = frozen.predict(d['eval_features'])
        retained_scores = frozen.decision_function(d['eval_features'])
        for name, pred, score in (('refit', predictions, scores), ('retain_E5', retained, retained_scores)):
            records.append(dict(epoch=epoch, decoder=name, **evaluate(d['test_labels'], pred, score)))
            all_predictions.append(pred)
        np.savez_compressed(folder / f'E{epoch}_predictions.npz', unit_uid=d['test_ids'],
                            labels=d['test_labels'], animals=d['test_animals'], refit=predictions,
                            retain_E5=retained, refit_scores=scores, retain_E5_scores=retained_scores)
        print(f'READOUT E{epoch}: refit={records[-2]["balanced_accuracy"]:.4f}, retained={records[-1]["balanced_accuracy"]:.4f}', flush=True)
    draws = bootstrap(data[5]['test_labels'], data[5]['test_animals'], all_predictions)
    for j, row in enumerate(records):
        row.update(zip(('ci_low', 'ci_high'), map(float, np.quantile(draws[:, j], [.025, .975]))))
    differences = []
    for j, epoch in enumerate(EPOCHS):
        delta = draws[:, 2*j+1] - draws[:, 2*j]
        differences.append(dict(epoch=epoch, retained_minus_refit=records[2*j+1]['balanced_accuracy']-records[2*j]['balanced_accuracy'],
                                ci_low=float(np.quantile(delta, .025)), ci_high=float(np.quantile(delta, .975))))
    weights = np.stack([models[e].coef_[0] for e in EPOCHS])
    unit = weights / np.linalg.norm(weights, axis=1)[:, None]
    cosine = unit @ unit.T
    np.testing.assert_allclose(np.diag(cosine), 1., atol=1e-12)
    csv_write(folder / 'metrics.csv', records)
    csv_write(folder / 'retained_minus_refit.csv', differences)
    csv_write(folder / 'cosine_similarity.csv', [dict(epoch=e, **{f'E{other}':float(cosine[i,j]) for j,other in enumerate(EPOCHS)}) for i,e in enumerate(EPOCHS)])
    np.savez_compressed(folder / 'bootstrap.npz', balanced_accuracy=draws)
    return models, records, cosine


def geometry_analysis(data, folder):
    folder.mkdir()
    rows, between, matched = [], [], []
    spectra, centroids = {}, {}
    for split, feature_key, label_key in (('pretrain', 'train_features', 'train_labels'), ('eval', 'eval_features', 'test_labels')):
        labels = data[5][label_key]
        sst = np.flatnonzero(labels == 'Sst')
        vip = np.flatnonzero(labels == 'Vip')
        rng = np.random.default_rng(42)
        subsets = [rng.choice(sst, len(vip), replace=False) for _ in range(200)]
        np.save(folder / f'{split}_sst_matched_indices.npy', np.stack(subsets))
        for epoch in EPOCHS:
            x = data[epoch][feature_key]
            means, variance = {}, {}
            for label in CLASSES:
                group = x[labels == label]
                stats = geometry(group)
                means[label] = group.mean(axis=0)
                variance[label] = stats['total_variance']
                rows.append(dict(epoch=epoch, split=split, cell_type=label, neurons=len(group), **stats))
                centered = group - means[label]
                eig = np.maximum(np.linalg.eigvalsh(centered.T @ centered / len(group))[::-1], 0.)
                spectra[f'{split}_E{epoch}_{label}'] = eig
                centroids[f'{split}_E{epoch}_{label}'] = means[label]
            for j, indices in enumerate(subsets):
                matched.append(dict(epoch=epoch, split=split, sample=j, neurons=len(indices), **geometry(x[indices])))
            delta = means['Vip'] - means['Sst']
            distance_sq = float(delta @ delta)
            within = .5 * (variance['Vip'] + variance['Sst'])
            # Equal class weighting prevents the majority class from dominating scatter.
            between.append(dict(epoch=epoch, split=split, centroid_distance=float(np.sqrt(distance_sq)),
                                balanced_between_variance=.25*distance_sq, balanced_within_variance=within,
                                between_within_ratio=.25*distance_sq/within,
                                normalized_centroid_distance=float(np.sqrt(distance_sq/within))))
    csv_write(folder / 'within_class.csv', rows)
    csv_write(folder / 'between_class.csv', between)
    csv_write(folder / 'sst_matched_samples.csv', matched)
    np.savez_compressed(folder / 'spectra.npz', **spectra)
    np.savez_compressed(folder / 'centroids.npz', **centroids)
    print('GEOMETRY complete: within-class spread/dimensionality and between-class centroid separation', flush=True)
    return rows, between, matched


def removal_analysis(data, folder, baseline):
    folder.mkdir()
    d = data[30]
    x, test = d['train_features'], d['eval_features']
    basis = np.eye(x.shape[1])
    removed, records, predictions = [], [], []
    for k in range(11):
        model = fit(x @ basis, d['train_labels'])
        pred = model.predict(test @ basis)
        scores = model.decision_function(test @ basis)
        if k == 0:
            np.testing.assert_array_equal(pred, baseline.predict(test))
            np.testing.assert_allclose(model.coef_, baseline.coef_, atol=1e-10)
        raw = basis @ model.coef_[0]
        np.testing.assert_allclose(scores, test @ raw + model.intercept_[0], atol=1e-9)
        row = dict(directions_removed=k, remaining_dimensions=basis.shape[1], iterations=int(model.n_iter_[0]),
                   **evaluate(d['test_labels'], pred, scores))
        for split, original in (('pretrain', x), ('eval', test)):
            fraction = geometry(original @ basis)['total_variance'] / geometry(original)['total_variance']
            row[split + '_variance_fraction'] = fraction
        records.append(row)
        predictions.append(pred)
        np.savez_compressed(folder / f'k{k:02d}_head.npz', basis=basis, coef=model.coef_,
                            raw_coef=raw, intercept=model.intercept_, classes=model.classes_, predictions=pred, scores=scores)
        print(f'REMOVAL k={k}: BA={row["balanced_accuracy"]:.4f}', flush=True)
        if k < 10:
            basis, direction = remove_direction(basis, model.coef_[0])
            removed.append(direction)
            directions = np.stack(removed)
            np.testing.assert_allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=1e-11)
            np.testing.assert_allclose(directions @ basis, 0., atol=1e-11)
            np.testing.assert_allclose(directions @ directions.T, np.eye(k+1), atol=1e-11)
    draws = bootstrap(d['test_labels'], d['test_animals'], predictions)
    for j, row in enumerate(records):
        row.update(zip(('ci_low', 'ci_high'), map(float, np.quantile(draws[:,j], [.025,.975]))))
    for split in ('pretrain', 'eval'):
        if np.any(np.diff([r[split+'_variance_fraction'] for r in records]) > 1e-10):
            raise ValueError('Orthogonal removal increased total variance')
    csv_write(folder / 'metrics.csv', records)
    np.savez_compressed(folder / 'predictions.npz', unit_uid=d['test_ids'], labels=d['test_labels'],
                        animals=d['test_animals'], predictions=np.stack(predictions), directions=np.stack(removed), bootstrap=draws)
    values = np.array([r['balanced_accuracy'] for r in records])
    write_json(folder / 'summary.json', dict(baseline=float(values[0]), after_ten=float(values[-1]),
        range_all_states=[float(values.min()),float(values.max())],
        std_across_removal_states=float(values.std()), variance_across_removal_states=float(values.var()),
        variation_interpretation='Descriptive across dependent removal states, not sampling uncertainty; no iteration selected using eval scores.',
        fit_uses_eval=False, removals=10, evaluated_states=11))
    return records


def render(output, readouts, cosine, within, between, matched, removal):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':11, 'axes.spines.top':False, 'axes.spines.right':False,
                         'pdf.fonttype':42, 'svg.fonttype':'none'})
    blue, orange, purple = '#2878B5', '#DB7C24', '#8064A2'
    def save(fig, name):
        for extension in ('png','pdf','svg'):
            fig.savefig(output / f'{name}.{extension}', dpi=180, bbox_inches='tight', facecolor='white')
        plt.close(fig)
    fig, axes = plt.subplots(2,1,figsize=(8,10), gridspec_kw={'height_ratios':[1,1.1]}, layout='constrained')
    for name, title, color in (('refit','Refit at each epoch',orange),('retain_E5','Keep E5 decoder fixed',blue)):
        rows = [r for r in readouts if r['decoder']==name]
        axes[0].plot(EPOCHS,[100*r['balanced_accuracy'] for r in rows],'-o',color=color,label=title)
        axes[0].fill_between(EPOCHS,[100*r['ci_low'] for r in rows],[100*r['ci_high'] for r in rows],color=color,alpha=.10)
    axes[0].set(title='A  Held-out cell-type decoding',xlabel='Pretraining epoch',ylabel='Balanced accuracy (%)',xticks=EPOCHS,ylim=(45,101))
    axes[0].axhline(50,color='.65',ls=':',lw=1); axes[0].legend(loc='lower left'); axes[0].grid(axis='y',alpha=.15)
    low=min(0.7,float(np.floor(cosine.min()*10)/10))
    im=axes[1].imshow(cosine,vmin=low,vmax=1,cmap='Blues')
    for i in range(6):
        for j in range(6):
            axes[1].text(j,i,f'{cosine[i,j]:.2f}',ha='center',va='center',color='white' if cosine[i,j]>(1+low)/2 else '#222222',fontsize=10)
    axes[1].set(title='B  Similarity of refitted decoder directions',xticks=range(6),xticklabels=EPOCHS,
                yticks=range(6),yticklabels=EPOCHS,xlabel='Decoder fitting epoch',ylabel='Decoder fitting epoch')
    fig.colorbar(im,ax=axes[1],label='Signed cosine similarity (toward VIP)',shrink=.8)
    fig.suptitle('VB-only NuCLR · information retention and readout selection',fontsize=14)
    fig.supxlabel('Raw embeddings · unweighted logistic regression · fixed C=1 · default threshold\nShading: 95% paired animal-bootstrap intervals; 5 held-out animals.',fontsize=9)
    save(fig,'01_retention_and_readout')

    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    for row,split in enumerate(('pretrain','eval')):
        for label,color in (('Sst',blue),('Vip',purple)):
            vals=[r for r in within if r['split']==split and r['cell_type']==label]
            initial=vals[0]['total_variance']
            axes[row,0].plot(EPOCHS,[r['total_variance']/initial for r in vals],'-o',label=label.upper(),color=color)
            axes[row,1].plot(EPOCHS,[r['participation_ratio'] for r in vals],'-o',label=label.upper()+' · all neurons',color=color)
        med,lo,hi=[],[],[]
        for epoch in EPOCHS:
            values=[r['participation_ratio'] for r in matched if r['split']==split and r['epoch']==epoch]
            a,b,c=np.quantile(values,[.025,.5,.975]); lo.append(a);med.append(b);hi.append(c)
        axes[row,1].plot(EPOCHS,med,'--',color=blue,label='SST · matched to VIP count')
        axes[row,1].fill_between(EPOCHS,lo,hi,color=blue,alpha=.12)
        vals=[r for r in between if r['split']==split]
        axes[row,2].plot(EPOCHS,[r['normalized_centroid_distance'] for r in vals],'-o',color='#247B63')
        prefix='Pretraining animals' if split=='pretrain' else 'Held-out animals'
        axes[row,0].set(title=prefix+' · within-class spread',ylabel='Total variance / E5 variance')
        axes[row,1].set(title=prefix+' · within-class dimensionality',ylabel='Participation ratio')
        axes[row,2].set(title=prefix+' · between-class separation',ylabel='Centroid distance / pooled within-class RMS')
        for ax in axes[row]:
            ax.set(xlabel='Pretraining epoch',xticks=EPOCHS);ax.grid(axis='y',alpha=.15)
        axes[row,0].legend(fontsize=9);axes[row,1].legend(fontsize=8)
    fig.suptitle('VB-only NuCLR · cell-type cloud geometry',fontsize=15)
    fig.supxlabel('Training: SST 1,160 / VIP 30 neurons. Held-out: SST 198 / VIP 14.\nSST dashed curve: 200 fixed neuron subsamples matched to VIP count; shading is subsampling spread, not a confidence interval.\nCentroid normalization uses equally weighted SST/VIP within-class variances. Geometry is descriptive, with no decoder fitting.',fontsize=9)
    save(fig,'02_cell_type_geometry')

    fig,axes=plt.subplots(2,1,figsize=(9,8),layout='constrained',gridspec_kw={'height_ratios':[1.3,1]})
    k=[r['directions_removed'] for r in removal]
    axes[0].plot(k,[100*r['balanced_accuracy'] for r in removal],'-o',color=blue,label='Refit on remaining coordinates')
    axes[0].fill_between(k,[100*r['ci_low'] for r in removal],[100*r['ci_high'] for r in removal],color=blue,alpha=.12)
    axes[0].axhline(50,color='.6',ls=':',label='Chance');axes[0].set(ylabel='Held-out balanced accuracy (%)',ylim=(0,101),title='A  Predictability after successive removals')
    axes[0].legend(fontsize=9)
    for split,color,label in (('pretrain',orange,'Pretraining'),('eval',blue,'Held-out')):
        axes[1].plot(k,[100*r[split+'_variance_fraction'] for r in removal],'-o',color=color,label=label)
    axes[1].set(ylabel='Original total variance retained (%)',title='B  Remaining embedding variance',ylim=(0,101));axes[1].legend(fontsize=9)
    for ax in axes:
        ax.set(xlabel='Decoder directions removed',xticks=k);ax.grid(axis='y',alpha=.15)
    fig.suptitle('VB-only NuCLR · E30 sequential cell-type direction removal',fontsize=14)
    fig.supxlabel('0 = original representation; 10 removals, 11 evaluated states.\nEach direction is fitted on training animals, then removed from both splits. No eval-based stopping or selection.\nShading: 95% animal-bootstrap intervals, conditional on fitted probes. Removal count is not intrinsic signal dimensionality.',fontsize=9)
    save(fig,'03_e30_direction_removal')


def run(args):
    store = ArtifactStore(args.store)
    recipe = dict(operation='vb_plain_information_retention_v1', embedding_cache=EMBEDDINGS,
        independent_reference=REFERENCE, epochs=list(EPOCHS), model='NuCLR-VB-pretrain88-10M',
        probe=PARAMETERS, preprocessing='None; raw 256-dimensional full-recording unit means',
        threshold='default probability 0.5; no tuning',
        cohort='All-region positive-rate optotagged SST/VIP; original pretrain/eval animals',
        retention='Freeze E5 coefficients and intercept, without alignment or adaptation',
        geometry='Population covariance trace and participation ratio; balanced class centroid scatter; 200 same-neuron SST subsets matched to VIP count, seed42',
        removal='E30: ten training-fitted directions, sequential orthonormal null-space projection; refit at k=0..10; no eval selection',
        uncertainty='2000 paired animal-cluster bootstrap resamples stratified by cell type, seed42; fixed heads',
        implementation=implementation_stamp(), runner_sha256=file_digest(__file__))
    with tracked_execution(store, 'vb_information_retention', recipe,
            name='VB E5–E30 · plain readouts, geometry and direction removal', group='vb-information-20261208') as tracking:
        validation=validate_math()
        write_json(args.work/'status.json',dict(state='running',run_url=tracking.url if tracking else None))
        with store.build('analyses', recipe, 'VB-only plain probes: retention, geometry, and E30 direction removal',
                [dict(kind='analyses',id=EMBEDDINGS),dict(kind='analyses',id=REFERENCE)]) as (stage,aid):
            if stage is not None:
                data, entries, reference = load_inputs(store, stage)
                models,readouts,cosine=readout_analysis(data,stage/'readouts',store,reference)
                within,between,matched=geometry_analysis(data,stage/'geometry')
                removal=removal_analysis(data,stage/'removal',models[30])
                render(stage,readouts,cosine,within,between,matched,removal)
                validation.update(exact_independent_predictions_all_six_epochs=True, unchanged_cohort_all_epochs=True,
                    encoder_and_probe_eval_session_exclusion=True, cached_raw_embedding_hashes_verified=True,
                    all_fits_converged=True, e5_frozen_equals_refit_at_e5=True, removal_baseline_equals_refit_e30=True,
                    sequential_bases_orthonormal=True, removed_directions_excluded=True, retained_variance_nonincreasing=True)
                write_json(stage/'validation.json',validation)
                write_json(stage/'summary.json',dict(readouts=readouts,cosine_E5_E30=float(cosine[0,-1]),
                    removal=removal, geometry_within=within,geometry_between=between,
                    caveats=['Previously inspected exploratory holdout; one encoder seed.',
                        'Only five labeled held-out animals, including fourteen VIP neurons from two animals.',
                        'Fixed C is sensitive to raw feature scale; no tuning was performed.',
                        'High within-class dimensionality and iterative removal count do not establish intrinsic cell-type signal dimension.']))
                shutil.copy2(__file__,stage/'runner.py')
                for name in ('launch.sh','git-status.txt','git-head.txt','authorization.json'):
                    if (args.work/name).is_file(): shutil.copy2(args.work/name,stage/name)
                write_json(stage/'execution.json',dict(host=socket.gethostname(),command=sys.argv,
                    resources={key:os.environ.get(key) for key in ('SLURM_JOB_ID','SLURM_STEP_ID','SLURM_CPUS_PER_TASK','OMP_NUM_THREADS')}))
                print('COMPUTATION COMPLETE; publishing immutable product',flush=True)
        store.read('analyses',aid,verify=True)
        media=dict(state='not_logged')
        if tracking is not None and not tracking.disabled:
            try:
                import wandb
                tracking.log({name:wandb.Image(str(store.path('analyses',aid)/(name+'.png')))
                              for name in ('01_retention_and_readout','02_cell_type_geometry','03_e30_direction_removal')})
                media=dict(state='logged')
            except Exception as exc:
                media=dict(state='failed',error=str(exc))
        result=dict(state='completed',artifact_id=aid,output=str(store.path('analyses',aid)),
                    run_url=tracking.url if tracking else None,media=media,synchronization=read_receipt(store,'analyses',aid))
        write_json(args.work/'status.json',result)
        print(json.dumps({k:v for k,v in result.items() if k!='synchronization'}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store',type=Path,default=Path('artifacts'))
    parser.add_argument('--work',type=Path,required=True)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        parser.error('An authorized Slurm compute step is required')
    args.work.mkdir(parents=True,exist_ok=True)
    try:
        run(args)
    except BaseException as exc:
        write_json(args.work/'status.json',dict(state='failed',error=f'{type(exc).__name__}: {exc}'))
        raise


if __name__=='__main__':
    main()
