"""Compare VB/VC visual-area probe directions within each checkpoint's coordinates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path

from scripts.plot_variant_centroid_distances import DATASETS
from scripts.plot_visual_region_decoding_epochs import write_csv


def centered_weights(weights):
    """Fix the common-score gauge without changing multiclass predictions."""
    return weights - weights.mean(axis=0, keepdims=True)


def cosine_rows(left, right):
    import numpy as np
    norms = np.linalg.norm(left, axis=-1) * np.linalg.norm(right, axis=-1)
    if not np.isfinite(left).all() or not np.isfinite(right).all() or np.any(norms <= 0):
        raise ValueError('Nonfinite or zero probe direction')
    return np.clip(np.sum(left * right, axis=-1) / norms, -1., 1.)


def evaluate(task):
    import h5py
    import numpy as np
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.metrics import balanced_accuracy_score
    from src.artifacts.store import digest, file_digest, write_json
    root, entry, reference, output = task
    root, reference, output = Path(root), Path(reference), Path(output)
    output.mkdir()
    prior = json.loads((reference / entry['label'] / 'provenance.json').read_text())
    with (reference / entry['label'] / 'cohort.csv').open() as stream:
        cohort = list(csv.DictReader(stream))
    common = sorted(set.intersection(*[{r['area'] for r in cohort if r['dataset'] == dataset}
                                      for dataset in DATASETS]))
    if len(common) < 3:
        raise ValueError('Expected a multiclass comparison of shared visual areas')
    cohort = [r for r in cohort if r['area'] in common]
    wanted = {r['unit_uid']: r for r in cohort}
    if len(wanted) != len(cohort):
        raise ValueError('Duplicate reference units')
    embeddings = {}
    for payload in prior['consumed_payloads']:
        folder = root / entry['collection_id'] / payload['shard']
        if file_digest(folder / 'units.json') != payload['metadata_sha256']['units.json']:
            raise ValueError('Changed unit metadata')
        rows = json.loads((folder / 'units.json').read_text())
        with h5py.File(folder / 'embeddings.h5', 'r') as source:
            x = source['unit_mean'][:]
        if hashlib.sha256(x.tobytes()).hexdigest() != payload['unit_mean_sha256']:
            raise ValueError('Embeddings differ from the decoding analysis')
        for i, row in enumerate(rows):
            uid = row['unit_uid']
            if uid in wanted:
                saved = wanted[uid]
                if row['subject_uid'] != saved['animal'] or row['dataset_id'] != saved['dataset']:
                    raise ValueError('Changed animal/dataset identity')
                if uid in embeddings:
                    raise ValueError('Duplicate source unit')
                embeddings[uid] = x[i].copy()
    if set(embeddings) != set(wanted):
        raise ValueError('Missing reference units')
    variant, epoch = entry['label'].rsplit('-E', 1)
    epoch = int(epoch)
    spaces = ['full', 'content_only'] if variant == 'NuCLR-RD' else ['full']
    if variant == 'NuCLR-RD':
        layout = entry['recipe']['embedding_layout']
        dimensions = len(next(iter(embeddings.values())))
        if layout['rate_coordinate'] != 0 or layout['content_coordinates'] != list(range(1, dimensions)):
            raise ValueError('Unexpected RD embedding layout')
    arrays, fit_metrics, scores, pair_scores, summaries = {}, [], [], [], []
    for space in spaces:
        fitted = {}
        for dataset in DATASETS:
            selected = [r for r in cohort if r['dataset'] == dataset]
            x = np.asarray([embeddings[r['unit_uid']] for r in selected], dtype=np.float64)
            if space == 'content_only':
                x = x[:, 1:]
            y = np.array([r['area'] for r in selected])
            groups = np.array([r['animal'] for r in selected])
            fold_ids = np.array([int(r['fold']) for r in selected])
            if set(fold_ids) != set(range(5)):
                raise ValueError('Missing fold')
            weights, intercepts, predicted = [], [], np.empty(len(y), dtype=y.dtype)
            for fold in range(5):
                train, test = fold_ids != fold, fold_ids == fold
                if set(groups[train]) & set(groups[test]) or sorted(set(y[train])) != common:
                    raise ValueError('Animal leakage or missing training class')
                model = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto',
                                                  priors=np.full(len(common), 1 / len(common)))
                model.fit(x[train], y[train])
                if list(model.classes_) != common:
                    raise ValueError('Class order mismatch')
                weights.append(model.coef_)
                intercepts.append(model.intercept_)
                predicted[test] = model.predict(x[test])
            raw = np.stack(weights)
            centered = np.stack([centered_weights(w) for w in raw])
            prefix = f'{space}_{dataset}'
            arrays[prefix + '_raw_weights'] = raw
            arrays[prefix + '_intercepts'] = np.stack(intercepts)
            arrays[prefix + '_centered_weights'] = centered
            arrays[prefix + '_mean_centered_weights'] = centered.mean(axis=0)
            fitted[dataset] = centered
            fit_metrics.append(dict(variant=variant, epoch=epoch, representation=space, dataset=dataset,
                                    neurons=len(y), animals=len(set(groups)), regions=len(common),
                                    balanced_accuracy=float(balanced_accuracy_score(y, predicted))))
        vb, vc = [fitted[d] for d in DATASETS]
        similarity = cosine_rows(vb.mean(axis=0), vc.mean(axis=0))
        key = dict(variant=variant, epoch=epoch, representation=space)
        scores.extend(dict(**key, area=area, cosine_similarity=float(value))
                      for area, value in zip(common, similarity))
        for left in range(5):
            for right in range(5):
                values = cosine_rows(vb[left], vc[right])
                pair_scores.extend(dict(**key, vb_fold=left, vc_fold=right, area=area, cosine_similarity=float(value))
                                   for area, value in zip(common, values))
        summaries.append(dict(**key, areas=len(common), mean_cosine_similarity=float(similarity.mean())))
        print(json.dumps(summaries[-1]), flush=True)
    np.savez_compressed(output / 'probe_weights.npz', classes=np.array(common), **arrays)
    write_csv(output / 'cohort.csv', cohort)
    write_csv(output / 'fit_metrics.csv', fit_metrics)
    write_csv(output / 'fold_pair_cosines.csv', pair_scores)
    result = dict(label=entry['label'], areas=common, cohort_identity=digest(cohort),
                  pooling_identity=prior['pooling_identity'], summaries=summaries, scores=scores,
                  reference_provenance_sha256=file_digest(reference / entry['label'] / 'provenance.json'))
    write_json(output / 'index.json', result)
    return result


def plot(folder, summaries, scores, content=False):
    import matplotlib.pyplot as plt
    title = 'NuCLR-RD content coordinates only' if content else 'Full embeddings'
    suffix = '_content_only' if content else ''
    palette = [('NuCLR', '#2769b3', 'o'), ('NuCLR-RD', '#d45a38', 's')]

    def draw(ax, records, metric):
        for variant, color, marker in palette:
            space = 'content_only' if content and variant == 'NuCLR-RD' else 'full'
            rows = sorted([r for r in records if r['variant'] == variant and r['representation'] == space],
                          key=lambda r: r['epoch'])
            ax.plot([r['epoch'] for r in rows], [r[metric] for r in rows],
                    color=color, marker=marker, linewidth=2, label=variant)
        ax.axhline(0, color='#888888', linewidth=.8)
        ax.set(xlabel='Epoch', xticks=[5, 10, 15, 20, 25, 30], xlim=(4, 31), ylim=(-1, 1))
        ax.grid(axis='y', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)

    fig, ax = plt.subplots(figsize=(8.5, 5.5), layout='constrained')
    draw(ax, summaries, 'mean_cosine_similarity')
    ax.set(ylabel='VB–VC probe-weight cosine similarity',
           title=f'Visual-area decoding directions across datasets\n{title} · equal-weight mean over six shared areas')
    ax.legend(frameon=False, loc='lower right')
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(folder / f'probe_cosine{suffix}.{extension}', dpi=200, facecolor='white')
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True, layout='constrained')
    for ax, area in zip(axes.flat, sorted({r['area'] for r in scores})):
        draw(ax, [r for r in scores if r['area'] == area], 'cosine_similarity')
        ax.set_title(area)
    axes[0, 0].legend(frameon=False, fontsize=9, loc='lower right')
    fig.suptitle(f'VB–VC probe-weight cosine similarity by visual area\n{title}', fontsize=15)
    fig.supylabel('Cosine similarity')
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(folder / f'probe_cosine_by_area{suffix}.{extension}', dpi=200, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--extraction', type=Path, required=True)
    parser.add_argument('--reference', required=True)
    parser.add_argument('--store', type=Path, default=Path('artifacts'))
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Run within the existing CPU allocation')
    if not 1 <= args.workers <= int(os.environ['SLURM_CPUS_PER_TASK']):
        raise ValueError('Invalid CPU count')
    import matplotlib
    matplotlib.use('Agg')
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    store = ArtifactStore(args.store)
    reference = store.read('analyses', args.reference)
    if reference['recipe']['operation'] != 'visual_cortical_area_decoding_trajectories_v1':
        raise ValueError('Expected the visual-area epoch decoding analysis')
    root = args.extraction.resolve(strict=True)
    if file_digest(root / 'plan.json') != reference['recipe']['extraction_plan_sha256']:
        raise ValueError('Extraction plan differs from reference')
    entries = json.loads((root / 'plan.json').read_text())['collections']
    recipe = dict(operation='vb_vc_visual_area_probe_cosine_trajectories_v1', reference=args.reference,
        script_sha256=file_digest(__file__), implementation=implementation_stamp(),
        probe='five_fold_LDA_lsqr_auto_shrinkage_equal_priors_same_animal_assignments_as_reference',
        selection='intersection_of_supported_visual_areas_across_VB_VC; refit_both_on_identical_label_set',
        coordinates='same_checkpoint_raw_embedding_coordinates; no_separate_scalers; full_and_RD_content_only',
        direction='subtract_class_mean_coefficient_in_each_fold_then_average_weights_across_five_folds',
        metric='cosine_of_VB_and_VC_mean_centered_weights_per_area; unweighted_mean_over_shared_areas',
        uncertainty='all_25_fold_pair_cosines_saved_for_sensitivity; correlated_folds_not_independent_CI',
        caveat='Weight alignment is not cross-dataset decoding accuracy; intercepts excluded; no cross-epoch vector comparisons')
    with store.build('analyses', recipe, 'VB–VC visual-area probe direction similarity',
                     [dict(kind='analyses', id=args.reference)]) as (stage, aid):
        if stage is not None:
            tasks = [(str(root), entry, str(store.path('analyses', args.reference)), str(stage / entry['label']))
                     for entry in entries]
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
                results = list(pool.map(evaluate, tasks))
            for key in ('cohort_identity', 'pooling_identity'):
                if len({r[key] for r in results}) != 1:
                    raise ValueError(f'Mismatched {key} across checkpoints')
            if len(results[0]['areas']) != 6 or any(r['areas'] != results[0]['areas'] for r in results):
                raise ValueError('Expected the same six shared areas')
            summaries = [row for r in results for row in r['summaries']]
            scores = [row for r in results for row in r['scores']]
            write_csv(stage / 'mean_cosines.csv', summaries)
            write_csv(stage / 'area_cosines.csv', scores)
            write_json(stage / 'provenance.json', results)
            plot(stage, summaries, scores)
            plot(stage, summaries, scores, content=True)
            write_json(stage / 'index.json', dict(areas=results[0]['areas'], primary_plot='probe_cosine.png',
                       area_plot='probe_cosine_by_area.png', secondary_plot='probe_cosine_content_only.png',
                       metrics='mean_cosines.csv', per_area_metrics='area_cosines.csv',
                       note=recipe['caveat'], weights='Per-checkpoint probe_weights.npz; class order and five folds saved'))
    result = dict(analysis_id=aid, directory=str(store.path('analyses', aid)))
    write_json(root / 'probe_cosine_analysis.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
