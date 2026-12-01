"""Local dataset mixing across retained 10M/42M checkpoints in original embeddings."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

from scripts.analyze_42m_epochs import COLORS, EPOCHS, VARIANTS, load_entries
from scripts.analyze_42m_rates_centroids import load_cohorts
from scripts.compare_e10_visual_regions import DATASETS, read_dataset
from scripts.plot_visual_region_decoding_epochs import write_csv

NAMES = dict(zip(DATASETS, ('VB', 'VC', 'IBL')))
CONDITIONS = ('all_animals', 'other_animals')
SCOPES = {'all': 'All neurons', 'visual': 'Six shared visual regions'}
K = 10


def candidate_counts(datasets, animals, condition):
    """Per-query same-dataset/null counts, after the same exclusions as the search."""
    import numpy as np
    datasets, animals = np.asarray(datasets), np.asarray(animals)
    if len(datasets) != len(animals) or condition not in CONDITIONS:
        raise ValueError('Invalid labels or condition')
    _, d = np.unique(datasets, return_inverse=True)
    _, a = np.unique(animals, return_inverse=True)
    dataset_count = np.bincount(d)[d]
    if condition == 'all_animals':
        same, total = dataset_count-1, np.full(len(datasets), len(datasets)-1)
    else:
        pair = d*(a.max()+1)+a
        same = dataset_count-np.bincount(pair)[pair]
        total = len(datasets)-np.bincount(a)[a]
    if np.any(total < K) or np.any(same == total):
        raise ValueError('Insufficient candidates or no cross-dataset candidates')
    return same, total


def neighborhood_arrays(indices, distances, datasets, animals, condition):
    import numpy as np
    indices, distances = np.asarray(indices), np.asarray(distances)
    datasets, animals = np.asarray(datasets), np.asarray(animals)
    if indices.shape != (len(datasets), K) or distances.shape != indices.shape:
        raise ValueError('Expected exactly ten neighbors per neuron')
    if np.any(indices < 0) or np.any(indices >= len(datasets)) or not np.isfinite(distances).all() or np.any(distances < 0):
        raise ValueError('Invalid neighbor indices or distances')
    if np.any(indices == np.arange(len(datasets))[:, None]):
        raise ValueError('Self neighbor')
    if np.any(np.diff(np.sort(indices, axis=1), axis=1) == 0):
        raise ValueError('Repeated neighbors')
    _, animal_codes = np.unique(animals, return_inverse=True)
    _, dataset_codes = np.unique(datasets, return_inverse=True)
    same_animal = animal_codes[indices] == animal_codes[:, None]
    if condition == 'other_animals' and same_animal.any():
        raise ValueError('Animal exclusion failed')
    same = dataset_codes[indices] == dataset_codes[:, None]
    counts = same.sum(axis=1)
    candidates_same, candidates_total = candidate_counts(datasets, animals, condition)
    chance = candidates_same/candidates_total
    same_dist = np.divide((distances*same).sum(axis=1), counts,
                          out=np.full(len(counts), np.nan), where=counts > 0)
    cross_dist = np.divide((distances*~same).sum(axis=1), K-counts,
                           out=np.full(len(counts), np.nan), where=counts < K)
    return dict(same_count=counts, same_fraction=counts/K, chance_same_fraction=chance,
        adjusted_same_enrichment=(counts/K-chance)/(1-chance),
        same_mean_distance=same_dist, cross_mean_distance=cross_dist,
        same_animal_fraction=same_animal.mean(axis=1), mixed=(counts > 0) & (counts < K),
        no_cross=counts == K, no_same=counts == 0)


def summarize_neighbors(arrays, datasets):
    import numpy as np
    records = []
    for dataset in DATASETS:
        selected = np.asarray(datasets) == dataset
        mixed = selected & arrays['mixed']
        same_mean = float(arrays['same_mean_distance'][mixed].mean()) if mixed.any() else None
        cross_mean = float(arrays['cross_mean_distance'][mixed].mean()) if mixed.any() else None
        records.append(dict(dataset=dataset, neurons=int(selected.sum()),
            same_fraction=float(arrays['same_fraction'][selected].mean()),
            chance_same_fraction=float(arrays['chance_same_fraction'][selected].mean()),
            adjusted_same_enrichment=float(arrays['adjusted_same_enrichment'][selected].mean()),
            no_cross_fraction=float(arrays['no_cross'][selected].mean()),
            no_same_fraction=float(arrays['no_same'][selected].mean()),
            mixed_fraction=float(arrays['mixed'][selected].mean()), mixed_neurons=int(mixed.sum()),
            same_mean_distance_mixed=same_mean, cross_mean_distance_mixed=cross_mean,
            cross_over_same_distance_mixed=cross_mean/same_mean if same_mean is not None and same_mean > 0 else None,
            same_animal_fraction=float(arrays['same_animal_fraction'][selected].mean())))
    return records


def search_neighbors(values, datasets, animals, *, device='cuda', batch_size=512, shortlist=64, verify_queries=32):
    """Exhaustive float32 search, float64 distance refinement, float64 brute-force audit.

    Shuffle candidates independently of dataset before tie selection. The same shuffle
    is used for each checkpoint. Keep individual neighbor IDs and distances to audit.
    """
    import numpy as np
    import torch
    n = len(values)
    if n <= shortlist or batch_size < 1 or shortlist < K:
        raise ValueError('Invalid search size')
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError('Invalid embeddings')
    order = np.random.default_rng(42).permutation(n)
    # Common translation reduces cancellation; it does not change Euclidean distances.
    centered = values.astype(np.float64)-values.mean(axis=0, dtype=np.float64)
    x64 = torch.as_tensor(centered[order], dtype=torch.float64, device=device)
    x = x64.float()
    del centered
    subjects = torch.as_tensor(np.unique(np.asarray(animals)[order], return_inverse=True)[1], device=device)
    xnorm = (x*x).sum(1)
    permutation = torch.as_tensor(order, device=device)
    outputs = {c: dict(indices=np.empty((n, K), dtype=np.int32), distances=np.empty((n, K), dtype=np.float64))
               for c in CONDITIONS}
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            stop = min(start+batch_size, n)
            q = x[start:stop]
            squared = (xnorm[start:stop, None]+xnorm[None, :]-2*(q @ x.T)).clamp_min_(0)
            squared[torch.arange(stop-start, device=device), torch.arange(start, stop, device=device)] = float('inf')
            for condition in CONDITIONS:
                if condition == 'other_animals':
                    squared.masked_fill_(subjects[start:stop, None] == subjects[None, :], float('inf'))
                coarse_values, candidates = squared.topk(shortlist, dim=1, largest=False, sorted=False)
                if not torch.isfinite(coarse_values).all():
                    raise ValueError('Not enough eligible neighbors for refinement')
                residual = x64[candidates]-x64[start:stop, None, :]
                exact = (residual*residual).sum(2)
                distances, ranks = exact.topk(K, dim=1, largest=False, sorted=True)
                neighbor_indices = permutation[candidates.gather(1, ranks)].cpu().numpy()
                outputs[condition]['indices'][order[start:stop]] = neighbor_indices
                outputs[condition]['distances'][order[start:stop]] = distances.sqrt().cpu().numpy()
                del residual, exact, candidates
            del squared
        # Audit randomly chosen queries and low-rate/duplicate-prone small-norm queries.
        random_queries = np.random.default_rng(71).choice(n, min(verify_queries, n), replace=False)
        small_norm = torch.topk(xnorm, min(8, n), largest=False).indices.cpu().numpy()
        audit = np.unique(np.concatenate([random_queries, small_norm]))
        xnorm64 = (x64*x64).sum(1)
        q64 = x64[audit]
        exact_all = (xnorm64[audit, None]+xnorm64[None, :]-2*(q64 @ x64.T)).clamp_min_(0)
        exact_all[torch.arange(len(audit), device=device), torch.as_tensor(audit, device=device)] = float('inf')
        audits = {}
        for condition in CONDITIONS:
            if condition == 'other_animals':
                exact_all.masked_fill_(subjects[audit, None] == subjects[None, :], float('inf'))
            reference, _ = exact_all.topk(K, dim=1, largest=False, sorted=True)
            observed = outputs[condition]['distances'][order[audit]]**2
            reference = reference.cpu().numpy()
            np.testing.assert_allclose(observed, reference, rtol=1e-7, atol=1e-7)
            audits[condition] = dict(queries=len(audit), max_squared_distance_error=float(np.max(np.abs(observed-reference))))
    return outputs, audits


def render(folder, rows):
    import matplotlib.pyplot as plt
    plots = []
    for scope in SCOPES:
        for condition in CONDITIONS:
            fig, axes = plt.subplots(3, 3, figsize=(14, 11), sharex=True)
            fig.subplots_adjust(left=.075, right=.985, bottom=.18, top=.79, wspace=.2, hspace=.28)
            measures = [('adjusted_same_enrichment', 'Same-dataset enrichment\n0 = random mixing; 1 = all same'),
                        ('cross_over_same_distance_mixed', 'Mean cross / same distance\nMixed neighborhoods only'),
                        ('no_cross_fraction', 'Neurons with all 10 neighbors\nfrom their own dataset (%)')]
            for column, dataset in enumerate(DATASETS):
                for row, (metric, label) in enumerate(measures):
                    ax = axes[row, column]
                    for variant in VARIANTS:
                        selected = sorted([r for r in rows if r['scope'] == scope and r['condition'] == condition
                                           and r['dataset'] == dataset and r['variant'] == variant], key=lambda r: r['epoch'])
                        if [r['epoch'] for r in selected] != list(EPOCHS):
                            raise ValueError('Incomplete trajectory')
                        y = [r[metric] if metric != 'no_cross_fraction' else 100*r[metric] for r in selected]
                        ax.plot(EPOCHS, y, color=COLORS[variant], marker='o', linewidth=2, label=variant)
                    if row == 0:
                        ax.set_title(NAMES[dataset], fontsize=15)
                        ax.axhline(0, color='#888888', linestyle='--', linewidth=1)
                        ax.set_ylim(-.05, 1.05)
                    elif row == 1:
                        ax.axhline(1, color='#888888', linestyle='--', linewidth=1)
                    else:
                        ax.set_ylim(0, 102)
                    if column == 0:
                        ax.set_ylabel(label)
                    if row == 2:
                        ax.set_xlabel('Epoch')
                    ax.set(xticks=EPOCHS, xlim=(4, 31))
                    ax.spines[['top', 'right']].set_visible(False)
                    ax.grid(axis='y', alpha=.2)
            condition_title = 'Self excluded; same-animal neighbors allowed' if condition == 'all_animals' else 'All same-animal neighbors excluded'
            fig.suptitle(f'Dataset mixing among the 10 closest neighbors\n{SCOPES[scope]} · {condition_title}', fontsize=17, y=.98)
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .88), ncols=2, frameon=False, fontsize=12)
            fig.text(.5, .045, 'Original Euclidean embeddings; fixed neurons at every epoch. Each dataset summarized separately, with equal weight per neuron.\n'
                'Enrichment = (observed same-dataset fraction − eligible same-dataset fraction) / (1 − eligible same-dataset fraction).\n'
                'Distance ratios use only neurons with BOTH kinds among their 10 neighbors. Pure neighborhoods remain in the top and bottom rows.\n'
                'Descriptive fixed-cohort results; composition and firing rate are not matched. A distance ratio near 1 alone does not establish mixing.',
                ha='center', va='bottom', fontsize=9, linespacing=1.5)
            stem = f'{scope}_knn10_{condition}'
            for suffix in ('png', 'pdf', 'svg'):
                fig.savefig(folder/f'{stem}.{suffix}', dpi=220, facecolor='white')
            plt.close(fig)
            plots.append(stem+'.png')
    return plots


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ('store', 'extractions', 'work'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--source', required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Existing allocation required; never compute on login node')
    import numpy as np
    import torch
    import matplotlib
    matplotlib.use('Agg')
    from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json
    if not torch.cuda.is_available():
        raise RuntimeError('GPU required for this exhaustive full-cohort search')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    start = time.monotonic()
    args.work.mkdir(parents=True, exist_ok=True)

    def status(state, **extra):
        value = dict(state=state, updated_at=datetime.now(timezone.utc).isoformat(),
            job_id=os.environ['SLURM_JOB_ID'], step_id=os.environ['SLURM_STEP_ID'], elapsed_seconds=time.monotonic()-start)
        value.update(extra)
        write_json(args.work/'status.tmp.json', value)
        (args.work/'status.tmp.json').replace(args.work/'status.json')
        print(json.dumps(value), flush=True)

    try:
        status('validating')
        store = ArtifactStore(args.store)
        _, cohorts, _, cohort_hashes = load_cohorts(store, args.source)
        entries = load_entries(store, args.extractions)
        source = implementation_stamp()
        recipe = dict(operation='nuclr_model_size_local_dataset_mixing_v1', source_umaps=args.source,
            collections=[dict(label=e['label'], collection_id=e['collection_id'], variant=e['variant'], epoch=e['epoch']) for e in entries],
            cohorts_sha256=cohort_hashes, k=K, conditions=CONDITIONS, scopes=list(SCOPES),
            geometry='original full encoder Euclidean embeddings, no normalization, PCA or UMAP',
            search='exhaustive float32 distances; 64 candidates refined in float64; audit 32 random + 8 small-norm queries against exhaustive float64',
            tie_policy='candidate order randomly permuted with seed42 independent of dataset before top-k; ties may select any equidistant neuron',
            chance='eligible same-dataset neuron count / eligible total, respecting self/animal exclusions',
            aggregation='equal neurons within each dataset, reported separately; distance ratio is ratio of average per-query distances among mixed neighborhoods only',
            missing_categories='undefined category distance retained as NaN per neuron; mixed/no-same/no-cross coverage reported explicitly',
            uncertainty='descriptive complete-cohort geometry; no resampling intervals', implementation=source,
            script_sha256=file_digest(__file__), helpers={name:file_digest(Path(__file__).with_name(name+'.py')) for name in
                ('analyze_42m_rates_centroids', 'analyze_42m_epochs', 'compare_e10_visual_regions', 'compare_e10_model_sizes', 'compare_e10_single_scaled')})
        parents = [dict(kind='analyses', id=args.source)] + [dict(kind='collections', id=e['collection_id']) for e in entries]
        with store.build('analyses', recipe, '10M/42M local dataset mixing: ten nearest neighbors', parents) as (stage, aid):
            if stage is not None:
                records, provenance, audits = [], [], []
                reference_pooling = None
                for number, entry in enumerate(entries, 1):
                    status('loading_embeddings', checkpoint=entry['label'], checkpoint_number=number, checkpoints=len(entries))
                    population, chunks, pooling, payloads = [], [], {}, []
                    for dataset in DATASETS:
                        rows, x, windows, consumed = read_dataset(store, entry, dataset)
                        population.extend(rows)
                        chunks.append(x)
                        pooling[dataset] = digest(windows)
                        payloads.append(dict(dataset=dataset, consumed_payloads=consumed))
                    if reference_pooling is not None and pooling != reference_pooling:
                        raise ValueError('Changed pooling windows')
                    reference_pooling = pooling
                    full = np.concatenate(chunks)
                    del chunks, x
                    dimension = 256 if entry['variant'] == VARIANTS[0] else 512
                    if full.shape != (len(cohorts['all']), dimension):
                        raise ValueError('Unexpected population/dimension')
                    lookup = {r['unit_uid']: i for i, r in enumerate(population)}
                    if len(lookup) != len(population):
                        raise ValueError('Duplicate neuron identity')
                    for scope, cohort in cohorts.items():
                        selected = []
                        for row in cohort:
                            index = lookup.get(row['unit_uid'])
                            if index is None or population[index] != row:
                                raise ValueError('Cohort metadata changed')
                            selected.append(index)
                        matrix = full[selected]
                        datasets = np.array([r['dataset_id'] for r in cohort])
                        animals = np.array([r['subject_uid'] for r in cohort])
                        status('searching_neighbors', checkpoint=entry['label'], checkpoint_number=number,
                               checkpoints=len(entries), scope=scope, neurons=len(matrix))
                        neighbors, audit = search_neighbors(matrix, datasets, animals)
                        audits.append(dict(checkpoint=entry['label'], scope=scope, results=audit))
                        for condition in CONDITIONS:
                            found = neighbors[condition]
                            arrays = neighborhood_arrays(found['indices'], found['distances'], datasets, animals, condition)
                            for record in summarize_neighbors(arrays, datasets):
                                records.append(dict(variant=entry['variant'], epoch=entry['epoch'], scope=scope,
                                                    condition=condition, **record))
                            np.savez_compressed(stage/f"{entry['label']}_{scope}_{condition}.npz",
                                indices=found['indices'], distances=found['distances'], **arrays)
                        provenance.append(dict(label=entry['label'], scope=scope, collection_id=entry['collection_id'],
                            selected_means_sha256=hashlib.sha256(matrix.tobytes()).hexdigest(), consumed_payloads=payloads))
                        write_csv(args.work/'partial_metrics.csv', records)
                        del matrix, neighbors, arrays
                    del full, population
                    torch.cuda.empty_cache()
                status('rendering')
                plots = render(stage, records)
                write_csv(stage/'metrics.csv', records)
                write_json(stage/'search_audits.json', audits)
                write_json(stage/'input_provenance.json', provenance)
                for scope, cohort in cohorts.items():
                    write_json(stage/f'{scope}_neuron_order.json', [r['unit_uid'] for r in cohort])
                write_json(stage/'index.json', dict(plots=plots, metrics='metrics.csv', k=K, epochs=EPOCHS,
                    variants=VARIANTS, scopes=list(SCOPES), conditions=CONDITIONS, neurons={k:len(v) for k,v in cohorts.items()},
                    audit='search_audits.json', note=recipe['aggregation']))
                if implementation_stamp() != source:
                    raise ValueError('Runtime source changed')
        result = dict(analysis_id=aid, directory=str(store.path('analyses', aid)), elapsed_seconds=time.monotonic()-start)
        write_json(args.work/'completed.json', result)
        status('complete', **result)
    except Exception as exc:
        status('failed', error=repr(exc))
        raise


if __name__ == '__main__':
    main()
