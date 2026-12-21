"""Calibrate frozen joint VIS probes on labeled target training animals only."""
import argparse
from pathlib import Path

import numpy as np

from scripts.compare_joint_cell_geometry import REGIONS, arrays, read_verified
from scripts.macro_geometry import MACRO, scores
from scripts.score_allen_vis_transfer import OTHER, cohort, evaluate, pair_metrics

TRANSFER = '628ec5c0cdda90d4dc7c49913fabd79cf99a31d93af6076ae12d51bb380da200'
METHODS = ('tuned', 'original')
SUPPORT = {'VB': (24262, 46, 4525, 8), 'VC': (11428, 41, 4448, 16)}


def split(data, expected):
    test = data['test']
    if test.dtype != np.bool_ or test.ndim != 1:
        raise ValueError('Expected boolean animal mask')
    groups = data['animals']
    if set(groups[test]) & set(groups[~test]):
        raise ValueError('Calibration animal in evaluation cohort')
    if len(np.unique(data['units'])) != len(test) or len(np.unique(data['indices'])) != len(test):
        raise ValueError('Duplicate unit or collection row')
    sizes = tuple(v for m in (~test, test) for v in (int(m.sum()), len(set(groups[m]))))
    if sizes != expected:
        raise ValueError(f'Unexpected support: {sizes}')
    out = []
    for mask in (~test, test):
        classes, y = np.unique(data['labels'][mask], return_inverse=True)
        if set(classes) != REGIONS:
            raise ValueError('Missing visual area')
        out.append((data['indices'][mask], y))
    return out


def calibrate(train_scores, labels, search):
    """Start at the actual source decision. No test scores or test labels enter here."""
    if train_scores.shape != (len(labels), len(REGIONS)) or not np.isfinite(train_scores).all():
        raise ValueError('Invalid calibration scores')
    shift, raw, fitted = search(train_scores, labels)
    if shift.shape != (len(REGIONS),) or not np.isfinite(shift).all() or fitted < raw:
        raise ValueError('Invalid target offset search')
    np.testing.assert_allclose([raw, fitted], [
        evaluate(labels, v.argmax(1))[1] for v in (train_scores, train_scores + shift)
    ], atol=1e-12, rtol=0)
    return shift, raw, fitted


def check_ranks(y, before, after):
    def auc(z):
        return [p['auc'] for p in pair_metrics(y, z, sorted(REGIONS))]
    np.testing.assert_allclose(auc(before), auc(after), atol=1e-12, rtol=0)


def run(store, base, macro, reference, entries, stage):
    from scripts.decode_scaling_logistic import table
    from scripts.tune_inductive_joint import BASE, matched_index, read_means
    from scripts.tune_original_macro import tune
    from src.artifacts.store import ArtifactStore, write_json

    rows, shifts, saved = [], [], {}
    archive = arrays(read_verified(store, TRANSFER, reference, 'predictions.npz'))
    for target, source in OTHER.items():
        data = arrays(read_verified(store, BASE, base, target + '_region.npz'))
        (ti, ty), (qi, qy) = split(data, SUPPORT[target])
        # Also validate the archived cohort digest and its exact held-out order.
        vi, vy, groups = cohort(store, base, macro['recipe'], target)
        np.testing.assert_array_equal(qi, vi)
        np.testing.assert_array_equal(qy, vy)
        for field, arr in [('truth', qy), ('groups', groups)]:
            name = target + '_' + field
            np.testing.assert_array_equal(arr, archive[name])
            saved[name] = arr
        first = None
        for e in entries:
            epoch, run_id = e['epoch'], e['run_id']
            package = ArtifactStore(store.root / e['source'])
            ix = matched_index(package, e['collection_id'], target)
            if not ix or (first is not None and first != ix):
                raise ValueError('Unit or window drift across checkpoints')
            first = ix
            x = read_means(package, e, target)
            train, test = x[ti].astype(float), x[qi].astype(float)
            for method in METHODS:
                path = f'{source}_region_{run_id}_E{epoch}/{method}.npz'
                head = arrays(read_verified(store, MACRO, macro, path))
                # scores includes the original source scaler, intercept and source offsets.
                training_scores = scores(head, train, sorted(REGIONS))
                delta, raw, fit = calibrate(training_scores, ty, tune)
                z = scores(head, test, sorted(REGIONS))
                adjusted = z + delta
                frozen = z.argmax(1)
                tag = f'{method}_{target}'
                np.testing.assert_array_equal(frozen, archive[f'{tag}_transferred_E{epoch}'])
                native = archive[f'{tag}_joint_E{epoch}']
                native_path = f'{target}_region_{run_id}_E{epoch}/{method}.npz'
                target_head = arrays(read_verified(store, MACRO, macro, native_path))
                np.testing.assert_array_equal(scores(target_head, test, sorted(REGIONS)).argmax(1), native)
                check_ranks(qy, z, adjusted)
                key = dict(target=target, source=source, epoch=epoch, steps=e['steps'],
                           method=method, source_C=float(head['C']), collection_id=e['collection_id'])
                for i, area in enumerate(sorted(REGIONS)):
                    shifts.append(dict(**key, area=area, source_offset=head['offsets'][i],
                                       target_delta=delta[i], effective_offset=head['offsets'][i]+delta[i],
                                       train_f1_before=raw, train_f1_after=fit))
                for condition, pred in [('native', native), ('frozen', frozen),
                                        ('adapted', adjusted.argmax(1))]:
                    ba, mf = evaluate(qy, pred)
                    saved[f'{tag}_{condition}_E{epoch}'] = pred.astype(np.uint8)
                    row = dict(key, condition=condition, balanced_accuracy=ba, macro_f1=mf)
                    if condition == 'native':
                        row.update(source=target, source_C=float(target_head['C']))
                    rows.append(row)
            if epoch % 10 == 0 or epoch == 41:
                print('Verified', target, epoch, flush=True)
    if len(rows) != 492 or len(shifts) != 984:
        raise ValueError('Incomplete calibration')
    table(stage/'scores.csv', rows)
    table(stage/'offsets.csv', shifts)
    np.savez_compressed(stage/'predictions.npz', **saved)
    write_json(stage/'index.json', dict(classes=sorted(REGIONS), scores=len(rows),
                                       source_replays=len(rows)//3, pair_checks=len(rows)//3*15))


def main():
    from scripts.tune_inductive_joint import BASE
    from scripts.decode_original_regions import check_inventory
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    store, out = ArtifactStore(args.store), args.output
    out.mkdir(parents=True, exist_ok=True)
    parents = [dict(kind='analyses', id=i) for i in (BASE, MACRO, TRANSFER)]
    base, macro, ref = [store.read('analyses', p['id'], verify=False) for p in parents]
    check_inventory(base['recipe']['entries'])
    if macro['recipe']['entries'] != base['recipe']['entries'] or ref['recipe']['parents'] != parents[:2]:
        raise ValueError('Mismatched frozen probes')
    joint = [e for e in base['recipe']['entries'] if e['model'] == 'joint10']
    if joint != [e for e in ref['recipe']['entries'] if e['model'] == 'joint10']:
        raise ValueError('Mismatched evaluation collections')
    recipe = dict(operation='allen_vis_target_offsets_v1', parents=parents, entries=joint,
                  methods=METHODS, areas=sorted(REGIONS), cohorts=SUPPORT,
                  calibration='Additive logit deltas from zero on target training animals. Pooled '
                              'macro F1, three coordinate sweeps. Freeze source scaler, weights, '
                              'intercept, C and source offsets. Evaluate on disjoint target animals.',
                  script=file_digest(Path(__file__)), implementation=implementation_stamp())
    write_json(out/'resolved.json', recipe)
    deps = parents + [dict(kind='collections', id=e['collection_id']) for e in joint]
    with store.build('analyses', recipe, 'Target offsets for frozen Allen region probes', deps) as (stage, aid):
        if stage is not None:
            with threadpool_limits(limits=1):
                run(store, base, macro, ref, joint, stage)
    manifest = store.read('analyses', aid, verify=True)
    for name in manifest['files']:
        (out/name).write_bytes((store.path('analyses', aid)/name).read_bytes())
    write_json(out/'eden-result.json', dict(artifactId=aid, resolvedConfig='output/resolved.json',
                                            hashes=manifest['files']))
    print('Verified', aid, flush=True)


if __name__ == '__main__':
    main()
