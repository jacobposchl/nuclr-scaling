"""Leave one stimulus out of unbalanced neuron transport between frozen VB and VC."""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from scripts import allen_stimulus_cosine as base

VC_LABELS = "c25c4dbc11cf795aa5632ee7579aac31926c22655ab4abcc61617011b901468c"
AREAS = ("VISal", "VISam", "VISl", "VISp", "VISpm", "VISrl")
TYPES = ("Sst", "Vip")
EPSILON, RHO, TOL = .02, .3, 2e-6
PERMUTATIONS, SEED = 999, 42
TILE = 4096


def annotations(rows, protocol):
    """Use already joined VC labels. VB requires positive evidence in the original row."""
    area, cell = [], []
    for r, p in zip(rows, protocol, strict=True):
        rate = r["firing_rate_hz"]
        if not np.isfinite(rate) or rate < 0:
            raise ValueError("Invalid firing rate")
        region, tag = r["brain_region"], r["cell_type"]
        if p == "VB" and tag in TYPES and (r.get("optotagging_cre_positive") != "True"
                                          or r.get("optotagged_cell_type") != tag):
            raise ValueError("Unverified VB tag")
        eligible = rate > 0 and region in AREAS
        area.append(AREAS.index(region) if eligible else -1)
        cell.append(TYPES.index(tag) if eligible and tag in TYPES else -1)
    return dict(area=np.array(area), cell=np.array(cell), protocol=np.asarray(protocol),
                mouse=np.array([r["subject_uid"] for r in rows]),
                session=np.array([r["session_uid"] for r in rows]))


def load_inputs(store):
    from scripts import allen_shared_vc_stimuli as shared
    from src.datasets.allen_vc_optotagging import join_vc_labels

    recipe = store.read("analyses", base.PARENT, verify=True)["recipe"]
    joint = recipe["entries"]["joint10"]
    if ((joint["run_id"], joint["epoch"], joint["steps"]) != ("gy8rikh7", 41, 149978)
            or recipe["representation"] != "raw encoder"):
        raise ValueError("Expected frozen Joint E41 encoder")
    root = store.path("analyses", base.PARENT)
    sessions = json.loads((root / "index.json").read_text())["sessions"]
    features, metadata, protocols = [], [], []
    # The published cohort excludes 243 BO and 634 FC constant triplets. No label filter here.
    for p, expected in zip(("VB", "BO", "FC"), (72370, 21599, 17534), strict=True):
        x, mice, uid = base.load_means(root, sessions, p, base.SHARED, shared.COHORT[p])
        rows = []
        for s in sessions:
            if s["protocol"] != p:
                continue
            data = json.loads((root / s["file"]).with_suffix(".json").read_text())["units"]
            if any(str(r["session_id"]) != str(s["session"]) or r["split"] != s["split"]
                   or r["dataset_id"] != ("allen_visual_behavior" if p == "VB" else "allen_visual_coding")
                   for r in data):
                raise ValueError("Session, split or dataset mismatch")
            rows.extend(data)
        np.testing.assert_array_equal([r["unit_uid"] for r in rows], uid)
        np.testing.assert_array_equal([r["subject_id"] for r in rows], mice)
        keep = (x[:, 0] != x[:, 1]).any(1) | (x[:, 0] != x[:, 2]).any(1)
        if keep.sum() != expected:
            raise ValueError(f"Unexpected {p} cohort")
        features.append(x[keep].astype(np.float32))
        metadata.extend(r for r, valid in zip(rows, keep) if valid)
        protocols.extend([p] * expected)
    n = len(features[0])
    ids = np.asarray([r["unit_uid"] for r in metadata])
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate unit IDs")
    # join_vc_labels validates the production manifest, labels.csv hash and unit/probe/area keys.
    vc = join_vc_labels(metadata[n:], store.path("analyses", VC_LABELS))
    a, b = annotations(metadata[:n], protocols[:n]), annotations(vc, protocols[n:])
    if (len(set(a["mouse"])), len(set(b["mouse"]))) != (54, 57):
        raise ValueError("Unexpected mouse cohort")
    return features[0], np.concatenate(features[1:]), a, b, ids, joint


def normalize(x):
    lengths = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    if not torch.isfinite(lengths).all() or not (lengths > 0).all():
        raise ValueError("Nonfinite or zero-length embedding")
    return x / lengths


def solve(x, y, held, tile=TILE):
    """Input [neurons, 3, features] is unit normalized separately for each block.

    The kernel is stored in place as exp((similarity - .5)/eps). Undo this
    constant and the uniform reference masses in the dual updates. Row tiling
    keeps every BLAS operation below 2**31 elements, including transpose MVs.
    """
    if x.shape[1:] != y.shape[1:] or x.shape[1] != 3 or held not in range(3):
        raise ValueError("Expected three aligned stimuli")
    n, m = len(x), len(y)
    train = [i for i in range(3) if i != held]
    left, right = x[:, train].reshape(n, -1), y[:, train].reshape(m, -1)
    plan = x.new_empty((n, m))
    for i in range(0, n, tile):
        block = plan[i:i+tile]
        torch.mm(left[i:i+tile], right.T, out=block)
        block.mul_(.5).sub_(.5).div_(EPSILON).exp_()

    tau = RHO / (RHO + EPSILON)
    log_u, log_v = x.new_zeros(n, dtype=torch.float64), y.new_zeros(m, dtype=torch.float64)
    kv, ktu = x.new_empty(n), y.new_empty(m)
    for step in range(1, 501):
        # Center only for matrix-vector multiplication. Keep the absolute dual
        # scale because the marginal penalties make total mass nonconstant.
        v = (log_v - log_v.max()).exp().to(x.dtype)
        for i in range(0, n, tile):
            torch.mv(plan[i:i+tile], v, out=kv[i:i+tile])
        lu = tau * (math.log(m) + .5 / EPSILON - log_v.max() - kv.double().log())
        u = (lu - lu.max()).exp().to(x.dtype)
        ktu.zero_()
        for i in range(0, n, tile):
            ktu.addmv_(plan[i:i+tile].T, u[i:i+tile])
        lv = tau * (math.log(n) + .5 / EPSILON - lu.max() - ktu.double().log())
        change = max((lu - log_u).abs().max().item(), (lv - log_v).abs().max().item())
        log_u, log_v = lu, lv
        if not math.isfinite(change) or not torch.isfinite(lv).all():
            raise ValueError("Nonfinite Sinkhorn update")
        if change < TOL:
            break
    else:
        raise RuntimeError(f"Unbalanced Sinkhorn did not converge: {change}")

    u = (lu - math.log(n) - .25 / EPSILON).exp().to(x.dtype)
    v = (lv - math.log(m) - .25 / EPSILON).exp().to(x.dtype)
    rows, cols = lu.new_empty(n), lv.new_zeros(m)
    top, collision = lu.new_empty(n), lu.new_empty(n)
    for i in range(0, n, tile):
        sl = slice(i, i+tile)
        block = plan[sl].mul_(u[sl, None]).mul_(v)
        rows[sl] = block.sum(1, dtype=torch.float64)
        cols.add_(block.sum(0, dtype=torch.float64))
        top[sl] = block.amax(1)
        collision[sl] = block.square().sum(1, dtype=torch.float64)
    # Independent fixed-point check against the two fitted marginal penalties.
    err = max(((n * rows).log() + lu * EPSILON / RHO).abs().max().item(),
              ((m * cols).log() + lv * EPSILON / RHO).abs().max().item())
    mass = rows.sum().item()
    if not math.isfinite(mass) or mass <= 0 or not math.isfinite(err) or err > 2e-5:
        raise ValueError(f"Invalid coupling: mass {mass}, log marginal residual {err}")
    for block in plan.split(tile):
        block.div_(mass)
    diagnostics = dict(iterations=step, max_log_change=change, marginal_log_error=err,
                       raw_mass=mass, effective_vb=mass**2 / rows.square().sum().item(),
                       effective_vc=mass**2 / cols.square().sum().item(),
                       median_top_vc_share=(top / rows).median().item(),
                       median_effective_vc_per_vb=(rows.square() / collision).median().item())
    return plan, log_u.cpu().numpy(), log_v.cpu().numpy(), diagnostics


def shuffled(values, groups, seed, repeats):
    """Row zero is observed, each later row independently permutes within strata."""
    result = np.broadcast_to(values, (repeats + 1, len(values))).copy()
    rng = np.random.default_rng(seed)
    for group in np.unique(groups):
        keep = np.flatnonzero(groups == group)
        result[1:, keep] = rng.permuted(result[1:, keep], axis=1)
    return result


def controls(b, repeats=PERMUTATIONS):
    """Reuse the same VC permutations for all three held-out stimuli."""
    region, cell = b["area"] >= 0, b["cell"] >= 0
    # All VC vectors stay in their sessions. Region and type nulls only
    # move positive labels between other eligible recipients.
    permutations = dict(
        cosine=shuffled(np.arange(len(region), dtype=np.int32), b["session"], SEED, repeats),
        area=shuffled(b["area"][region], b["session"][region], SEED + 1, repeats),
        cell=shuffled(b["cell"][cell], np.char.add(b["protocol"][cell], b["area"][cell].astype(str)),
                      SEED + 2, repeats))
    _, first, inverse = np.unique(b["mouse"][cell], return_index=True, return_inverse=True)
    tags = b["cell"][cell][first]
    protocols = b["protocol"][cell][first]
    if (np.array_equal(tags[inverse], b["cell"][cell])
            and np.array_equal(protocols[inverse], b["protocol"][cell])):
        permutations["cell_mouse"] = shuffled(tags, protocols, SEED + 3, repeats)[:, inverse]
    return permutations


def project(plan, values, tile=TILE):
    """Transport VB features to VC without forming a second dense plan."""
    result = plan.new_zeros((plan.shape[1], values.shape[1]))
    for i in range(0, len(values), tile):
        result.addmm_(plan[i:i+tile].T, values[i:i+tile])
    return result


def cosine_scores(plan, x, y, indices):
    transported = project(plan, x)
    results = []
    # At most 8 shuffled copies of VC's held-out points (~306 MiB).
    for start in range(0, len(indices), 8):
        ids = torch.as_tensor(indices[start:start+8], device=y.device, dtype=torch.long)
        scores = y[ids].mul_(transported).sum((1, 2), dtype=torch.float64)
        results.append(scores)
    return torch.cat(results).cpu().numpy()


def agreement(plan, labels, valid_vc, assignments, classes):
    """Rows are VB types, columns VC types, conditioned on doubly labeled mass."""
    indicators = (labels[:, None] == np.arange(len(classes))).astype(np.float32)
    by_vc = project(plan, torch.as_tensor(indicators, device=plan.device, dtype=plan.dtype))
    weighted = by_vc.cpu().double().numpy()[valid_vc]
    mass = weighted.sum()
    if mass <= 0 or not np.isfinite(mass):
        raise ValueError("No labeled coupling mass")
    result, details = {}, {}
    for key, shuffle in assignments.items():
        if len(weighted) != shuffle.shape[1] or shuffle.min() < 0 or shuffle.max() >= len(classes):
            raise ValueError("Invalid permutation support")
        matrix = weighted.T @ (shuffle[0, :, None] == np.arange(len(classes))) / mass
        scores = np.empty(len(shuffle))
        for start in range(0, len(scores), 64):
            scores[start:start+64] = weighted[np.arange(len(weighted)), shuffle[start:start+64]].sum(1) / mass
        np.testing.assert_allclose(scores[0], np.trace(matrix), atol=1e-9)
        result[key] = scores
        if key != "cell_mouse":  # Same observed matrix for both type controls.
            vb, vc = matrix.sum(1), matrix.sum(0)
            details[key] = dict(labeled_mass=float(mass), matrix=matrix.tolist(),
                                independent=float(vb @ vc),
                                given_vb=[float(d/m) if m else None for d, m in zip(matrix.diagonal(), vb)],
                                given_vc=[float(d/m) if m else None for d, m in zip(matrix.diagonal(), vc)])
    return result, details


def summarize(scores):
    obs, null = float(scores[0]), scores[1:]
    if not np.isfinite(scores).all() or len(null) < 2:
        raise ValueError("Invalid permutation scores")
    return dict(observed=obs, delta=obs - float(null.mean()), null_mean=float(null.mean()),
                null_sd=float(null.std(ddof=1)), null_95=np.percentile(null, [2.5, 97.5]).tolist(),
                p_ge=float((1 + np.count_nonzero(null >= obs)) / len(scores)))


def support(meta):
    def counts(mask):
        return dict(neurons=int(mask.sum()), mice=len(set(meta["mouse"][mask])),
                    sessions=len(set(meta["session"][mask])))
    stats = {"all": counts(meta["area"] >= -1)}
    for name, labels in (("area", AREAS), ("cell", TYPES)):
        stats[name] = counts(meta[name] >= 0)
        stats[name]["classes"] = {label: counts(meta[name] == i) for i, label in enumerate(labels)}
    return stats


@torch.inference_mode()
def evaluate(x, y, a, b, repeats=PERMUTATIONS):
    x, y = normalize(x), normalize(y)
    permutations = controls(b, repeats)
    stats = dict(vb=support(a), vc=support(b), folds={})
    saved, draws = {}, {k: [] for k in permutations}
    for held, key in enumerate(base.SHARED):
        print("Holding out", key, flush=True)
        plan, lu, lv, diag = solve(x, y, held)
        saved[f"log_u_{key}"], saved[f"log_v_{key}"] = lu, lv
        scores = dict(cosine=cosine_scores(plan, x[:, held], y[:, held], permutations["cosine"]))
        extra = {}
        for name, labels in (("area", AREAS), ("cell", TYPES)):
            selection = {k: v for k, v in permutations.items() if k.startswith(name)}
            values, info = agreement(plan, a[name], b[name] >= 0, selection, labels)
            scores.update(values)
            extra.update(info)
        del plan
        fold = {k: {**summarize(v), **extra.get(k, {})} for k, v in scores.items()}
        stats["folds"][key] = dict(solver=diag, **fold)
        for k, v in scores.items():
            draws[k].append(v)
        print(key, diag, {k: fold[k]["observed"] for k in scores}, flush=True)
    stats["mean"] = {}
    for k, v in draws.items():
        saved[f"scores_{k}"] = np.stack(v)
        stats["mean"][k] = summarize(np.mean(v, axis=0))
    return stats, saved


def main():
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    args = parser.parse_args()
    out = Path(os.environ["EDEN_OUTPUT_DIR"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    x, y, a, b, ids, joint = load_inputs(ArtifactStore(args.store))
    print("Verified inputs", x.shape, y.shape, joint["run_id"], flush=True)
    inputs = [dict(collectionId=base.PARENT, versionId=base.PARENT),
              dict(collectionId="nuclr-art-ws-vc-optotag", versionId=VC_LABELS)]
    recipe = dict(operation="allen_stimulus_transport", inputs=inputs, joint=joint,
                  blocks=base.SHARED, area=AREAS, cell=TYPES, seed=SEED, permutations=PERMUTATIONS,
                  cost="1 - mean(raw encoder cosine) on the two other blocks",
                  kernel="uniform product reference * exp(-cost / epsilon)",
                  epsilon=EPSILON, marginal_kl=RHO, max_log_change=TOL,
                  scaling="P = diag(exp(log_u)) K diag(exp(log_v)), normalized by raw_mass",
                  cohort="Both splits, VB then BO then FC, excluding constant stimulus triplets",
                  labels="Positive rate in six VIS areas, verified Sst/Vip among these cells",
                  matrices="Row VB, column VC. Condition on both ends eligible. independent = dot of marginals",
                  nulls=dict(cosine="VC vectors within session", area="VC area within session",
                             cell="VC tags within area and protocol",
                             cell_mouse="VC Cre line across single-line mice within protocol if available"),
                  scores="Rows are held-out blocks, columns observed then paired permutations. Equal fold means.",
                  script=file_digest(__file__), implementation=implementation_stamp(),
                  device=torch.cuda.get_device_name(), precision="FP32, TF32 off, FP64 log scales")
    write_json(out / "resolved.json", recipe)
    stats, saved = evaluate(torch.from_numpy(x).cuda(), torch.from_numpy(y).cuda(), a, b)
    stats.update(joint=joint, areas=AREAS, types=TYPES, permutations=PERMUTATIONS,
                 peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                 peak_reserved_bytes=torch.cuda.max_memory_reserved())
    write_json(out / "summary.json", stats)
    with (out / "transport.npz").open("xb") as f:
        np.savez_compressed(f, unit_uid=ids, n_vb=len(x), blocks=base.SHARED, **saved)
    outputs = [dict(versionId=file_digest(out / name), path=name, kind="analysis",
                    seed=SEED, epoch=joint["epoch"], step=joint["steps"])
               for name in ("summary.json", "transport.npz", "resolved.json")]
    write_json(out / "eden-artifacts.json", dict(inputs=inputs, outputs=outputs))
    print("Mean scores", stats["mean"], flush=True)


if __name__ == "__main__":
    main()
