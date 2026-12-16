"""Frequency decoding on raw VC spikes with controlled trial redundancy."""
import argparse
from bisect import bisect_left
import csv
import json
from pathlib import Path
import shutil
import subprocess

import h5py
import numpy as np
import torch

from src.vc_unique_ema import REGIMES, PERIOD, classifier, evaluate, predict, schedules, train


def table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def bin_session(path, cfg, *, include_test=True):
    """Use complete, non-overlapping presentation windows in the recording domain."""
    with h5py.File(path, "r") as f:
        if str(f["session"].attrs["id"]) != path.stem:
            raise ValueError("Session ID mismatch")
        stim = f["drifting_gratings"]
        times, end = stim["start"][:], stim["end"][:]
        duration = cfg["bins"] * cfg["bin_s"]
        freq = stim["temporal_frequency"][:]
        domain = np.zeros(len(times), dtype=bool)
        for a, b in zip(f["domain/start"][:], f["domain/end"][:]):
            domain |= (times >= a) & (times + duration <= b)
        domain &= (times >= f["spikes/domain/start"][0]) & (times + duration <= f["spikes/domain/end"][-1])
        masks = np.stack([stim[k + "_mask"][:] for k in ("train", "valid", "test")])
        if masks.sum(0).max() > 1:
            raise ValueError("Trial split overlap")
        if not include_test:
            masks = masks[:2]
        kept = np.flatnonzero(domain & (times + duration <= end) & np.isin(freq, cfg["hz"]) & masks.any(0))
        t = times[kept]
        if not len(t) or np.any(np.diff(t) < duration):
            raise ValueError("Missing, unsorted or overlapping stimulus intervals")
        split = [np.flatnonzero(row[kept]) for row in masks]
        y = np.searchsorted(cfg["hz"], freq[kept])
        areas = f["units/area_name"].asstr()[:]
        channels = np.flatnonzero(np.isin(areas, cfg["areas"]))
        if not len(channels):
            raise ValueError("Missing visual cortical units")
        counts = np.zeros((len(t), len(channels), cfg["bins"]), dtype=np.float32)
        ts, uid = f["spikes/timestamps"], f["spikes/unit_index"]
        # Read contiguous stretches rather than loading the entire recording.
        for block in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > 10) + 1):
            lo, hi = bisect_left(ts, t[block[0]]), bisect_left(ts, t[block[-1]] + duration)
            timestamps, units = ts[lo:hi], uid[lo:hi]
            if np.any(np.diff(timestamps) < 0) or np.any((units < 0) | (units >= len(areas))):
                raise ValueError("Invalid spike table")
            for trial in block:
                left, right = np.searchsorted(timestamps, [t[trial], t[trial] + duration])
                bins = np.floor((timestamps[left:right] - t[trial]) / cfg["bin_s"]).astype(int)
                codes = units[left:right] * cfg["bins"] + bins.clip(0, cfg["bins"] - 1)
                counts[trial] = np.bincount(codes, minlength=len(areas)*cfg["bins"]).reshape(len(areas), -1)[channels]
        active = counts[split[0]].sum((0, 2)) > 0
        unit_ids = f["units/id"].asstr()[:][channels[active]].astype(str)
        if not active.any() or len(set(unit_ids)) != len(unit_ids):
            raise ValueError("No unique active training units")
        raw = torch.from_numpy(np.sqrt(counts[:, active]))
        mean = raw[split[0]].mean((0, 2), keepdim=True)
        scale = raw[split[0]].std((0, 2), unbiased=False, keepdim=True).clamp_min(.25)
        metadata = dict(unit_ids=unit_ids, areas=areas[channels[active]].astype(str),
                        trial_ids=kept, start=t, hz=freq[kept], orientation=stim["orientation"][:][kept],
                        mean=mean.numpy(), scale=scale.numpy(), subject=str(f["subject"].attrs["id"]),
                        available=len(times))
        return ((raw-mean)/scale).contiguous(), y, split, metadata


def score_run(x, y, valid, test, checkpoints, cfg, folder):
    """Select fixed decay without consulting test data. Score the locked late endpoints."""
    network = classifier(x.shape[1]).eval()
    last = checkpoints[max(checkpoints)]
    validation = {k: evaluate(predict(network, w, x[valid]), y[valid])[0] for k, w in last.items()}
    fixed = min((k for k in validation if k.startswith("fixed_")), key=validation.get)
    stats, outputs = [], {}
    for t, states in checkpoints.items():
        for name, state in states.items():
            z = predict(network, state, x[test])
            ce, ba = evaluate(z, y[test])
            stats.append(dict(step=t, method=name, ce=ce, ba=ba))
            outputs[f"{t}_{name}"] = z.numpy()
    np.savez_compressed(folder / "predictions.npz", truth=y[test].numpy(), **outputs)
    np.savez_compressed(folder / "final_weights.npz", **{k: v.numpy() for k, v in last.items()})
    table(folder / "endpoints.csv", stats)
    result = []
    for method in last:
        selected = [r for r in stats if r["method"] == method]
        result.append(dict(method=method, fixed_choice=fixed, validation_ce=validation[method],
                           test_ce=selected[-1]["ce"], test_ba=selected[-1]["ba"],
                           late_ce=np.mean([r["ce"] for r in selected]), late_ba=np.mean([r["ba"] for r in selected])))
    return result


def run(folder, paths, cfg):
    metrics, contrasts, diagnostics, audit = [], [], [], []
    torch.set_num_threads(1)
    for path in paths:
        session = path.stem
        base = folder / session
        base.mkdir()
        x, labels, (fit, valid, test), meta = bin_session(path, cfg)
        for name, ix in (("train", fit), ("validation", valid), ("test", test)):
            counts = np.bincount(labels[ix], minlength=5)
            if counts.min() == 0:
                raise ValueError(f"Missing frequency in {session} {name}: {counts}")
            audit.append(dict(session=session, subject=meta["subject"], units=x.shape[1],
                              trials=meta["available"], split=name, used=len(ix),
                              **{f"hz_{hz}": n for hz, n in zip(cfg["hz"], counts)}))
        print("SPLIT", session, audit[-3:], flush=True)
        np.savez_compressed(base / "inputs.npz", fit=fit, valid=valid, test=test, **meta)
        batches = schedules(labels, fit, cfg)
        np.savez_compressed(base / "batches.npz", **batches)
        y = torch.from_numpy(labels).long()
        warm_losses = None
        for regime in REGIMES:
            out = base / regime
            out.mkdir()
            tag = dict(session=session, regime=regime)
            steps, states = train(x, y, valid, batches[regime], cfg)
            warm = [s["train_ce"] for s in steps[:cfg["warmup"]]]
            if warm_losses is not None:
                np.testing.assert_array_equal(warm, warm_losses)
            warm_losses = warm
            table(out / "steps.csv", steps)
            records = score_run(x, y, valid, test, states, cfg, out)
            metrics.extend(dict(**tag, **r) for r in records)
            results = {r["method"]: r for r in records}
            ada = results["adaptive"]
            for name in ("student", "matched", "shuffled", "inverted", ada["fixed_choice"]):
                other = results[name]
                contrasts.append(dict(**tag, baseline=name, ce_gain=other["test_ce"]-ada["test_ce"],
                    ba_gain=ada["test_ba"]-other["test_ba"], late_ce_gain=other["late_ce"]-ada["late_ce"],
                    late_ba_gain=ada["late_ba"]-other["late_ba"]))
            probes = [s for s in steps if "fast_gain" in s]
            for n in sorted(set(r["unique"] for r in probes)):
                sub = [r for r in probes if r["unique"] == n]
                gains = np.array([r["fast_gain"] for r in sub])
                diagnostics.append(dict(**tag, unique=n, probes=len(sub), mean_fast_gain=gains.mean(),
                    median_fast_gain=np.median(gains), fast_wins=np.mean(gains > 0),
                    **{f"best_{b}": sum(r["preferred"] == b for r in sub) for b in cfg["fork_grid"]}))
            print("DONE", session, regime, "adaptive", ada["test_ce"], "matched",
                  results["matched"]["test_ce"], "student", results["student"]["test_ce"], flush=True)
            del states
        del x
    for name, values in (("metrics", metrics), ("contrasts", contrasts), ("diagnostics", diagnostics),
                         ("splits", audit)):
        table(folder / f"{name}.csv", values)


def main():
    from threadpoolctl import threadpool_limits
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    cfg = json.loads(args.config.read_text())
    registry = json.loads(Path("configs/data_registry.json").read_text())
    dataset = registry["datasets"][cfg["dataset"]]
    root = Path(registry["root"]) / dataset["directory"]
    paths = [root / (session + ".h5") for session in cfg["sessions"]]
    store = ArtifactStore(args.store)
    args.work.mkdir(parents=True, exist_ok=True)
    recipe = dict(operation="vc_unique_trial_ema_v1", config=cfg, release=dataset["release"],
                  input_sha256={str(path): file_digest(path) for path in paths},
                  code=implementation_stamp(), script_sha256=file_digest(__file__),
                  commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    write_json(args.work / "resolved.json", recipe)
    with store.build("analyses", recipe, "Unique-trial EMA on VC drifting gratings") as (stage, aid):
        if stage is not None:
            with threadpool_limits(limits=1):
                run(stage, paths, cfg)
            shutil.copy2(__file__, stage / "runner.py")
            shutil.copy2("src/vc_unique_ema.py", stage / "vc_unique_ema.py")
    store.read("analyses", aid, verify=True)
    dest = store.path("analyses", aid)
    write_json(args.work / "result.json", dict(analysis_id=aid, path=str(dest), verified=True))
    print("Verified", dest, flush=True)


if __name__ == "__main__":
    main()
