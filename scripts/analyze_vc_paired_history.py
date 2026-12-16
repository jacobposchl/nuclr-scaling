"""Run one validation-only paired-history experiment per VC recording."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import torch

from scripts.analyze_vc_unique_ema import bin_session, table
from src.vc_paired_history import run_session


def run(folder, paths, cfg):
    torch.set_num_threads(1)
    scores, pairs, summaries = [], [], []
    for path in paths:
        session = path.stem
        x, y, (fit, valid), meta = bin_session(path, cfg, include_test=False)
        print("START", session, "units", x.shape[1], "train", len(fit), "validation", len(valid), flush=True)
        rows, contrasts, arrays = run_session(x, y, fit, valid, meta["orientation"], cfg)
        scores.extend(dict(session=session, **r) for r in rows)
        pairs.extend(dict(session=session, **r) for r in contrasts)
        summary = dict(session=session, subject=meta["subject"], units=x.shape[1], train=len(fit),
                       validation=len(valid), pairs=len(contrasts))
        for name in ("alternating_gain", "blocked_gain", "interaction", "student_advantage", "fast_advantage"):
            summary[name] = np.mean([row[name] for row in contrasts])
        summary["positive_pairs"] = sum(row["interaction"] > 0 for row in contrasts)
        summaries.append(summary)
        np.savez_compressed(folder / (session + ".npz"), **arrays, **meta, fit=fit, valid=valid)
        print("DONE", summary, flush=True)
    table(folder / "scores.csv", scores)
    table(folder / "pairs.csv", pairs)
    table(folder / "summary.csv", summaries)


def main():
    from threadpoolctl import threadpool_limits
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    cfg = json.loads(args.config.read_text())
    registry = json.loads(Path("configs/data_registry.json").read_text())
    dataset = registry["datasets"][cfg["dataset"]]
    root = Path(registry["root"]) / dataset["directory"]
    paths = [root / (session + ".h5") for session in cfg["sessions"]]
    store = ArtifactStore(args.store)
    args.work.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), Path("scripts/analyze_vc_unique_ema.py"),
               Path("src/vc_unique_ema.py"), Path("src/vc_paired_history.py")]
    recipe = dict(operation="vc_paired_history_v1", config=cfg, release=dataset["release"],
                  input_sha256={str(path): file_digest(path) for path in paths},
                  code=implementation_stamp(), scripts={q.name: file_digest(q) for q in sources},
                  commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    write_json(args.work / "resolved.json", recipe)
    with store.build("analyses", recipe, "Paired 32-step VC history probes") as (stage, aid):
        if stage is not None:
            with threadpool_limits(limits=1):
                run(stage, paths, cfg)
            for path in sources:
                shutil.copy2(path, stage / path.name)
    store.read("analyses", aid, verify=True)
    dest = store.path("analyses", aid)
    write_json(args.work / "result.json", dict(analysis_id=aid, path=str(dest), verified=True))
    print("Verified", dest, flush=True)


if __name__ == "__main__":
    main()
