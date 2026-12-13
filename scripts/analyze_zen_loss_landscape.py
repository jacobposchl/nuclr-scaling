"""Evaluate saved ordinary/EMA decoders on fixed data without training updates."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    if not args.local and (not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURM_STEP_ID")):
        parser.error("Requires an authorized compute step or --local")
    os.environ["WANDB_MODE"] = "disabled"
    import torch
    from src.artifacts.lifecycle import atomic_json
    from src.artifacts.store import implementation_stamp
    from src.decoding.loss_landscape import run_case, plot_results, write_csv

    if torch.cuda.device_count() != 1:
        parser.error("Expose exactly one GPU")
    torch.cuda.set_device(0)
    config = json.loads(args.config.read_text())
    if (config["trials_per_recording"] < 1 or config["batch_size"] < 1 or config["workers"] < 0
            or sorted(set(config["alphas"])) != config["alphas"] or not {0., 1.}.issubset(config["alphas"])):
        raise ValueError("Invalid diagnostic panel or interpolation settings")
    output = Path(config["output"]).resolve()
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "config.json", config)
    state = dict(state="running", pid=os.getpid(), implementation=implementation_stamp(), cases=[],
        method=dict(weights="float32; linear interpolation of decoder parameters only", dropout="disabled in every module",
            precision="bf16 autocast; float32 loss/metrics; endpoint fp16 forward cross-check",
            gradients="Gradient of fixed-panel mean BCE; no clipping, weight decay, or optimizer updates",
            panel="Uniform sample of up to 32 trials per recording; seed fixed; no unit dropout",
            endpoint_performance="All validation and held-out trials; balanced accuracy averaged across recordings",
            limitation="One parameter-space direction and finite data panels do not establish a local minimum"))

    def update():
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        atomic_json(output / "status.json", state)

    update()
    curves, gradients, endpoints, recordings = [], [], [], []
    try:
        for i, case in enumerate(config["cases"]):
            state["current_case"] = case["label"]
            update()
            folder = output / f"case_{i + 1}"
            folder.mkdir()
            meta, c, g, e, r = run_case(case, config, folder)
            if state["cases"] and (meta["panels"] != state["cases"][0]["panels"]
                                   or meta["full_evaluation"] != state["cases"][0]["full_evaluation"]):
                raise ValueError("Diagnostic batches differ across feature controls")
            state["cases"].append(meta)
            curves.extend(c)
            gradients.extend(g)
            endpoints.extend(e)
            recordings.extend(r)
            for name, rows in (("interpolation", curves), ("endpoint_gradients", gradients),
                               ("endpoint_performance", endpoints), ("endpoint_recordings", recordings)):
                write_csv(output / f"{name}.csv", rows)
            update()
        plot_results(curves, gradients, endpoints, output)
        state["state"] = "complete"
        print(f"Completed: {output}", flush=True)
    except BaseException as error:
        state.update(state="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        update()


if __name__ == "__main__":
    main()
