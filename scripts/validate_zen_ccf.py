#!/usr/bin/env python
"""Coordinate audit, reference check, tests and bounded ZEN reward validation.

Run only within an existing user-authorized GPU job step. Does not allocate a
node, launch full training, or change the source HDF5 files.
"""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts.lifecycle import resolve_path


def verify_baseline(root, output, baseline_summary, embeddings, path):
    """Compare scientific settings and consumed payloads, resolving equivalent paths."""
    from omegaconf import OmegaConf
    from hydra import compose, initialize_config_dir
    baseline = json.loads(resolve_path(baseline_summary, root=root / "artifacts").read_text())
    if baseline["state"] != "complete" or baseline["unit_encoder"] != embeddings:
        raise ValueError("The completed no-CCF baseline must use the selected embedding preset")
    results = resolve_path(baseline["runs"]["reward"]["results"], root=root / "artifacts")
    saved_cfg = OmegaConf.load(results / "config.yaml")
    with initialize_config_dir(version_base="1.2", config_dir=str(root / "configs")):
        ccf_cfg = compose(config_name="train_zen_ibl_ccf", overrides=[f"ccf.artifact_id={path.name}",
                                                                     f"unit_encoder={embeddings}"])
    previous, current = [OmegaConf.to_container(cfg, resolve=True) for cfg in (saved_cfg, ccf_cfg)]
    for cfg in (previous, current):
        for key in ("artifact_root", "embs_path"):
            if cfg["unit_encoder"].get(key) is not None:
                cfg["unit_encoder"][key] = str(Path(cfg["unit_encoder"][key]).expanduser().resolve())
    for key in ("task", "dataset", "unit_encoder", "seed", "batch_size", "num_epochs", "lr", "wd",
                "grad_clip", "train_transform", "eval_transform", "early_stopping", "model_ema",
                "precision", "unit_encoder_window_gap", "unit_encoder_train", "val", "test"):
        if previous[key] != current[key]:
            raise ValueError(f"CCF full-run configuration differs from baseline: {key}")
    for key, value in previous["decoder"].items():
        if key != "_target_" and current["decoder"].get(key) != value:
            raise ValueError(f"CCF reference decoder setting differs: {key}")
    report = json.loads((output / "with_ccf/validation.json").read_text())
    saved_embeddings = json.loads((results / "embeddings.json").read_text())
    if report["embedding_source"] != saved_embeddings:
        raise ValueError("Validated embeddings differ from saved baseline")
    validated_protocols = list((output / "with_ccf/results").glob("*/protocol.json"))
    if len(validated_protocols) != 1:
        raise ValueError("Expected exactly one CCF validation recording protocol")
    for protocol_path in validated_protocols:
        if json.loads(protocol_path.read_text()) != json.loads((results / "protocol.json").read_text()):
            raise ValueError("Validated recording protocol differs from saved baseline")


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-job-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-path", type=Path, default=root / ".validation-deps/ccf-reference")
    parser.add_argument("--embeddings", choices=["zen_nuclr_ibl_e10", "zen_nuclr_scaled_e10", "zen_nuclr_42m_e10",
                                               "zen_nuclr_42m_deep_e5", "zen_nuclr_42m_deep_e10", "zen_reference"],
                        default="zen_nuclr_ibl_e10")
    parser.add_argument("--baseline-summary", type=Path,
                        default=root / "runs/zen-ibl/nuclr-ibl-e10-reward-full-20261126/summary.json")
    parser.add_argument("--verify-existing", action="store_true",
                        help="Recheck comparison settings after successful numerical checks in this output directory")
    args = parser.parse_args()
    args.baseline_summary = resolve_path(args.baseline_summary, root=root / "artifacts")
    if os.environ.get("SLURM_JOB_ID") != args.expected_job_id or not os.environ.get("SLURM_STEP_ID"):
        parser.error("Run inside the specified existing authorized job step")
    os.chdir(root)
    sys.path.insert(0, str(root))
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    status = {"state": "started", "job_id": args.expected_job_id,
              "scope": "bounded validation, no full decoding run", "checks": {}}

    def save():
        (args.output / "summary.json").write_text(json.dumps(status, indent=2, allow_nan=False) + "\n")

    if args.verify_existing:
        status = json.loads((args.output / "summary.json").read_text())
        required = ("test_ccf_coordinates.py", "test_zen_ccf.py", "test_zen_config.py", "test_zen_decoder.py",
                    "coordinates_and_reference", "without_ccf", "with_ccf")
        if status["job_id"] != args.expected_job_id or any(status["checks"].get(key) != "passed" for key in required):
            parser.error("Existing results do not contain every required passed check in this job")
        verify_baseline(root, args.output, args.baseline_summary, args.embeddings, Path(status["coordinate_artifact"]))
        status["checks"]["baseline_comparability"] = "passed"
        status["state"] = "passed"
        status.pop("error", None)
        save()
        print("Existing numerical checks and baseline comparison passed", flush=True)
        return

    save()
    try:
        for pattern in ("test_ccf_coordinates.py", "test_zen_ccf.py", "test_zen_config.py", "test_zen_decoder.py"):
            log = args.output / (pattern.removesuffix(".py") + ".log")
            with log.open("w") as stream:
                subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", pattern, "-v"],
                               check=True, stdout=stream, stderr=subprocess.STDOUT)
            status["checks"][pattern] = "passed"
            save()
            print(f"Passed {pattern}", flush=True)

        # Reference library is isolated from the project environment; it loads no atlas volume.
        import h5py
        import numpy as np
        if args.reference_path.is_dir():
            sys.path.append(str(args.reference_path.resolve()))
        from iblatlas import atlas
        from src.artifacts.ccf_coordinates import build_coordinates
        from src.artifacts.store import file_digest
        from src.datasets.ccf_coordinates import ibl_to_ccf
        reference = atlas.AllenAtlas.__new__(atlas.AllenAtlas)
        reference.res_um = 25
        reference.bc = atlas.get_bc(25)
        points = np.array([[0., 0., 0.], [.001, 0, 0], [0, .001, 0], [0, 0, -.001],
                           [.00000025, -.00000075, -.0000005]])
        np.testing.assert_allclose(ibl_to_ccf(points), reference.xyz2ccf(points, ccf_order="apdvml"), atol=1e-9, rtol=0)
        baseline = json.loads(args.baseline_summary.read_text())
        if baseline["state"] != "complete" or baseline["unit_encoder"] != args.embeddings:
            raise ValueError("The completed no-CCF baseline must use the selected embedding preset")
        results = resolve_path(baseline["runs"]["reward"]["results"], root=root / "artifacts")
        path = build_coordinates(root / "configs/registries/parcc_allen_full_non_opto_ibl.json",
                                 root / "artifacts/.working/cache/allen_vc_cell_types/allen_vc_2019.csv",
                                 artifact_root=root / "artifacts", protocol_path=results / "protocol.json")
        checked, max_error = 0, 0.
        with h5py.File(path / "coordinates.h5", "r") as handle:
            for group in handle["ibl_brain_wide_bench_2026"].values():
                raw, converted = group["raw_coordinates"][:], group["ccf_apdvml_um"][:]
                finite = np.isfinite(raw).all(axis=1)
                expected = reference.xyz2ccf(raw[finite], ccf_order="apdvml", mode="wrap")
                np.testing.assert_allclose(converted[finite], expected, rtol=0, atol=1e-8)
                checked += int(finite.sum())
                if finite.any():
                    max_error = max(max_error, float(np.abs(converted[finite] - expected).max()))
        status.update(coordinate_artifact=str(path), reference={"iblatlas_version": importlib.metadata.version("iblatlas"),
                      "source_sha256": file_digest(atlas.__file__), "neurons_checked": checked,
                      "maximum_difference_um": max_error})
        status["checks"]["coordinates_and_reference"] = "passed"
        status["baseline"] = {"summary": str(args.baseline_summary.resolve()),
                              "summary_sha256": file_digest(args.baseline_summary),
                              "unit_encoder": args.embeddings,
                              "best": baseline["runs"]["reward"]["best"]}
        save()
        for variant in ("without_ccf", "with_ccf"):
            output = args.output / variant
            command = [sys.executable, "scripts/validate_zen_decoder.py", "--task", "reward",
                       "--embeddings", args.embeddings, "--batch-size", "2", "--num-workers", "2", "--output", str(output)]
            if variant == "with_ccf":
                command += ["--ccf-artifact", path.name]
            with (args.output / f"{variant}.log").open("w") as stream:
                subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT)
            status["checks"][variant] = "passed"
            save()
            print(f"Passed bounded reward validation: {variant}", flush=True)
        verify_baseline(root, args.output, args.baseline_summary, args.embeddings, path)
        status["checks"]["baseline_comparability"] = "passed"
        status["state"] = "passed"
        save()
    except Exception as error:
        status.update(state="failed", error=f"{type(error).__name__}: {error}")
        save()
        raise
    print(f"Validation complete: {args.output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
