#!/usr/bin/env python
"""Build and verify shared neuron coordinates on an authorized compute machine."""

import argparse
import os
from pathlib import Path
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=root / "configs/registries/parcc_allen_full_non_opto_ibl.json")
    parser.add_argument("--vc-metadata", type=Path, default=root / "artifacts/.working/cache/allen_vc_cell_types/allen_vc_2019.csv")
    parser.add_argument("--artifact-root", type=Path, default=root / "artifacts")
    parser.add_argument("--protocol", type=Path, help="Optional ZEN protocol for reporting retained-neuron coverage")
    parser.add_argument("--result", type=Path, help="Write a small JSON pointer after successful validation")
    parser.add_argument("--local", action="store_true", help="Use an explicitly authorized local machine")
    args = parser.parse_args()
    if not args.local and (not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURM_STEP_ID")):
        parser.error("Run inside an existing authorized CPU job step, not on the login node")
    sys.path.insert(0, str(root))
    from src.artifacts.ccf_coordinates import build_coordinates
    from src.artifacts.store import write_json
    path = build_coordinates(args.registry, args.vc_metadata, artifact_root=args.artifact_root,
                             protocol_path=args.protocol)
    if args.result:
        args.result.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.result, {"artifact": str(path), "status": "validated", "job_id": os.environ.get("SLURM_JOB_ID")})
    print(f"Validated shared CCF coordinates: {path}", flush=True)


if __name__ == "__main__":
    main()
