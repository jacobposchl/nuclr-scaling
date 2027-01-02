"""Check, apply or independently verify a reviewed NuCLR metadata storage plan."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts.collection_dedup import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--host", choices=["workstation"], required=True)
    parser.add_argument("--mode", choices=["check", "apply", "verify"], required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--loader-id", required=True)
    parser.add_argument("--plan-sha256", help="Required on apply, from the reviewed check")
    parser.add_argument("--state-sha256", help="Required on verify, from the successful apply")
    parser.add_argument("--protect-shared", action="store_true",
                        help="Include owner/group-writable duplicates and drop all write bits on new copies")
    args = parser.parse_args()
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("WANDB_MODE") != "disabled"
            or not os.environ.get("EDEN_JOB_ID") or not os.environ.get("EDEN_OUTPUT_DIR")):
        parser.error("Use a CPU-only Eden workstation Job with independent output")
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"
    result = run(args.store, Path(os.environ["EDEN_OUTPUT_DIR"]), args.mode,
                 args.manifest_sha256, args.loader_id, protect=args.protect_shared,
                 plan_sha256=args.plan_sha256, state_sha256=args.state_sha256)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
