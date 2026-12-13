"""Extract frozen VBN neuron identities with an audited pre-test activity boundary."""

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--config', default='configs/extraction/zen_vb_reward_e112.json')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--local', action='store_true', help='Use the explicitly authorized workstation GPU')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--batch-windows', type=int, default=8)
    parser.add_argument('--max-batch-units', type=int, default=6000)
    parser.add_argument('--gpu-memory-fraction', type=float, default=.35)
    args = parser.parse_args()
    from src.artifacts.zen_vb_extraction import prepare_extraction, verify_collection
    with open(args.config) as handle:
        config = json.load(handle)
    extraction, summary = prepare_extraction(config)
    print(json.dumps(summary, indent=2), flush=True)
    if args.prepare_only:
        return
    if not args.local and not (os.getenv('SLURM_JOB_ID') and os.getenv('SLURM_STEP_ID')):
        raise RuntimeError('Use an allocated GPU step or --local for an authorized workstation run')
    if not 0 < args.gpu_memory_fraction <= 1:
        raise ValueError('GPU memory fraction must be in (0, 1]')
    import torch
    torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    from src.artifacts.multi_extract import extract_many
    produced = extract_many(extraction, workers=args.workers, batch_windows=args.batch_windows,
                            max_batch_units=args.max_batch_units)
    for record in produced:
        print(json.dumps(verify_collection(extraction, record['collection_id']), indent=2), flush=True)


if __name__ == '__main__':
    main()
