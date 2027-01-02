"""Extract every checkpoint on every selected session within an existing GPU allocation."""

import argparse
import json
import os


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--gpus', type=int, default=4)
    parser.add_argument('--workers', type=int, default=12, help='Input workers per GPU')
    parser.add_argument('--batch-windows', type=int, default=64)
    parser.add_argument('--max-batch-units', type=int, default=48000)
    from src.artifacts.inputs import add_input_args, parse_handoff
    add_input_args(parser)
    args = parser.parse_args()
    inputs = parse_handoff(args.eden_inputs, args.host)
    if not os.getenv('SLURM_JOB_ID') or not os.getenv('SLURM_STEP_ID'):
        raise RuntimeError('Run inside an existing compute allocation')
    if args.gpus * (args.workers + 4) > int(os.environ['SLURM_CPUS_PER_TASK']):
        raise ValueError('Worker and inference threads exceed allocated CPUs')
    from src.artifacts.parallel_extract import extract_many_parallel
    with open(args.config) as handle:
        config = json.load(handle)
    from src.artifacts.store import ArtifactStore
    from src.artifacts.tracking import tracked_execution
    with tracked_execution(ArtifactStore(config.get('store', 'artifacts'), inputs=inputs), 'embedding_extraction',
                           dict(config=config, arguments=vars(args))):
        extract_many_parallel(config, gpu_count=args.gpus, workers=args.workers,
                              batch_windows=args.batch_windows, max_batch_units=args.max_batch_units, inputs=inputs)


if __name__ == '__main__':
    main()
