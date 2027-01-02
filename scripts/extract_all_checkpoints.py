"""Run only as a step inside a user-authorized allocation."""
import argparse
import json
import os


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--workers', type=int, help='Default: allocated CPUs minus 2, capped at 12')
    parser.add_argument('--batch-windows', type=int, default=16)
    parser.add_argument('--max-batch-units', type=int, default=12000)
    parser.add_argument('--smoke', action='store_true')
    from src.artifacts.inputs import add_input_args, parse_handoff
    add_input_args(parser)
    args = parser.parse_args()
    inputs = parse_handoff(args.eden_inputs, args.host)
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Run inside an existing compute allocation')
    if args.workers is None:
        args.workers = min(12, int(os.environ['SLURM_CPUS_PER_TASK']) - 2)
    if args.workers < 1 or args.workers + 2 > int(os.environ['SLURM_CPUS_PER_TASK']):
        raise ValueError('Input workers exceed the allocated CPU budget')
    from src.artifacts.multi_extract import extract_many
    config = json.load(open(args.config))
    if args.smoke:
        from src.datasets.allen_sessions import AllenRegistry
        from src.artifacts.collections import expand_selection
        selection = expand_selection(AllenRegistry(config['registry']), config['datasets'])
        config['datasets'] = [dict(dataset_id=dataset,
            sessions=[next(s['session_id'] for s in selection if s['dataset_id'] == dataset)])
            for dataset in sorted({s['dataset_id'] for s in selection})]
        config['max_windows_per_session'] = 2
        config['work_directory'] += '-smoke'
    from src.artifacts.store import ArtifactStore
    from src.artifacts.tracking import tracked_execution
    with tracked_execution(ArtifactStore(config.get('store', 'artifacts'), inputs=inputs), 'embedding_extraction',
                           dict(config=config, arguments=vars(args))):
        extract_many(config, workers=args.workers, batch_windows=args.batch_windows,
                     max_batch_units=args.max_batch_units, inputs=inputs)


if __name__ == '__main__':
    main()
