"""Extract matched VB checkpoint embeddings, then evaluate animal-held-out probes."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--local', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if not args.local:
        parser.error('Specify --local for explicitly authorized workstation evaluation')
    from src.utils.run_resources import require_idle_gpu, check_free_storage
    from src.artifacts.multi_extract import extract_many
    from src.artifacts.vb_pretrain_epoch_decoding import evaluate
    config = json.loads(args.config.read_text())
    require_idle_gpu('0')
    check_free_storage(config['work_directory'], 20)
    collections = extract_many(config, workers=args.workers, batch_windows=8, max_batch_units=6000)
    evaluate(collections, config['store'], config['evaluation_output'], config['atlas_directory'])


if __name__ == '__main__':
    main()
