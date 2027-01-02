"""Stage a pinned set of portable packages together for one Globus selection."""

import argparse
import json
from pathlib import Path

from src.artifacts.lifecycle import atomic_json, working_path
from src.artifacts.packages import build_package, plan_package
from src.artifacts.inputs import add_input_args, store_from_args


def plan_transfer(store, selection):
    """Resolve all pairs before staging, even when several extractions exist."""
    plans = {}
    for spec in selection['packages']:
        name = spec['name']
        if name in plans:
            raise ValueError(f'Duplicate package name: {name}')
        expected = spec['collections']
        if not expected:
            raise ValueError(f'No collections selected for {name}')
        plan = plan_package(
            store, [spec['run_id']], epochs=','.join(expected),
            products=('checkpoints', 'collections'), datasets=selection['datasets'],
            output_mode=selection['output_mode'], collection_ids=list(expected.values()))
        actual = {str(row['epoch']): row['id'] for row in plan['artifacts']
                  if row['kind'] == 'collections'}
        if actual != expected or plan['dependencies']:
            raise ValueError(f'Unexpected epoch mapping or external dependencies for {name}')
        plans[name] = plan
    if not plans:
        raise ValueError('Empty transfer selection')
    return plans


def stage_transfer(store, selection, output, parent):
    output = working_path(output, store.root)
    parent = working_path(parent, store.root)
    if output == parent or output.is_relative_to(parent):
        raise ValueError('Save plans and receipts outside the transfer folder')
    plans = plan_transfer(store, selection)
    expected = {f"{name}-{plan['package_id'][:12]}" for name, plan in plans.items()}
    if parent.exists() and any(p.name not in expected for p in parent.iterdir()):
        raise ValueError(f'Unrelated files in transfer folder: {parent}')
    receipts = {}
    for name, plan in plans.items():
        atomic_json(output / f"{plan['package_id']}-plan.json", plan)
        print(f"Staging {name}: {len(plan['files'])} files, {plan['payload_bytes']} bytes",
              flush=True)
        receipts[name] = build_package(store, plan, name, output_parent=parent)
    if {p.name for p in parent.iterdir()} != expected:
        raise ValueError(f'Transfer folder contents changed: {parent}')
    summary = {'path': str(parent), 'packages': receipts,
               'payload_bytes': sum(r['payload_bytes'] for r in receipts.values())}
    atomic_json(output / 'transfer-ready.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', required=True)
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--output-parent', type=Path, required=True)
    add_input_args(parser)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text())
    result = stage_transfer(store_from_args(args), selection, args.output, args.output_parent)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
