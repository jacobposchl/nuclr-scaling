"""Exercise both pretraining seeds through the same supervised serial run."""
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from scripts import run_zen_ibl_pair as pair
from scripts import run_zen_progress as grid


class PairTests(unittest.TestCase):
    def simulate(self, stop=None):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            cmd = ['--output-dir', folder, '--artifact-root', folder, '--data-root', folder,
                   '--package', folder, '--ibl-ccf', 'anatomy']
            for seed in pair.SEEDS:
                keys = sorted(grid.required(grid.selections(seed))[1])
                for i, k in enumerate(keys):
                    cmd.extend(['--checkpoint', f'{seed}-{k}', f'{seed*10+i:064x}', 'a'*64])
            args = pair.cli(cmd)
            deadline = int(time.time()) + (3600 if stop == 'before' else 8*3600)
            seen = []

            def sweep(command, **kw):
                seed = pair.SEEDS[len(seen)]
                self.assertEqual(int(command[command.index('--finish-by-unix')+1]), deadline)
                self.assertIn('--metrics-only', command)
                target = Path(command[command.index('--output-dir')+1])
                self.assertEqual(target, root / f'seed-{seed}' / 'progress' / 'ibl')
                keys = [command[i+1] for i, arg in enumerate(command) if arg == '--checkpoint']
                self.assertEqual(keys, grid.selections(seed)['ibl'])
                seen.append(seed)
                rows = [dict(label=k, task=t, ccf=c)
                        for k in keys for t in grid.TASKS['ibl'] for c in (False, True)]
                state = 'time_budget_reached' if stop == seed else 'completed'
                grid.atomic_json(target / 'sweep/queue-status.json',
                                 dict(state=state, completed=rows[:7] if stop == seed else rows))

            init = SimpleNamespace(make_control=lambda *a: ('init', root, 'sha'))
            with (patch.dict(sys.modules, {'scripts.zen_initial_control': init}),
                  patch.object(torch.cuda, 'device_count', return_value=1),
                  patch.object(grid.ArtifactStore, 'read', return_value={}),
                  patch.object(grid, 'verify_input', side_effect=lambda *row, **kw: row[1:]),
                  patch.object(grid, 'check_free_storage'),
                  patch.object(grid.subprocess, 'run', side_effect=sweep)):
                pair.run(args, deadline)
                with self.assertRaises(FileExistsError):
                    pair.run(args, deadline)
            status = json.loads((root / 'ibl-progress.json').read_text())
            self.assertEqual(status['verified_fits'] + len(status['remaining']), 84)
            self.assertEqual(status['state'], 'completed' if not stop else 'time_budget_reached')
            return seen, status['verified_fits']

    def test_complete(self):
        self.assertEqual(self.simulate(), ([43, 44], 84))

    def test_partial(self):
        self.assertEqual(self.simulate('before'), ([], 0))
        self.assertEqual(self.simulate(43), ([43], 7))
        self.assertEqual(self.simulate(44), ([43, 44], 49))
