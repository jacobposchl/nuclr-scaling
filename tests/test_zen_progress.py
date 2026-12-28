"""Check distinct fit counts and the handoff between initialization and the queues."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import run_zen_progress as grid


class GridTests(unittest.TestCase):
    def test_grid(self):
        for seed in (42, 43, 44):
            plan = grid.selections(seed)
            self.assertEqual(sum(2 * len(grid.TASKS[d]) * len(v) for d, v in plan.items()), 42)
            self.assertTrue(all(labels[0] == f'init-s{seed}' for labels in plan.values()))
            self.assertEqual(len(grid.required(plan)[1]), 8)
        self.assertNotIn('joint-e20', grid.selections(42)['ibl'])
        self.assertIn('joint-e20', grid.selections(42)['vb'])

    def test_handoff(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            parents, keys = grid.required(grid.selections(42))
            cmd = ['--output-dir', folder, '--artifact-root', folder, '--data-root', folder,
                   '--seed', '42', '--ibl-ccf', 'ibl', '--vb-ccf', 'vb']
            for k in sorted(keys):
                cmd.extend(['--checkpoint', k, k, folder, 'hash'])
            args = grid.cli(cmd)
            seen = []

            def fake_control(path, seed, refs):
                self.assertEqual([c for c, _, _ in refs], parents)
                return 'init', path, 'sha'

            def fake_run(command, **kwargs):
                table = Path(command[command.index('--output-dir')+1])
                ds = table.name
                self.assertEqual('--metrics-only' in command, ds == 'ibl')
                inputs = [command[i+1] for i,k in enumerate(command) if k == '--checkpoint']
                self.assertEqual(inputs, grid.selections(42)[ds])
                rows = [dict(label=k, task=t, ccf=b) for k in inputs
                        for t in grid.TASKS[ds] for b in (False, True)]
                grid.atomic_json(table/'sweep/queue-status.json', dict(state='completed', completed=rows))
                seen.extend(rows)

            with (patch.dict(sys.modules, {'scripts.zen_initial_control': SimpleNamespace(make_control=fake_control)}),
                  patch('torch.cuda.device_count', return_value=1),
                  patch.object(grid.ArtifactStore, 'read', return_value={}),
                  patch.object(grid, 'verify_input', side_effect=lambda *row, **kw: row[1:]),
                  patch.object(grid, 'check_free_storage'),
                  patch.object(grid.subprocess, 'run', side_effect=fake_run)):
                grid.run(args)
            self.assertEqual(len(seen), 42)
            self.assertEqual(json.loads((root/'progress/status.json').read_text())['state'], 'completed')
