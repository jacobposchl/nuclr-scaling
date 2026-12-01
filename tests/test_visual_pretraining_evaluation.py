import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from src.artifacts.visual_pretraining_evaluation import verify_window_subset


class VisualPretrainingEvaluationTests(unittest.TestCase):
    def test_allows_smaller_population_but_rejects_changed_pooling(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, sessions in [('original', ['a', 'b']), ('visual', ['a'])]:
                folder = root / name
                folder.mkdir()
                records = []
                for session in sessions:
                    (folder / session).mkdir()
                    (folder / session / 'windows.json').write_text('[{"start":0,"end":20}]')
                    records.append(dict(dataset_id='d', session_id=session, windows=1,
                                        units=8 if name == 'original' else 2, shard=session))
                (folder / 'index.json').write_text(json.dumps(dict(sessions=records)))
            store = SimpleNamespace(path=lambda kind, aid: root / aid)
            verify_window_subset(store, 'original', 'visual')
            with self.assertRaisesRegex(ValueError, 'subset'):
                verify_window_subset(store, 'visual', 'original')
            (root / 'visual/a/windows.json').write_text('[{"start":20,"end":40}]')
            with self.assertRaisesRegex(ValueError, 'Pooling windows differ'):
                verify_window_subset(store, 'original', 'visual')
