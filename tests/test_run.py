"""Shared entry must preserve settings and avoid a duplicate starting-point fit."""
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run


class EntryTests(unittest.TestCase):
    def test_cli_and_notebook_resolve_the_same_full_settings(self):
        config = run.normalize_config(dict(
            mode='fixed', model=dict(n=3, state='W', structure='FIXED', cut=[[0, 2], [1]]),
            trial=dict(p_test='0.15'), fit=dict(phases=[[0.02, 3], [0.004, 7]],
                                              residual_goal=1e-8)))
        with TemporaryDirectory() as directory:
            path = Path(directory)/'config.json'
            path.write_text(json.dumps(config), encoding='utf-8')
            parsed, dry = run.parse_config(['--config', str(path)])
        self.assertFalse(dry)
        self.assertEqual(parsed, config)
        prepared = run.prepare_experiment(parsed)
        self.assertEqual(prepared['p_test'], 0.15)
        self.assertEqual(prepared['model'].spec['partitions'], [[[0, 2], [1]]])
        flags, _ = run.parse_config(['--mode', 'fixed', '--state', 'W', '--n', '3',
            '--structure', 'FIXED', '--cut', '[[0,2],[1]]', '--p', '0.15',
            '--adam-phases', '[[0.02,3],[0.004,7]]', '--residual-goal', '1e-8'])
        self.assertEqual(run.prepare_experiment(flags)['model'].spec,
                         prepared['model'].spec)
        self.assertEqual(flags['fit'], config['fit'])

    def test_search_has_no_separate_initial_fixed_fit(self):
        with TemporaryDirectory() as directory:
            config = dict(output=directory, model=dict(n=2, state='W', k=2))
            first = dict(training={'fitting_accuracy_reached': False},
                         certificate={'status': 'certified', 'certified_lower': 0.01})
            search_result = dict(history=[first], certified_lower=0.01,
                                 best_record='saved.npz', elapsed_seconds=0.1)
            with patch.object(run, 'search', return_value=search_result) as search, \
                 patch.object(run, 'fit_and_certify') as fixed:
                result = run.run_experiment(config, verbose=False)
            search.assert_called_once()
            fixed.assert_not_called()
            self.assertEqual(result['first_attempt'], first)
            self.assertEqual(result['certified_lower'], 0.01)
            saved = json.loads((Path(result['directory'])/'experiment.json').read_text())
            self.assertEqual(saved['status'], 'completed')
            self.assertIn('run.py', saved['source_sha256'])

    def test_config_changes_require_repreparation(self):
        config = dict(model=dict(n=2, state='GHZ', k=2))
        prepared = run.prepare_experiment(config)
        config['trial'] = {'p_test': 0.15}
        with self.assertRaisesRegex(ValueError, 'Configuration changed'):
            run.run_experiment(config, prepared=prepared, verbose=False)
        with self.assertRaisesRegex(ValueError, 'Unknown fit'):
            run.normalize_config({'fit': {'residuel_goal': 1e-9}})

    def test_notebook_runs_its_shared_path_once_without_dense_diagnostics(self):
        notebook = json.loads((Path(run.__file__).parent/'00_开始.ipynb').read_text(encoding='utf-8'))
        scope = {}
        with TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            # Execute the user's actual cells, with a tiny independent smoke config.
            for index, cell in enumerate(notebook['cells']):
                if cell['cell_type'] != 'code':
                    continue
                source = ''.join(cell['source'])
                self.assertNotIn('N <= 6', source)
                exec(compile(source, f'notebook_cell_{index}', 'exec'), scope)
                if index == 2:
                    scope['CONFIG'] = dict(mode='fixed', output=directory,
                        model=dict(n=2, state='W', k=2), trial=dict(p_test='0.15'),
                        fit=dict(phases=[[0.03, 2]], lbfgs_steps=0, chunk_size=2))
            self.assertEqual(scope['result']['p_test'], 0.15)
            self.assertEqual(scope['result']['first_attempt']['certificate']['status'], 'certified')
            self.assertEqual(len(list(Path(directory).rglob('ensemble.npz'))), 1)
            self.assertNotIn('preview', scope)


if __name__ == '__main__':
    unittest.main()
