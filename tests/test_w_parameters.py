"""Measured presets must pass only tested settings, with visible overrides."""
import json
from pathlib import Path
import unittest

import run
from w_parameters import recommended_w_config


class WProfileTests(unittest.TestCase):
    def test_profiles_match_recorded_configs_without_result_inputs(self):
        root = Path(run.__file__).parent
        catalog = json.loads((root/'configs/w_recommended.json').read_text(encoding='utf-8'))
        for n in range(3, 11):
            for profile in ('quality', 'economy'):
                stored = catalog['profiles'][str(n)][profile]
                config = recommended_w_config(n, profile)
                self.assertEqual(config, stored['config'])
                self.assertEqual(config['trial'], {'p_test': 'ppt'})
                self.assertEqual(config['fit']['residual_goal'], 1e-9)
                self.assertEqual(config['model']['n'], n)
                # normalize rejects unsupported result/threshold/checkpoint keys.
                run.normalize_config(config)
                config['fit']['phases'][0][1] = 1
                self.assertNotEqual(config, recommended_w_config(n, profile))

    def test_cli_explicit_settings_override_profile(self):
        config, dry = run.parse_config(['--w-profile', 'quality', '--n', '10',
            '--k', '16', '--seed', '77', '--p', '0.15', '--lbfgs-steps', '3', '--dry-run'])
        self.assertTrue(dry)
        self.assertEqual(config['model']['k'], 16)
        self.assertEqual(config['seed'], 77)
        self.assertEqual(config['trial']['p_test'], .15)
        self.assertEqual(config['fit']['lbfgs_steps'], 3)

    def test_profiles_reject_unmeasured_scope(self):
        for n in (True, 2, 11, 5.0):
            with self.assertRaises(ValueError):
                recommended_w_config(n)
        with self.assertRaises(ValueError):
            recommended_w_config(5, 'guaranteed')
        for flags in (['--state', 'GHZ'], ['--structure', 'BSEP']):
            with self.assertRaises(SystemExit):
                run.parse_config(['--w-profile', 'quality', *flags])


if __name__ == '__main__':
    unittest.main()
