"""Behavioral tests for paper step (6), budgets, and independent certificates."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

from p0 import ppt_upper_bound, resolve_trial_visibility
from separability import workflow


class WorkflowTests(unittest.TestCase):
    def test_trial_visibility_is_resolved_before_fitting(self):
        self.assertEqual(resolve_trial_visibility('0.15', 5, 'W'), 0.15)
        self.assertEqual(resolve_trial_visibility(0.15, 5, 'W'), 0.15)
        self.assertEqual(resolve_trial_visibility('ppt', 5, 'W'), ppt_upper_bound(5, 'W'))
        for value in ('other', 'nan', -0.1, 1.01):
            with self.subTest(value=value), self.assertRaises(ValueError):
                resolve_trial_visibility(value, 5, 'W')

    def run_mock_search(self, behavior, **settings):
        attempts = []

        def fit_at(p, *, seed, params):
            index = len(attempts)
            attempts.append(dict(p=p, params=params, seed=seed))
            reached, lower, status = behavior(p, index)
            training = dict(fitting_accuracy_reached=reached, lower=lower, status=status,
                            settings={'residual_goal': 1e-9})
            return 'params_' + str(index), training

        def save_fitted(model, p, params, training, output):
            return params, dict(directory=str(Path(output) / params), training=training,
                                certificate=dict(status=training['status'],
                                                 certified_lower=training['lower']))

        with TemporaryDirectory() as output:
            with patch.object(workflow, 'make_fitter', return_value=fit_at), \
                 patch.object(workflow, '_save_fitted', side_effect=save_fitted):
                result = workflow.search(None, output=output, **settings)
            saved = json.loads((Path(result['directory']) / 'search.json').read_text())
            self.assertEqual(saved['certified_lower'], result['certified_lower'])
        return result, attempts

    def test_failed_fit_retreats_even_when_certificate_is_very_close(self):
        result, attempts = self.run_mock_search(
            lambda p, i: (False, p - 1e-8, 'certified'),
            p_start=.06, max_trials=2, restarts=1, min_step=1e-12)
        self.assertLess(attempts[1]['p'], attempts[0]['p'])
        self.assertFalse(any(row['promotion_eligible'] for row in result['history']))
        self.assertEqual(result['certified_lower'], .06 - 1e-8)
        self.assertIn('params_0', result['best_record'])

    def test_fit_success_and_valid_certificate_promote_despite_correction_gap(self):
        result, attempts = self.run_mock_search(
            lambda p, i: (True, p / 2, 'certified'),
            p_start=.06, max_trials=2, restarts=3, step=.01)
        self.assertAlmostEqual(attempts[1]['p'], .07)
        self.assertEqual(result['attempts'], 2)
        self.assertEqual(attempts[1]['params'], 'params_0')
        self.assertTrue(all(row['promotion_eligible'] for row in result['history']))

    def test_fitting_success_with_failed_verification_does_not_promote(self):
        result, attempts = self.run_mock_search(
            lambda p, i: (True, None, 'verification_failed'),
            p_start=.06, max_trials=3, restarts=1)
        self.assertEqual([row['p'] for row in attempts], [.06, .03, .015])
        self.assertEqual(result['certified_lower'], 0)
        self.assertIsNone(result['best_record'])
        self.assertTrue(all(row['params'] is None for row in attempts))

    def test_consecutive_unresolved_points_retreat_past_initial_step(self):
        result, attempts = self.run_mock_search(
            lambda p, i: (p < .046, p - 1e-8 if p < .046 else .02, 'certified'),
            p_start=.06, step=.01, max_trials=10, restarts=2, max_attempts=14)
        self.assertEqual(attempts[0]['p'], .06)
        self.assertTrue(any(row['p'] < .05 for row in attempts))
        self.assertTrue(any(row['params'] is not None for row in attempts))
        self.assertLessEqual(len(attempts), 14)
        self.assertEqual(result['certified_lower'], max(
            row['certificate']['certified_lower'] for row in result['history']))
        self.assertGreater(result['certified_lower'], .04)
        self.assertLess(result['certified_lower'], .046)

    def test_restarts_and_total_attempt_budget_are_reproducible(self):
        kwargs = dict(p_start=.06, max_trials=100, restarts=2, max_attempts=5, seed=17)
        behavior = lambda p, i: (False, p / 2, 'certified')
        result, attempts = self.run_mock_search(behavior, **kwargs)
        repeat, again = self.run_mock_search(behavior, **kwargs)
        self.assertEqual(attempts, again)
        self.assertEqual(result['attempts'], 5)
        self.assertEqual(result['stop_reason'], 'fit attempt budget')
        self.assertEqual(result['trials_completed'], 3)
        self.assertIsNone(attempts[1]['params'])  # Fresh seed on restart.
        self.assertEqual(attempts[2]['params'], 'params_0')  # Best certificate warm start.
        self.assertEqual(result['certified_lower'], repeat['certified_lower'])

    def test_later_worse_certificate_does_not_replace_best(self):
        result, _ = self.run_mock_search(
            lambda p, i: (True, .02 if i == 0 else .01, 'certified'),
            p_start=.06, max_trials=3, restarts=1)
        self.assertEqual(result['certified_lower'], .02)
        self.assertIn('params_0', result['best_record'])

    def test_endpoints_and_small_failed_steps_respect_remaining_budget(self):
        result, attempts = self.run_mock_search(
            lambda p, i: (True, p, 'certified'),
            p_start=1., max_trials=20, restarts=1)
        self.assertEqual(len(attempts), 1)
        self.assertEqual(result['certified_lower'], 1.)
        self.assertIn('p=1', result['stop_reason'])
        result, attempts = self.run_mock_search(
            lambda p, i: (False, None, 'verification_failed'),
            p_start=0., max_trials=20, restarts=2, max_attempts=6)
        self.assertEqual(len(attempts), 6)
        self.assertEqual(result['stop_reason'], 'fit attempt budget')
        result, attempts = self.run_mock_search(
            lambda p, i: (True, p, 'certified'),
            p_start=0., step=.01, max_trials=2, restarts=1)
        self.assertEqual([row['p'] for row in attempts], [0., .01])

    def test_w10_small_retreat_refines_instead_of_terminating(self):
        result, attempts = self.run_mock_search(
            lambda p, i: (i >= 2, p - 7.7e-7, 'certified'),
            p_start=.001047974556, min_step=1e-6, max_trials=5,
            restarts=1, max_attempts=5, step=.0001)
        self.assertEqual(len(attempts), 5)
        self.assertEqual(attempts[0]['p'], attempts[1]['p'])
        self.assertEqual(attempts[1]['p'], attempts[2]['p'])
        self.assertGreater(attempts[3]['p'], attempts[2]['p'])

    def test_higher_failed_points_remain_available_after_refinement(self):
        def behavior(p, index):
            if index == 0:
                return False, .02, 'certified'  # original higher unresolved point .06
            if index == 1:
                return False, p-1e-8, 'certified'  # .04 needs extra refinement
            return True, p-1e-10, 'certified'
        result, attempts = self.run_mock_search(behavior, p_start=.06,
            min_step=1e-6, max_trials=5, restarts=1)
        self.assertEqual(attempts[1]['p'], attempts[2]['p'])
        self.assertAlmostEqual(attempts[3]['p'], .05)
        self.assertAlmostEqual(attempts[4]['p'], .055)

    def test_malformed_certificate_is_not_accepted(self):
        for certificate in (dict(status='verification_failed', certified_lower=.1),
                            dict(status='certified', certified_lower=float('nan')),
                            dict(status='certified', certified_lower=.2),
                            dict(status='certified', certified_lower=-.1)):
            self.assertIsNone(workflow._certified_lower(certificate, .1))

    def test_fixed_mode_persists_total_time_and_complete_result(self):
        with TemporaryDirectory() as output:
            training = dict(elapsed_seconds=.02, fitting_accuracy_reached=False)
            certificate = dict(status='certified', certified_lower=.01)
            with patch.object(workflow, 'fit', return_value=('params', training)), \
                 patch.object(workflow, 'save_record', side_effect=lambda path, *args: path), \
                 patch.object(workflow, 'certify', return_value=certificate):
                params, result = workflow.fit_and_certify(None, .06, output=output)
            saved = json.loads((Path(result['directory']) / 'run.json').read_text())
            self.assertEqual(params, 'params')
            self.assertEqual(saved['mode'], 'fixed')
            self.assertEqual(saved['certificate'], certificate)
            self.assertGreaterEqual(saved['elapsed_seconds'], 0.)
            self.assertIn('verification_seconds', saved['timing'])
            self.assertTrue((Path(result['directory']) / 'training.json').is_file())
            self.assertTrue((Path(result['directory']) / 'certificate.json').is_file())
