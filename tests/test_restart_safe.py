"""Analytic restart regression and preservation of historical solver evidence."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from concomitant_huber.restart_safe import solve_restart_safe, _scale_update
from concomitant_huber.optimized import solve_warm
from concomitant_huber.qualified_path import qualified_path
from concomitant_huber.scale_updates import METHODS


class RestartTests(unittest.TestCase):
    def test_interpolating_start_recovers_positive_scale_optimum(self):
        X = np.ones((1, 1)); y = np.ones(1)
        for name, mode in METHODS.items():
            with self.subTest(method=name):
                result = solve_restart_safe(X, y, 2., 1., .25, 1., True,
                    1e-8, 2000, False, 8, np.ones(1), 1, 0,
                    mode, 1e-9, 2000, 1.)
                self.assertTrue(result[4])
                np.testing.assert_allclose(result[0], 0., atol=1e-8)
                self.assertAlmostEqual(result[1], np.sqrt(2), places=6)
                self.assertAlmostEqual(result[3][-1], 1/np.sqrt(2), places=7)
                self.assertTrue(np.all(np.diff(result[3]) <= 1e-10))
                self.assertLessEqual(max(result[5:7]), 1e-8)
                self.assertLessEqual(result[2], 2000)

    def test_sparse_residual_mm_remains_a_finite_mm_step(self):
        # The scale-only minimizer is zero, but MM must not jump to it.
        result = _scale_update(np.array([1., 0.]), 1., 1., .3,
                               METHODS['mm'], 1e-10, 100, 1, 1.)
        self.assertAlmostEqual(result[0], np.sqrt(1/1.2))
        self.assertEqual(result[1], 1)

    def test_historical_kernel_is_still_available(self):
        result = solve_warm(np.ones((1, 1)), np.ones(1), 2., 1., .25,
                            1., True, 1e-8, 30, False, 8, np.ones(1), 1, 0)
        self.assertEqual(result[1], 0.)
        self.assertFalse(result[4])

    def test_true_boundary_still_requires_and_receives_certificate(self):
        data, info = qualified_path(np.eye(6), np.arange(6.), [.01, .001],
                                    rho=1.345, a=.355, max_iter=100)
        self.assertTrue(info['strict_complete'])
        np.testing.assert_array_equal(data['scales'], 0.)
        self.assertLessEqual(info['boundary_lp_calls'], 2)
        self.assertLess(max(data['normalized_gap']), 1e-8)

    def test_contraction_validation(self):
        for value in (0., 1., np.nan):
            with self.assertRaises(ValueError):
                solve_restart_safe(boundary_contraction=value)
