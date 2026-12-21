"""Observation must preserve production iterates, including optional polishing."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from concomitant_huber import FastHuberCD
from concomitant_huber.restart_diagnostics import fit_trace


class RestartTraceTests(unittest.TestCase):
    def test_recorded_states_match_production_fit(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(30, 5)); y = 2*X[:, 0]+rng.normal(size=30)
        for newton in (0, 5):
            model = FastHuberCD(penalty=.15, initial_scale=1., tol=1e-8,
                                fit_intercept=True, newton_every=newton)
            trace = fit_trace(model, X, y)
            self.assertEqual(len(trace['sigma']), model.n_iter_+1)
            np.testing.assert_allclose(trace['beta'][-1], np.r_[model.intercept_, model.coef_])
            self.assertTrue(np.all(np.diff(trace['objective']) <= 1e-10))
            self.assertTrue(np.all(trace['sigma'] > 0))
