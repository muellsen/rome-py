"""Application paths must agree with independent fits and certify boundaries."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from concomitant_huber.restart_path import standardized_path
from concomitant_huber import FastHuberCD


class RestartPathTests(unittest.TestCase):
    def test_intercept_path_matches_cold_fits(self):
        rng=np.random.default_rng(42)
        X=rng.normal(size=(40,4));y=2+X[:,0]+rng.normal(size=40)
        for joint in (False,True):
            result=standardized_path(X,y,[.3,.1],estimate_scale=joint,tol=1e-8)
            self.assertEqual(result['status'],['converged','converged'])
            for k,penalty in enumerate([.3,.1]):
                fit=FastHuberCD(penalty=penalty,fit_intercept=True,estimate_scale=joint,
                    rho=1.345,scale_penalty=.355082274,initial_scale=1.,tol=1e-8).fit(X,y)
                np.testing.assert_allclose(result['coefficients'][k],np.r_[fit.intercept_,fit.coef_],atol=1e-6)
                self.assertAlmostEqual(result['scales'][k],fit.scale_,places=6)

    def test_interpolating_boundary_has_joint_certificate(self):
        result=standardized_path(np.eye(8),np.arange(8.),[.001,.0001],max_iter=100)
        self.assertEqual(result['status'],['converged','converged'])
        self.assertTrue(result['boundary'].all())
        np.testing.assert_array_equal(result['scales'],0.)
        self.assertLessEqual(max(result['normalized_gap']),1e-6)
