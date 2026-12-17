import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, minimize_scalar
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from rome_py import HuberCD, FastHuberCD
from rome_py.path import huber_path
from concomitant_huber.solver import HuberCD as LassoHuberCD
from concomitant_huber.fast_estimator import FastHuberCD as FastLassoHuberCD
from concomitant_huber.elastic_net import _coordinate_en, _boundary_en


class ElasticNetTests(unittest.TestCase):
    def test_coordinate_with_ridge_against_independent_minimum(self):
        rng = np.random.default_rng(61)
        for alpha in (0., .3, .8):
            for _ in range(6):
                u, x = rng.normal(size=(2, 17))
                delta, penalty = .6, .2
                l1, l2 = penalty*alpha, penalty*(1-alpha)
                def fun(b):
                    r = abs(u-x*b)
                    return np.mean(np.where(r <= delta, .5*r*r, delta*r-.5*delta**2))+l1*abs(b)+.5*l2*b*b
                ref = minimize_scalar(fun, method='bounded', bounds=(-20, 20), options={'xatol': 1e-13})
                b = _coordinate_en(u, x, delta, l1, l2)
                self.assertLessEqual(fun(b), ref.fun+1e-10)
        # The optimum lies beyond every breakpoint, where only ridge curvature remains.
        self.assertAlmostEqual(_coordinate_en(np.array([10.]), np.array([1.]), .1, 0., .02), 5.)

    def test_fixed_and_joint_against_independent_convex_minimization(self):
        rng = np.random.default_rng(17)
        X = rng.normal(size=(70, 5))
        y = 1.5+X@np.array([1., -.7, 0., 0., .3])+rng.normal(size=70)
        y[:3] += 5
        for cls in (HuberCD, FastHuberCD):
            for joint in (False, True):
                for alpha in (0., .4):
                    model = cls(alpha=alpha, penalty=.12, initial_scale=1.7,
                                estimate_scale=joint, tol=1e-8, max_iter=5000).fit(X, y)
                    self.assertTrue(model.converged_)
                    def fun(z):
                        sigma = z[-1] if joint else 1.7
                        b = z[1:6]
                        r = abs(y-z[0]-X@b)
                        delta = model.rho*sigma
                        h = np.where(r <= delta, .5*r*r/sigma, model.rho*r-.5*model.rho**2*sigma)
                        return np.mean(h)+.5*sigma+.12*(alpha*np.sum(abs(b))+.5*(1-alpha)*np.dot(b, b))
                    start = np.r_[model.intercept_, model.coef_, model.scale_] if joint else np.r_[model.intercept_, model.coef_]
                    ref = minimize(fun, start, method='Powell', bounds=([(-10, 10)]*6+[(1e-5, 10)] if joint else None),
                                   options={'xtol': 1e-10, 'ftol': 1e-12})
                    self.assertLessEqual(model.objective_, ref.fun+1e-7)
                    self.assertLessEqual(abs(model.objective_-fun(start)), 1e-10)
                    self.assertTrue(np.all(np.diff(model.objective_history_) <= 1e-10))

    def test_default_lasso_dispatch_is_identical(self):
        rng = np.random.default_rng(28)
        X = rng.normal(size=(40, 4)); y = X[:, 0]+rng.normal(size=40)
        for cls, old in [(HuberCD, LassoHuberCD), (FastHuberCD, FastLassoHuberCD)]:
            a, b = cls(alpha=1., penalty=.2).fit(X, y), old(penalty=.2).fit(X, y)
            np.testing.assert_array_equal(a.coef_, b.coef_)
            np.testing.assert_array_equal(a.objective_history_, b.objective_history_)
            self.assertEqual(a.scale_, b.scale_)

    def test_boundary_quadratic_penalty_and_joint_certificate(self):
        for intercept in (False, True):
            X = np.eye(3)
            y = np.array([1., -1., .5])
            model = FastHuberCD(alpha=.3, penalty=.1, initial_scale=1.,
                                fit_intercept=intercept, tol=1e-7, max_iter=2000).fit(X, y)
            self.assertTrue(model.converged_)
            self.assertEqual(model.status_, 'boundary_certified')
            self.assertLessEqual(model.boundary_certificate_['relative_gap'], model.tol)
            np.testing.assert_allclose(model.predict(X), y, atol=1e-6)

    def test_paths_match_independent_fits_and_scale_strategies(self):
        rng = np.random.default_rng(32)
        X = rng.normal(size=(50, 6)); y = X[:, 0]+rng.normal(size=50)
        path = huber_path(X, y, [.4, .3, .2], alpha=.5, tol=1e-8)
        self.assertEqual(path.status, ['converged']*3)
        for i, penalty in enumerate([.4, .3, .2]):
            model = HuberCD(alpha=.5, penalty=penalty, fit_intercept=False, tol=1e-8).fit(X, y)
            np.testing.assert_allclose(model.coef_, path.coefficients[i], atol=1e-6)
        models = [FastHuberCD(alpha=.5, penalty=.2, fit_intercept=False,
                             scale_update=method, tol=1e-8).fit(X, y) for method in ('mm', 'exact', 'prox')]
        for model in models:
            self.assertTrue(model.converged_)
            np.testing.assert_allclose(model.coef_, models[0].coef_, atol=1e-6)

    def test_invalid_alpha(self):
        for cls in (HuberCD, FastHuberCD):
            for alpha in (-.1, 1.1, np.nan, np.inf):
                with self.assertRaises(ValueError):
                    cls(alpha=alpha).fit(np.ones((3, 1)), np.arange(3.))

    def test_boundary_solution_requires_the_joint_scale_ball(self):
        X = np.eye(3); y = np.array([2., -1., 1.])
        certificate = _boundary_en(X, y, .1, .5, 1.345, .01, False, 1e-7, 2000)
        self.assertFalse(certificate['certified'])
        self.assertLessEqual(np.mean(certificate['dual_vector']**2), .02+1e-12)


if __name__ == '__main__':
    unittest.main()
