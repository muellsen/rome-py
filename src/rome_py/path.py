"""Regularization paths using the recorded ROME implementation."""
import numpy as np
from concomitant_huber.path import PathResult, huber_path as _lasso_path
from concomitant_huber.elastic_net import HuberCD, _fit_elastic, _validate_alpha


def huber_path(X, y, penalties, *, alpha=1., rho=1.345, scale_penalty=.5,
               initial_scale=1., estimate_scale=True, tol=1e-7,
               max_iter=3000, scale_mm_steps=8):
    """Warm path with fixed alpha. alpha=1 retains the recorded lasso path.

    Penalties multiply R_alpha in the averaged perspective objective. There
    is no intercept or preprocessing. Failed fits stop the path explicitly.
    """
    _validate_alpha(alpha)
    if alpha == 1:
        return _lasso_path(X, y, penalties, rho=rho, scale_penalty=scale_penalty,
                           initial_scale=initial_scale, estimate_scale=estimate_scale,
                           tol=tol, max_iter=max_iter, scale_mm_steps=scale_mm_steps)
    X, y, penalties = np.asarray(X, float), np.asarray(y, float), np.asarray(penalties, float)
    if (penalties.ndim != 1 or not len(penalties) or not np.isfinite(penalties).all()
            or np.any(penalties < 0) or np.any(np.diff(penalties) > 0)):
        raise ValueError('Penalties must be finite, nonnegative and descending')
    if X.ndim != 2:
        raise ValueError('Expected a matrix')
    L, p = len(penalties), X.shape[1]
    coefficients = np.full((L, p), np.nan)
    scales, objectives, cb, cs = [np.full(L, np.nan) for _ in range(4)]
    iterations = np.zeros(L, int)
    status = ['not_attempted']*L
    b, sigma = None, initial_scale
    for k, penalty in enumerate(penalties):
        model = HuberCD(penalty=penalty, alpha=alpha, rho=rho, scale_penalty=scale_penalty,
                        initial_scale=sigma if sigma > 0 else initial_scale,
                        estimate_scale=estimate_scale, fit_intercept=False,
                        tol=tol, max_iter=max_iter, scale_mm_steps=scale_mm_steps)
        if penalty == 0:
            model.fit(X, y)
        else:
            _fit_elastic(model, X, y, b)
        b, sigma = model.coef_.copy(), model.scale_
        coefficients[k], scales[k] = b, sigma
        objectives[k], iterations[k] = model.objective_, model.n_iter_
        cb[k], cs[k], status[k] = model.coef_kkt_, model.scale_kkt_, model.status_
        if not model.converged_:
            break
    return PathResult(coefficients, scales, iterations, status, cb, cs, objectives)

__all__ = ["PathResult", "huber_path"]
