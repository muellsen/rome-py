"""Fixed-alpha elastic-net extension, leaving recorded lasso kernels intact.

The joint penalty is lambda*(alpha*|beta|_1+(1-alpha)*|beta|_2**2/2).
At positive scale both coefficient weights are multiplied by sigma. The
intercept is unpenalized. alpha=1 dispatches to the original implementation.
"""
from dataclasses import dataclass, field
import warnings
import numpy as np
from numba import njit
from scipy.optimize import minimize
from .solver import HuberCD as _LassoHuberCD, _objective
from .fast_estimator import FastHuberCD as _FastLassoHuberCD
from .scale_updates import _scale_update, METHODS


@njit
def _coordinate_en(u, x, delta, l1, l2):
    """Exact scalar Huber plus l1*abs(b)+l2*b*b/2 kink sweep."""
    n = len(u)
    gradient = 0.
    for i in range(n):
        gradient -= x[i]*np.sign(u[i])*min(abs(u[i]), delta)/n
    if abs(gradient) <= l1:
        return 0.
    direction = 1. if gradient < 0 else -1.
    derivative = direction*gradient+l1
    slope = l2
    knots = np.empty(2*n)
    jumps = np.empty(2*n)
    count = 0
    for i in range(n):
        if x[i] == 0:
            continue
        center = u[i]/(direction*x[i])
        width = delta/abs(x[i])
        left, right = center-width, center+width
        weight = x[i]*x[i]/n
        if left <= 0 < right:
            slope += weight
        if left > 0:
            knots[count], jumps[count] = left, weight
            count += 1
        if right > 0:
            knots[count], jumps[count] = right, -weight
            count += 1
    current = 0.
    for k in np.argsort(knots[:count]):
        gap = knots[k]-current
        if slope > 0 and derivative+slope*gap >= 0:
            return direction*(current-derivative/slope)
        derivative += slope*gap
        current = knots[k]
        slope += jumps[k]
    # Ridge curvature persists beyond the final Huber breakpoint.
    if l2 > 0 and derivative < 0:
        return direction*(current-derivative/l2)
    return direction*current


@njit
def _value(r, b, sigma, rho, a, l1, l2, intercept):
    value = _objective(r, b, sigma, rho, a, l1, intercept)
    for j in range(int(intercept), len(b)):
        value += .5*l2*b[j]*b[j]
    return value


@njit
def _kkt(X, r, b, sigma, rho, a, l1, l2, intercept):
    if sigma <= 0:
        return np.inf, np.inf
    score = np.sign(r)*np.minimum(np.abs(r)/sigma, rho)
    gradient = -X.T@score/len(r)
    violation = 0.
    for j in range(len(b)):
        if intercept and j == 0:
            v = abs(gradient[j])
        else:
            g = gradient[j]+l2*b[j]
            v = abs(g+l1*np.sign(b[j])) if b[j] != 0 else max(abs(g)-l1, 0.)
        violation = max(violation, v)
    return violation, abs(a-.5*np.mean(score*score))


@njit
def _solve_en(X, y, l1, l2, rho, a, sigma, estimate_scale, tol,
              max_iter, intercept, mm_steps, b_start, scale_method,
              inner_tol, inner_max_iter, gamma):
    b = b_start.copy()
    r = y-X@b
    history = np.empty(max_iter+1)
    history[0] = _value(r, b, sigma, rho, a, l1, l2, intercept)
    cb, cs = np.inf, np.inf
    inner_used, inexact = 0, 0
    for iteration in range(max_iter):
        if estimate_scale:
            sigma, used, _, _, exact = _scale_update(
                r, sigma, rho, a, scale_method, inner_tol, inner_max_iter, mm_steps, gamma)
            inner_used += used
            inexact += int(not exact)
        if sigma == 0:
            history[iteration+1] = _value(r, b, sigma, rho, a, l1, l2, intercept)
            return b, sigma, iteration+1, history[:iteration+2], False, cb, cs, inner_used, inexact
        for j in range(X.shape[1]):
            u = r+X[:, j]*b[j]
            one = 0. if intercept and j == 0 else sigma*l1
            two = 0. if intercept and j == 0 else sigma*l2
            new = _coordinate_en(u, X[:, j], rho*sigma, one, two)
            r -= X[:, j]*(new-b[j])
            b[j] = new
        history[iteration+1] = _value(r, b, sigma, rho, a, l1, l2, intercept)
        cb, cs = _kkt(X, r, b, sigma, rho, a, l1, l2, intercept)
        if cb <= tol and (not estimate_scale or cs <= tol):
            return b, sigma, iteration+1, history[:iteration+2], True, cb, cs, inner_used, inexact
    return b, sigma, max_iter, history, False, cb, cs, inner_used, inexact


def _boundary_en(X, y, l1, l2, rho, a, intercept, tol, max_iter):
    """Boundary LAD elastic-net dual, then a full perspective dual certificate.

    g*(z)=sum((|z|-l1)_+**2)/(2*l2). The scale dual ball is required
    for the joint certificate, not for the boundary-only optimization.
    """
    n = len(y)
    features = X[:, int(intercept):]

    def dual(v):
        z = features.T@v/n
        b = np.sign(z)*np.maximum(abs(z)-l1, 0.)/l2
        return .5*l2*np.dot(b, b)-y@v/n, (features@b-y)/n

    options = dict(maxiter=max_iter, ftol=min(tol*tol, 1e-12))
    if intercept:
        constraints = {'type': 'eq', 'fun': lambda v: v.sum(),
                       'jac': lambda v: np.ones(n)}
        result = minimize(dual, np.zeros(n), jac=True, method='SLSQP',
                          bounds=[(-rho, rho)]*n, constraints=constraints, options=options)
    else:
        result = minimize(dual, np.zeros(n), jac=True, method='L-BFGS-B',
                          bounds=[(-rho, rho)]*n, options={**options, 'gtol': min(tol*.1, 1e-10)})
    v = result.x.copy()
    z = features.T@v/n
    slopes = np.sign(z)*np.maximum(abs(z)-l1, 0.)/l2
    b = np.r_[np.median(y-features@slopes), slopes] if intercept else slopes
    if intercept:
        v -= v.mean()
    v *= min(1., rho/max(np.max(abs(v)), rho),
             np.sqrt(2*n*a)/max(np.linalg.norm(v), np.sqrt(2*n*a)))
    z = features.T@v/n
    primal = float(_value(y-X@b, b, 0., rho, a, l1, l2, intercept))
    lower = float(y@v/n-np.sum(np.maximum(abs(z)-l1, 0.)**2)/(2*l2))
    gap = abs(primal-lower)/max(1., abs(primal))
    gradient = l2*slopes-z
    residual = np.where(slopes != 0, np.abs(gradient+l1*np.sign(slopes)),
                        np.maximum(np.abs(gradient)-l1, 0.))
    cb = float(np.max(residual, initial=0.))
    if intercept:
        cb = max(cb, abs(float(v.mean())))
    cs = max(0., .5*float(np.mean(v*v))-a)
    return dict(coefficients=b, objective=primal, dual=lower, dual_vector=v,
                relative_gap=gap, certified=bool(gap <= tol),
                coefficient_kkt=cb, scale_kkt=cs,
                status='boundary_certified' if gap <= tol else 'boundary_gap_failed',
                optimizer_success=bool(result.success))


def _fit_elastic(model, X, y, beta_start=None):
    X, y = np.asarray(X, float), np.asarray(y, float)
    if (X.ndim != 2 or y.ndim != 1 or X.shape[0] != len(y) or not len(y)
            or not np.isfinite(X).all() or not np.isfinite(y).all()):
        raise ValueError('Expected finite X with shape (n,p) and y with shape (n,)')
    if (not all(np.isfinite(v) for v in (model.penalty, model.rho, model.scale_penalty, model.tol))
            or model.penalty < 0 or min(model.rho, model.scale_penalty, model.tol) <= 0):
        raise ValueError('Nonnegative penalty and positive finite constants required')
    for name in ('max_iter', 'scale_mm_steps'):
        if not isinstance(getattr(model, name), (int, np.integer)) or getattr(model, name) < 1:
            raise ValueError('Positive integer required: '+name)
    method = getattr(model, 'scale_update', 'mm')
    if method not in METHODS:
        raise ValueError('scale_update must be mm, exact or prox')
    inner_tol = getattr(model, 'scale_inner_tol', None)
    inner_tol = model.tol*.5 if inner_tol is None else inner_tol
    inner_max = getattr(model, 'scale_max_iter', model.max_iter)
    gamma = getattr(model, 'prox_gamma', 1.)
    if not all(np.isfinite(v) and v > 0 for v in (inner_tol, gamma)):
        raise ValueError('Positive finite scale inner tolerance and gamma required')
    if not isinstance(inner_max, (int, np.integer)) or inner_max < 1:
        raise ValueError('Positive integer scale_max_iter required')
    for name, minimum in [('check_every', 1), ('newton_every', 0)]:
        value = getattr(model, name, minimum)
        if not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError('Invalid iteration/check budget: '+name)
    sigma = model.initial_scale
    if sigma is None:
        sigma = max(float(np.median(abs(y-np.median(y)))/.67448975),
                    float(y.std())*1e-3, np.finfo(float).eps)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError('Positive finite initial_scale required')
    D = np.asfortranarray(np.column_stack([np.ones(len(y)), X]) if model.fit_intercept else X)
    l1, l2 = model.penalty*model.alpha, model.penalty*(1-model.alpha)
    start = np.zeros(D.shape[1]) if beta_start is None else beta_start
    result = _solve_en(D, y, l1, l2, model.rho, model.scale_penalty, sigma,
                       model.estimate_scale, model.tol, model.max_iter, model.fit_intercept,
                       model.scale_mm_steps, start, METHODS[method], inner_tol, inner_max, gamma)
    b, sigma, iterations, history, ok, cb, cs, inner_used, inexact = result
    model.boundary_certificate_ = None
    if not ok and model.estimate_scale and getattr(model, 'certify_boundary', True):
        certificate = _boundary_en(D, y, l1, l2, model.rho, model.scale_penalty,
                                   model.fit_intercept, model.tol, model.max_iter)
        if sigma == 0 and history[-1] < certificate['objective']:
            # The coordinate iterate can be a more accurate boundary primal.
            # We pair it with the same feasible dual rather than increasing F.
            certificate['coefficients'] = b.copy()
            certificate['objective'] = float(history[-1])
            certificate['relative_gap'] = abs(history[-1]-certificate['dual'])/max(1., abs(history[-1]))
            z = D.T@certificate['dual_vector']/len(y)
            gradient = l2*b-z
            violations = np.where(b != 0, np.abs(gradient+l1*np.sign(b)),
                                  np.maximum(np.abs(gradient)-l1, 0.))
            if model.fit_intercept:
                violations[0] = abs(z[0])
            certificate['coefficient_kkt'] = float(np.max(violations, initial=0.))
            certificate['certified'] = bool(certificate['relative_gap'] <= model.tol)
            certificate['status'] = 'boundary_certified' if certificate['certified'] else 'boundary_gap_failed'
        model.boundary_certificate_ = certificate
        if certificate['objective'] <= history[-1]:
            b, sigma, ok = certificate['coefficients'], 0., certificate['certified']
            history = np.r_[history, certificate['objective']]
            cb, cs = certificate['coefficient_kkt'], certificate['scale_kkt']
    model.n_features_in_ = X.shape[1]
    model.intercept_ = float(b[0]) if model.fit_intercept else 0.
    model.coef_ = b[int(model.fit_intercept):].copy()
    model.scale_, model.n_iter_, model.n_sweeps_ = sigma, iterations, iterations
    model.objective_history_, model.objective_ = history, float(history[-1])
    model.converged_, model.coef_kkt_, model.scale_kkt_ = bool(ok), cb, cs
    model.scale_inner_iterations_, model.inexact_scale_updates_ = inner_used, inexact
    model.status_ = ('boundary_certified' if sigma == 0 else 'converged') if ok else (
        'boundary_uncertified' if sigma == 0 else 'max_iter')
    # Full cyclic sweeps are used here. Recorded lasso acceleration stays unchanged.
    model.polishing_used_ = False
    if not ok:
        warnings.warn('Elastic-net fit ended without an optimality certificate', RuntimeWarning)
    return model


def _validate_alpha(alpha):
    try:
        valid = np.isscalar(alpha) and np.isfinite(alpha) and 0 <= alpha <= 1
    except (TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError('alpha must be finite and lie in [0,1]')


@dataclass
class HuberCD(_LassoHuberCD):
    """Huber CD with fixed elastic-net alpha in [0,1], defaulting to lasso.

    Joint objective: mean perspective Huber + a*sigma + penalty*R_alpha(beta).
    The fixed-scale objective differs from ordinary Huber by division by
    sigma, so its ordinary-Huber elastic-net weight is sigma*penalty.
    """
    alpha: float = field(default=1., kw_only=True)

    def fit(self, X, y):
        _validate_alpha(self.alpha)
        if self.alpha == 1 or self.penalty == 0:
            return super().fit(X, y)
        return _fit_elastic(self, X, y)


@dataclass
class FastHuberCD(_FastLassoHuberCD):
    """Lasso uses recorded shortcuts. alpha<1 uses exact full cyclic EN sweeps.

    For alpha<1 all coefficients and KKT conditions are visited each sweep,
    with no working-set or support Newton acceleration. Scale strategies,
    tolerances and iteration limits retain their stated meanings.
    """
    alpha: float = field(default=1., kw_only=True)

    def fit(self, X, y):
        _validate_alpha(self.alpha)
        if self.alpha == 1 or self.penalty == 0:
            return super().fit(X, y)
        return _fit_elastic(self, X, y)
