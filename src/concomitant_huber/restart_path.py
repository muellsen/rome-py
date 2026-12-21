"""Intercept paths with coefficient-first joint fits and certified LAD boundaries."""
import numpy as np
from .optimized import solve_warm
from .restart_safe import solve_restart_safe
from .qualified_path import accuracy
from .boundary import boundary_solution


def standardized_path(X, y, penalties, *, rho=1.345, a=.355082274,
                      estimate_scale=True, initial_scale=1., tol=1e-6,
                      max_iter=4000, backend='polished', check_every=5,
                      newton_every=5, scale_mm_steps=8, boundary_contraction=.5):
    """Use the recorded KKT eligibility rule and retain independent dual gaps.

    Positive-scale returns require coefficient and scale residuals at most tol.
    Zero-scale returns require a full perspective dual certificate. No failed
    point truncates the path. Fixed scale retains the original compiled kernel.
    """
    X, y, penalties = np.asarray(X, float), np.asarray(y, float), np.asarray(penalties, float)
    if (X.ndim != 2 or y.shape != (len(X),) or not len(y)
            or not np.isfinite(X).all() or not np.isfinite(y).all()
            or penalties.ndim != 1 or not len(penalties)
            or not np.isfinite(penalties).all() or np.any(penalties <= 0)
            or np.any(np.diff(penalties) > 0)):
        raise ValueError('Finite data and a descending positive penalty path required')
    if (not all(np.isfinite(v) and v > 0 for v in (rho,a,initial_scale,tol))
            or not 0 < boundary_contraction < 1):
        raise ValueError('Positive finite constants and contraction in (0,1) required')
    for value, minimum in ((max_iter,1),(check_every,1),(newton_every,0),(scale_mm_steps,1)):
        if not isinstance(value,(int,np.integer)) or value < minimum:
            raise ValueError('Invalid iteration budget')
    if backend != 'polished':
        raise ValueError('This path implements the corrected polished backend')
    design = np.asfortranarray(np.column_stack([np.ones(len(y)), X]))
    beta = np.zeros(design.shape[1]); sigma = float(initial_scale)
    L = len(penalties)
    coefficients = np.empty((L,len(beta))); scales = np.empty(L)
    kkt = np.empty((L,2)); gap = np.empty(L); objective = np.empty(L)
    iterations = np.zeros(L,int); boundary = np.zeros(L,bool)
    boundary_gaps = np.full(L,np.nan); statuses = []
    for k, penalty in enumerate(penalties):
        cert = None; ok = False
        if estimate_scale and sigma == 0:
            cert = boundary_solution(design,y,penalty,rho=rho,a=a,intercept=True,tol=tol)
        if cert is None or not cert['certified']:
            seed = sigma if estimate_scale and sigma > 0 else initial_scale
            args = (design,y,penalty,rho,a,seed,estimate_scale,tol,max_iter,True,
                    scale_mm_steps,beta,check_every,newton_every)
            if estimate_scale:
                result = solve_restart_safe(*args,scale_inner_tol=tol*.5,
                                             boundary_contraction=boundary_contraction)
            else:
                result = solve_warm(*args)
            beta,sigma = result[:2]; iterations[k] = result[2]
            q = accuracy(design,y,beta,sigma,penalty,rho=rho,a=a,
                         estimate_scale=estimate_scale,intercept=True)
            ok = bool(result[4] and q['coefficient_kkt'] <= tol and
                      (not estimate_scale or q['scale_kkt'] <= tol))
            if not ok and estimate_scale and cert is None:
                cert = boundary_solution(design,y,penalty,rho=rho,a=a,intercept=True,tol=tol)
        if cert is not None and cert['certified']:
            beta,sigma,ok = cert['coefficients'],0.,True
            boundary[k] = True; boundary_gaps[k] = cert['relative_gap']
            q = dict(coefficient_kkt=cert['coefficient_kkt'],scale_kkt=cert['scale_kkt'],
                     normalized_gap=cert['relative_gap'],objective=cert['objective'])
        coefficients[k],scales[k] = beta,sigma
        kkt[k] = q['coefficient_kkt'],q['scale_kkt']
        gap[k],objective[k] = q['normalized_gap'],q['objective']
        statuses.append('converged' if ok else ('boundary_uncertified' if sigma==0 else 'max_iter'))
    return dict(coefficients=coefficients,scales=scales,status=statuses,kkt=kkt,
                boundary=boundary,boundary_gaps=boundary_gaps,iterations=iterations,
                normalized_gap=gap,objective=objective)
