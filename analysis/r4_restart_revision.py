"""Versioned PR60 R4 comparison using the coefficient-first CD solver."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import json
import time
import numpy as np
import revision_r4_pr60 as study
from classo_pr60 import prepare as native_prepare, diagnostics, qualified, r4, source_identity, trace_dr
from pipeline import ROOT, OUT, capture, save
from concomitant_huber.restart_safe import solve_restart_safe, _kernel
from concomitant_huber.restart_diagnostics import fit_trace
from concomitant_huber import FastHuberCD

DEST = OUT / 'r4-restart-validated'
CONFIG = dict(study.CONFIG, DR_native_tolerance=1e-9,
    CD_backend='coefficient-first compiled MM/CD', CD_tolerance=1e-5,
    CD_max_sweeps=3000, CD_scale_steps=8, CD_check_every=1, CD_newton_every=0,
    trajectory_tolerance=1e-8, trajectory_max_sweeps=10000,
    boundary_contraction=.5,
    warmup='exact timed signature; prepared calls reject new Numba signatures')


def adapter_audit():
    records = []
    for seed in (9, 51):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(25, 6)); y = 2*X[:, 0]+rng.normal(size=25)
        for name, method in [('Path-Alg-eps0', 'Path-Alg'), ('DR-balanced', 'DR')]:
            pb = r4.problem_R4((X, np.empty((0, 6)), y), method, 1.345, intercept=False)
            pb.c, pb.N, pb.tol = 1., 5000, 1e-7
            expected = r4.Classo_R4(pb, 2*len(y)*.2/pb.lambdamax)
            actual = native_prepare(name, X, y, .2, 1., dr_tol=1e-7)()
            np.testing.assert_allclose(actual[0], expected[0], atol=1e-11, rtol=1e-11)
            np.testing.assert_allclose(actual[1], expected[1], atol=1e-11, rtol=1e-11)
            target = diagnostics(X, y, *expected, .2)['objective']
            d = diagnostics(X, y, *actual, .2)
            if not qualified(d, target):
                raise AssertionError('Prepared PR60 call fails common accuracy gate')
            records.append(dict(seed=seed, method=method, **d))
    traced = trace_dr(X, y, .2, tol=1e-7)
    np.testing.assert_allclose(traced[0], expected[0], atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(traced[1], expected[1], atol=1e-11, rtol=1e-11)
    save(dict(source=source_identity(), checks=records, trace_matches_native=True),
         DEST/'adapter-audit.json')


def prepare(method, X, y, penalty, initial, **kwargs):
    if method != 'MM-CD':
        return native_prepare(method, X, y, penalty, initial, **kwargs)
    design = np.asfortranarray(X)
    def run():
        signatures = tuple(_kernel.signatures)
        result = solve_restart_safe(design, y, penalty, CONFIG['rho'], CONFIG['a'],
            initial, True, CONFIG['CD_tolerance'], CONFIG['CD_max_sweeps'], False,
            CONFIG['CD_scale_steps'], np.zeros(design.shape[1]),
            CONFIG['CD_check_every'], CONFIG['CD_newton_every'],
            scale_inner_tol=CONFIG['CD_tolerance']*.5,
            boundary_contraction=CONFIG['boundary_contraction'])
        if tuple(_kernel.signatures) != signatures:
            raise RuntimeError('Compilation occurred during a prepared CD call')
        if not result[4]:
            raise RuntimeError('Corrected Concomitant CD did not meet its tolerance')
        return result[0], result[1]
    return run


def trajectory():
    X, y, initial, lam = study.generate(80, 40, 91)
    b, sigma = native_prepare('Path-Alg-eps0', X, y, lam, initial)()
    target = diagnostics(X, y, b, sigma, lam)
    if not qualified(target, target['objective']):
        raise RuntimeError('Path reference is not stationary')
    model = FastHuberCD(penalty=lam, initial_scale=initial, fit_intercept=False,
        rho=CONFIG['rho'], scale_penalty=CONFIG['a'],
        tol=CONFIG['trajectory_tolerance'], max_iter=CONFIG['trajectory_max_sweeps'],
        check_every=CONFIG['CD_check_every'], newton_every=CONFIG['CD_newton_every'])
    cd = fit_trace(model, X, y)
    db, ds, dr_rows = trace_dr(X, y, lam, tol=CONFIG['DR_native_tolerance'])
    # Verify that observation leaves the native returned solution unchanged.
    nb, ns = native_prepare('DR-balanced', X, y, lam, initial,
                            dr_tol=CONFIG['DR_native_tolerance'])()
    np.testing.assert_allclose(db, nb, atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(ds, ns, atol=1e-11, rtol=1e-11)
    arrays = dict(X=X, y=y, penalty=np.array(lam), path_beta=b, path_sigma=np.array(sigma),
        cd_beta=cd['beta'], cd_sigma=cd['sigma'], cd_objective=cd['objective'],
        dr_beta=np.array([r[1] for r in dr_rows]), dr_sigma=np.array([r[2] for r in dr_rows]),
        dr_iteration=np.array([r[0] for r in dr_rows]))
    np.savez_compressed(DEST/'trajectory.npz', **arrays)
    dcd = diagnostics(X, y, model.coef_, model.scale_, lam)
    ddr = diagnostics(X, y, db, ds, lam)
    if not qualified(dcd, target['objective']):
        raise RuntimeError('CD trajectory failed the common accuracy gate')
    save(dict(n=80, p=40, seed=91, penalty=lam, path=target, path_scale=float(sigma),
        cd=dcd, dr=ddr, dr_status='qualified' if qualified(ddr, target['objective']) else 'outside_common_tolerance',
        cd_beta_max_difference=float(max(abs(model.coef_-b))),
        dr_beta_max_difference=float(max(abs(db-b))),
        cd_scale_difference=float(abs(model.scale_-sigma)), dr_scale_difference=float(abs(ds-sigma))),
        DEST/'trajectory.json')


def main():
    DEST.mkdir(exist_ok=True)
    save(source_identity(), DEST/'source.json')
    adapter_audit()
    # Warm both the independent reference and timed CD before scaling.
    tiny = np.asfortranarray(np.eye(5)); y = np.arange(5.)
    study._solve(tiny, y, .2, 1.345, .5, 1., True, 1e-5, 10, False, 8)
    solve_restart_safe(tiny, y, .2, 1.345, .5, 1., True, 1e-5, 10, False, 8,
                       np.zeros(5), CONFIG['CD_check_every'], CONFIG['CD_newton_every'],
                       scale_inner_tol=CONFIG['CD_tolerance']*.5,
                       boundary_contraction=CONFIG['boundary_contraction'])
    study.DEST, study.CONFIG, study.prepare = DEST, CONFIG, prepare
    rows = study.scaling()
    trajectory()
    outputs = [DEST/n for n in ('source.json', 'adapter-audit.json', 'scaling-data.npz',
                               'scaling.json', 'trajectory.npz', 'trajectory.json')]
    outputs.extend(DEST.glob('*-*-*.json')); outputs.extend(DEST.glob('*-*-*.npz'))
    save(capture(outputs, inputs=[ROOT/'sources/classo-pr60.json'],
                 configuration=CONFIG, seed=CONFIG['seeds']), DEST/'provenance.json')
    print('Completed R4 scaling and corrected-kernel trajectory', flush=True)


if __name__ == '__main__':
    main()
