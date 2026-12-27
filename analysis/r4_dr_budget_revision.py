"""Fresh paired R4 timings with the native DR iteration budget restored."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import json
import shutil
import sys
import time
import numpy as np
import r4_restart_revision as previous
from classo_pr60 import prepare as native_prepare, diagnostics, qualified, source_identity
from pipeline import ROOT, OUT, capture, save, verify

DEST = OUT/'r4-dr-budget-revision'
CONFIG = dict(previous.CONFIG, DR_max_iterations=500000,
    revision='fresh timings for all three methods; native DR iteration budget restored',
    trajectory='unchanged certified trajectory copied from r4-restart-validated')


def prepare(method, X, y, penalty, initial, **kwargs):
    if method == 'MM-CD':
        return previous.prepare(method, X, y, penalty, initial, **kwargs)
    return native_prepare(method, X, y, penalty, initial,
        dr_max_iter=CONFIG['DR_max_iterations'], metric=CONFIG['DR_metric'], **kwargs)


def diagnostic():
    X, y, initial, penalty = previous.study.generate(100, 200, 71)
    reference = native_prepare('Path-Alg-eps0', X, y, penalty, initial)()
    target = diagnostics(X, y, *reference, penalty)['objective']
    call = prepare('DR-balanced', X, y, penalty, initial,
                   dr_tol=CONFIG['DR_native_tolerance'])
    start = time.perf_counter()
    beta, sigma = call()
    result = diagnostics(X, y, beta, sigma, penalty)
    save(dict(configuration=CONFIG, solve_seconds=time.perf_counter()-start,
              qualified=bool(qualified(result, target)), diagnostics=result),
         DEST/'previous-failure-diagnostic.json')
    print(json.dumps(json.loads((DEST/'previous-failure-diagnostic.json').read_text())), flush=True)
    if not qualified(result, target):
        raise RuntimeError('Previously failed DR instance misses common accuracy requirements')


def main():
    DEST.mkdir(exist_ok=True)
    diagnostic()
    if '--diagnostic-only' in sys.argv:
        return
    previous.adapter_audit()
    tiny = np.asfortranarray(np.eye(5)); y = np.arange(5.)
    previous.study._solve(tiny, y, .2, 1.345, .5, 1., True, 1e-5, 10, False, 8)
    previous.solve_restart_safe(tiny, y, .2, 1.345, .5, 1., True, 1e-5, 10, False, 8,
        np.zeros(5), CONFIG['CD_check_every'], CONFIG['CD_newton_every'],
        scale_inner_tol=CONFIG['CD_tolerance']*.5,
        boundary_contraction=CONFIG['boundary_contraction'])
    previous.study.DEST, previous.study.CONFIG, previous.study.prepare = DEST, CONFIG, prepare
    previous.study.scaling()
    historical = OUT/'r4-restart-validated'
    manifest = json.loads((historical/'provenance.json').read_text())
    verify(manifest, source_paths=['analysis/r4_restart_revision.py',
        'analysis/revision_r4_pr60.py', 'analysis/classo_pr60.py'])
    for name in ('trajectory.npz', 'trajectory.json', 'adapter-audit.json'):
        shutil.copy2(historical/name, DEST/name)
    save(source_identity(), DEST/'source.json')
    outputs = [p for p in DEST.iterdir() if p.suffix in ('.json', '.npz')
               and p.name != 'provenance.json']
    save(capture(outputs, inputs=[ROOT/'sources/classo-pr60.json', historical/'provenance.json'],
        configuration=CONFIG, seed=CONFIG['seeds']), DEST/'provenance.json')
    print('Completed fresh R4 benchmark with native DR iteration budget.', flush=True)


if __name__ == '__main__':
    main()
