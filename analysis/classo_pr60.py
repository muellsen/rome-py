"""PR60 R4 preparation with unchanged native path and DR update arithmetic."""
import hashlib
import importlib
import inspect
import json
import sys
import tarfile
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from scipy.special import huber
from pipeline import ROOT

REGISTRY = ROOT/'sources/classo-pr60.json'
META = json.loads(REGISTRY.read_text())


def load_source():
    archive = ROOT/'sources/classo-pr60.tar.gz'
    if not archive.exists():
        raise FileNotFoundError('Download '+META['archive_url']+' to '+str(archive))
    if hashlib.sha256(archive.read_bytes()).hexdigest() != META['archive_sha256']:
        raise ValueError('PR60 archive checksum mismatch')
    destination = ROOT/'sources/private/classo-pr60'/META['selected_commit']
    with tarfile.open(archive) as bundle:
        for member in bundle.getmembers():
            parts = Path(member.name).parts[1:]
            if not member.isfile() or not parts or parts[0] != 'classo':
                continue
            if '..' in parts:
                raise ValueError('Unsafe archive path')
            target = destination.joinpath(*parts)
            contents = bundle.extractfile(member).read()
            if target.exists() and target.read_bytes() != contents:
                raise ValueError('Changed extracted PR60 source: '+str(target))
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(contents)
    if 'classo' in sys.modules and Path(sys.modules['classo'].__file__).parent != destination/'classo':
        raise RuntimeError('A different c-lasso is already imported. Run the PR60 study in a fresh process.')
    sys.path.insert(0, str(destination))
    return destination


SOURCE = load_source()
path = importlib.import_module('classo.path_alg')
r4 = importlib.import_module('classo.solve_R4')
r3 = importlib.import_module('classo.solve_R3')
sys.path.insert(0, str(ROOT/'src'))
from concomitant_huber.solver import _solve


def source_identity():
    return dict(commit=META['selected_commit'], archive_sha256=META['archive_sha256'],
                files={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted((SOURCE/'classo').rglob('*.py'))})


def diagnostics(X, y, beta, sigma, penalty):
    if sigma <= 0 or not np.isfinite(sigma):
        return dict(objective=None, coef_residual=None, scale_residual=None)
    r = y-X@beta
    score = np.sign(r)*np.minimum(abs(r)/sigma, 1.345)
    g = -X.T@score/len(y)
    z = beta-g
    prox = np.sign(z)*np.maximum(abs(z)-penalty, 0.)
    return dict(objective=float(np.mean(sigma*huber(1.345, r/sigma))+.5*sigma+penalty*np.sum(abs(beta))),
                coef_residual=float(np.max(abs(beta-prox))),
                scale_residual=float(abs(.5-.5*np.mean(score*score))))


def qualified(d, reference):
    return bool(d['objective'] is not None and
                max(d['coef_residual'], d['scale_residual']) <= 1e-5 and
                abs(d['objective']-reference)/max(1., abs(reference)) <= 1e-8)


@contextmanager
def cached_parameter(parameter):
    original = path.parameters_for_update
    calls = []
    def prepared(matrices, lamin, rho, typ, *args, **kwargs):
        if calls or typ != 'R1' or lamin != 0. or rho != 0.:
            raise RuntimeError('PR60 auxiliary path initialization changed')
        calls.append(True)
        return parameter
    path.parameters_for_update = prepared
    try:
        yield
        if len(calls) != 1:
            raise RuntimeError('Expected one prepared path initialization')
    finally:
        path.parameters_for_update = original


def prepare(method, X, y, penalty, initial, reference=None, dr_tol=1e-7,
            dr_max_iter=5000, metric=1.):
    n, p = X.shape
    if method == 'MM-CD':
        design = np.asfortranarray(X)
        def run():
            fit = _solve(design, y, penalty, 1.345, .5, initial, True, 1e-5, 3000, False, 8)
            if not fit[4]:
                raise RuntimeError('Concomitant CD did not converge')
            return fit[0], fit[1]
        return run
    absolute = 2*n*penalty
    if method.startswith('DR'):
        pb = r4.problem_R4((X, np.empty((0, p)), y), 'DR', 1.345, intercept=False)
        pb.c, pb.N, pb.tol = metric, dr_max_iter, dr_tol
        ratio = absolute/pb.lambdamax
        if not 0 < ratio < 1:
            raise ValueError('Prepared comparison requires a positive non-null penalty')
        pb.compute_param()
        pb.compute_param = lambda: None
        return lambda: r4.Classo_R4(pb, ratio)
    if method != 'Path-Alg-eps0':
        raise ValueError('Unknown method: '+method)
    A = np.sqrt(2)*np.column_stack((X, absolute/(2*1.345)*np.eye(n)))
    yy = np.sqrt(2)*y
    pb = r3.problem_R3((A, np.empty((0, p+n)), yy), 'Path-Alg')
    ratio = absolute/pb.lambdamax
    if not 0 < ratio < 1:
        raise ValueError('Prepared comparison requires a positive non-null penalty')
    # PR60 uses the R1 path internally, with zero Gram correction by default.
    parameter = path.parameters_for_update(pb.matrix, 0., 0., 'R1')
    if parameter.eps_L2 != 0.:
        raise RuntimeError('Auxiliary path changes the objective')
    def run():
        with cached_parameter(parameter):
            beta, sigma = r3.Classo_R3(pb, ratio)
        return beta[:-n], sigma/2
    return run


def trace_dr(X, y, penalty, tol=1e-9, every=10):
    """Untimed native DR trace. Only an observation callback is inserted."""
    pb = r4.problem_R4((X, np.empty((0, X.shape[1])), y), 'DR', 1.345, intercept=False)
    pb.c, pb.N, pb.tol = 1., 5000, tol
    rows = []
    last = [0]
    def observe(beta, sigma, iteration):
        rows.append((iteration, beta.copy(), max(0., float(np.mean(sigma)))))
    source = inspect.getsource(r4.Classo_R4)
    anchor = 's, b = nv_s, nv_b'
    if source.count(anchor) != 1:
        raise RuntimeError('PR60 trace anchor changed')
    source = source.replace(anchor, anchor+'\n            _last[0] = i+1\n            if i % _every == 0:\n                _observe(b, s, i+1)')
    namespace = dict(r4.__dict__, _every=every, _observe=observe, _last=last)
    exec(compile(source, '<pr60-native-observation-only>', 'exec'), namespace)
    beta, sigma = namespace['Classo_R4'](pb, 2*len(y)*penalty/pb.lambdamax)
    if not rows:
        raise RuntimeError('Missing DR trajectory')
    # Last returned iterate may fall between observation intervals.
    if rows[-1][0] != last[0]:
        rows.append((last[0], beta.copy(), float(sigma)))
    return beta, sigma, rows
