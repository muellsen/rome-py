"""Untimed state recording for the coefficient-first production kernel."""
import ast
import inspect
import textwrap
import numpy as np
from . import restart_safe
from .scale_updates import METHODS


def _record(tree):
    function = tree.body[0]

    class Recorder(ast.NodeTransformer):
        def visit_Assign(self, node):
            target = node.targets[0]
            if (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                    and target.value.id == 'history'):
                index = ast.unparse(target.slice)
                return [node, *ast.parse(
                    f'beta_trace[{index}, :] = beta\nsigma_trace[{index}] = sigma').body]
            return node

        def visit_Return(self, node):
            count = ast.unparse(node.value.elts[2])
            node.value.elts.extend(ast.parse(
                f'(beta_trace[:({count})+1].copy(), sigma_trace[:({count})+1].copy())',
                mode='eval').body.elts)
            return node

    Recorder().visit(function)
    function.body[0:0] = ast.parse(
        'beta_trace = np.empty((max_iter+1, X.shape[1]))\n'
        'sigma_trace = np.empty(max_iter+1)').body
    return tree


def _build_trace():
    # Add recording after all production transformations, before compilation.
    tree = ast.parse(textwrap.dedent(inspect.getsource(restart_safe._build_kernel)))
    function = tree.body[0]
    function.name = '_traced_factory'
    position = next(i for i, node in enumerate(function.body)
                    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name) and node.value.func.id == 'exec')
    function.body[position:position] = ast.parse('tree = _record(tree)').body
    namespace = dict(vars(restart_safe), _record=_record)
    exec(compile(ast.fix_missing_locations(tree), '<recording-factory>', 'exec'), namespace)
    return namespace['_traced_factory']()


_trace_kernel = _build_trace()


def fit_trace(model, X, y):
    """Record sweeps only after verifying agreement with an ordinary positive fit.

    Recording and its validation fit are excluded from all timing experiments.
    Boundary LP iterations are not represented as CD sweeps.
    """
    if getattr(model, 'alpha', 1.) != 1.:
        raise ValueError('This trace records the lasso kernel')
    model.fit(X, y)
    if not model.converged_ or model.scale_ <= 0:
        raise ValueError('A certified positive-scale fit is required for this trace')
    X, y = np.asarray(X, float), np.asarray(y, float)
    design = np.asfortranarray(np.column_stack([np.ones(len(y)), X])
                               if model.fit_intercept else X)
    sigma = model.initial_scale
    if sigma is None:
        sigma = max(float(np.median(abs(y-np.median(y)))/.67448975),
                    float(y.std())*1e-3, np.finfo(float).eps)
    result = _trace_kernel(design, y, model.penalty, model.rho, model.scale_penalty,
        sigma, model.estimate_scale, model.tol, model.max_iter, model.fit_intercept,
        model.scale_mm_steps, np.zeros(design.shape[1]), model.check_every,
        model.newton_every, METHODS[model.scale_update],
        model.tol*.5 if model.scale_inner_tol is None else model.scale_inner_tol,
        model.scale_max_iter, model.prox_gamma, model.boundary_contraction)
    expected = np.r_[model.intercept_, model.coef_] if model.fit_intercept else model.coef_
    np.testing.assert_allclose(result[0], expected, rtol=0, atol=1e-13)
    np.testing.assert_allclose(result[1], model.scale_, rtol=0, atol=1e-13)
    np.testing.assert_allclose(result[3], model.objective_history_, rtol=0, atol=1e-13)
    return dict(beta=result[12], sigma=result[13], objective=result[3].copy())
