"""Coefficient-first concomitant CD, separate from recorded timing kernels.

A zero scale-block minimizer is not a joint certificate. We contract a positive
scale rather than returning before another coefficient sweep. Boundary LP
certification remains the responsibility of the estimator/path wrapper.
"""
import ast
import inspect
import textwrap
from numba import njit
from . import optimized
from . import scale_updates


def _positive_scale_update():
    """Retain finite MM steps even when its fixed-residual minimum is zero."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(scale_updates._scale_update.py_func)))
    function = tree.body[0]
    function.name = '_restart_scale_update'
    function.decorator_list = []
    boundary = next(node for node in function.body if isinstance(node, ast.If)
                    and ast.unparse(node.test) == 'boundary_kkt == 0')
    boundary.test = ast.parse('boundary_kkt == 0 and method != 0', mode='eval').body
    namespace = dict(vars(scale_updates))
    exec(compile(ast.fix_missing_locations(tree), '<finite-MM-scale>', 'exec'), namespace)
    return njit(namespace['_restart_scale_update'])


_scale_update = _positive_scale_update()


def _build_kernel():
    tree = ast.parse(textwrap.dedent(inspect.getsource(optimized.solve_warm.py_func)))
    function = tree.body[0]
    function.name = 'solve_restart_safe'
    function.decorator_list = []
    defaults = [('scale_mode', 0), ('scale_inner_tol', 1e-8),
                ('scale_max_iter', 2000), ('prox_gamma', 1.),
                ('boundary_contraction', .5)]
    for name, value in defaults:
        function.args.args.append(ast.arg(arg=name))
        function.args.defaults.append(ast.Constant(value))
    outer = next(node for node in function.body if isinstance(node, ast.For)
                 and isinstance(node.target, ast.Name) and node.target.id == 'iteration')
    scale = outer.body[0]
    assert isinstance(scale, ast.If) and ast.unparse(scale.test) == 'estimate_scale'
    scale.body = ast.parse('''
previous_scale = sigma
sigma, used, _, _, inner_ok = _scale_update(
    r, sigma, rho, a, scale_mode, scale_inner_tol, scale_max_iter,
    scale_mm_steps, prox_gamma)
scale_iterations += used
inexact_scale_updates += int(not inner_ok)
if sigma == 0:
    sigma = boundary_contraction * previous_scale
''').body
    coordinate = next(node for node in outer.body if isinstance(node, ast.For)
                      and isinstance(node.target, ast.Name) and node.target.id == 'j')
    setup = next(node for node in outer.body if isinstance(node, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'delta' for t in node.targets))
    setup_index, coordinate_index = outer.body.index(setup), outer.body.index(coordinate)
    # delta and change are two assignments, followed by the coefficient loop.
    coefficient_block = outer.body[setup_index:coordinate_index + 1]
    del outer.body[setup_index:coordinate_index + 1]
    outer.body[0:0] = coefficient_block
    location = function.body.index(outer)
    function.body[location:location] = ast.parse(
        'scale_iterations = 0\ninexact_scale_updates = 0').body
    for node in ast.walk(function):
        if isinstance(node, ast.Return):
            node.value.elts.extend(ast.parse('(scale_iterations, inexact_scale_updates)',
                                             mode='eval').body.elts)
    namespace = dict(vars(optimized), _scale_update=_scale_update)
    exec(compile(ast.fix_missing_locations(tree), '<coefficient-first-CD>', 'exec'), namespace)
    return njit(namespace['solve_restart_safe'])


_kernel = _build_kernel()


def solve_restart_safe(*args, boundary_contraction=.5, **kwargs):
    """Use the historical return contract and one coefficient sweep per iteration."""
    if not 0 < boundary_contraction < 1:
        raise ValueError('boundary_contraction must lie strictly between zero and one')
    return _kernel(*args, boundary_contraction=boundary_contraction, **kwargs)
