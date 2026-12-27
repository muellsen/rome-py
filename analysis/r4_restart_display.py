"""Reproducible R4 revision figures in the established manuscript style."""
import json
import sys
import numpy as np
import paper_figures as figures
from pipeline import ROOT, OUT, capture, save, verify
sys.path.insert(0, str(ROOT/'src'))

SOURCE = OUT/'r4-dr-budget-revision'
DEST = OUT/'r4-restart-display'
CONFIG = dict(errorbar_lower_padding=.7, mad_normal_constant=.67448975,
              initial_scale_minimum=1e-6, comparison_tolerance=1e-13,
              descent_tolerance=1e-10)


def main():
    dependencies = ['analysis/r4_dr_budget_revision.py', 'analysis/r4_restart_revision.py', 'analysis/revision_r4_pr60.py',
        'analysis/classo_pr60.py', 'sources/classo-pr60.json',
        *['src/concomitant_huber/'+name+'.py' for name in
          ('restart_safe', 'restart_diagnostics', 'optimized', 'scale_updates', 'solver',
           'fast_estimator', 'elastic_net')]]
    verify(json.loads((SOURCE/'provenance.json').read_text()), source_paths=dependencies)
    study = json.loads((SOURCE/'scaling.json').read_text())
    rows = study['results']; methods = study['configuration']['methods']
    if len(rows) != len(study['configuration']['dimensions'])*len(study['configuration']['seeds'])*study['configuration']['repeats']*len(methods):
        raise ValueError('Incomplete R4 revision')
    DEST.mkdir(exist_ok=True)
    figures.DEST = DEST
    old_read, old_arrays, old_export = figures.read, figures.arrays, figures.export
    figures.read = lambda path: old_read(path.replace('revision-r4-pr60/', 'r4-dr-budget-revision/', 1))
    figures.arrays = lambda path: old_arrays(path.replace('revision-r4-pr60/', 'r4-dr-budget-revision/', 1))

    def export(fig, name):
        if name == 'r4-scaling':
            for ax, axis in zip(fig.axes, ('n', 'p')):
                dimensions = [d for d in study['configuration']['dimensions']
                              if (d[1] == 2*d[0] if axis == 'n' else d[0] == 100)]
                values = []
                for n, p in dimensions:
                    common = set.intersection(*[
                        {(r['seed'], r['repeat']) for r in rows if r['n']==n and r['p']==p
                         and r['method']==method and r['qualified']} for method in methods])
                    values.extend(1000*r['solve_seconds'] for r in rows
                        if r['n']==n and r['p']==p and r['qualified']
                        and (r['seed'], r['repeat']) in common)
                ax.set_ylim(bottom=min(ax.get_ylim()[0], CONFIG['errorbar_lower_padding']*min(values)))
        old_export(fig, name)

    figures.export = export
    figures.style(); figures.scaling(); figures.trajectories()
    # Untimed sweep counts must reproduce the timed returned estimates.
    from concomitant_huber.restart_safe import solve_restart_safe
    diagnostics = []
    with np.load(SOURCE/'scaling-data.npz') as data:
        for n,p in study['configuration']['dimensions']:
            for seed in study['configuration']['seeds']:
                prefix = f'{n}-{p}-{seed}'
                X = np.asfortranarray(data[prefix+'-X']); y = data[prefix+'-y']
                initial = max(float(np.median(abs(y-np.median(y)))/CONFIG['mad_normal_constant']), CONFIG['initial_scale_minimum'])
                penalty = next(r['penalty'] for r in rows
                               if (r['n'],r['p'],r['seed']) == (n,p,seed))
                cfg = study['configuration']
                result = solve_restart_safe(X, y, penalty, cfg['rho'], cfg['a'], initial,
                    True, cfg['CD_tolerance'], cfg['CD_max_sweeps'], False,
                    cfg['CD_scale_steps'], np.zeros(p), cfg['CD_check_every'],
                    cfg['CD_newton_every'], scale_inner_tol=cfg['CD_tolerance']*.5,
                    boundary_contraction=cfg['boundary_contraction'])
                if not result[4]:
                    raise RuntimeError('Untimed CD diagnostic did not converge')
                for repeat in range(cfg['repeats']):
                    key = f'{prefix}-{repeat}-MM-CD'
                    np.testing.assert_allclose(result[0], data[key+'-beta'], atol=CONFIG['comparison_tolerance'], rtol=0)
                    np.testing.assert_allclose(result[1], data[key+'-sigma'], atol=CONFIG['comparison_tolerance'], rtol=0)
                if not np.all(np.diff(result[3]) <= CONFIG['descent_tolerance']):
                    raise AssertionError('CD objective increased')
                diagnostics.append(dict(n=n,p=p,seed=seed,sweeps=int(result[2]),
                    coefficient_kkt=float(result[5]),scale_kkt=float(result[6]),
                    scale_iterations=int(result[10]),positive_scale=float(result[1])))
    diagnostic_path = DEST/'cd-diagnostics.json'
    save(dict(scope='untimed reproduction of all timed CD estimates', results=diagnostics), diagnostic_path)

    lines = ['| $n$ | $p$ | Concomitant CD (ms) | Path-following (ms) | Douglas–Rachford (ms) | Accurate returns |',
             '|--:|--:|--:|--:|--:|:--|']
    for n,p in study['configuration']['dimensions']:
        common = set.intersection(*[
            {(r['seed'], r['repeat']) for r in rows if r['n']==n and r['p']==p
             and r['method']==method and r['qualified']} for method in methods])
        medians = []; counts = []
        for method in methods:
            group = [r for r in rows if r['n']==n and r['p']==p and r['method']==method]
            counts.append(str(sum(r['qualified'] for r in group)))
            values = [1000*r['solve_seconds'] for r in group
                      if r['qualified'] and (r['seed'], r['repeat']) in common]
            medians.append(f'{np.median(values):.3f}')
        lines.append(f"| {n} | {p} | {' | '.join(medians)} | {', '.join(counts)} |")
    table = DEST/'results.qmd'; table.write_text('\n'.join(lines)+'\n')
    save(capture([*figures.OUTPUTS, table, diagnostic_path], inputs=[SOURCE/'provenance.json',
        *figures.INPUTS, SOURCE/'scaling-data.npz', ROOT/'analysis/configs/figures.json'], configuration=CONFIG),
        DEST/'provenance.json')


if __name__ == '__main__':
    main()
