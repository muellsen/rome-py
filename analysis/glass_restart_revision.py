"""Ten glass outer splits with the corrected intercept CD path.

Splits, transformations, anchors, grids and selection rules are inherited
from the recorded experiment. Earlier results are never overwritten.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import json
import numpy as np
import optimized_real_data as study
from pipeline import ROOT, OUT, capture, save, digest, verify
from concomitant_huber.restart_path import standardized_path

DEST = OUT/'glass-restart-revision'
DEPENDENCIES = ['analysis/glass_restart_revision.py', 'analysis/optimized_real_data.py',
    *['src/concomitant_huber/'+name+'.py' for name in
      ('restart_path','restart_safe','optimized','scale_updates','qualified_path',
       'boundary','solver','model_selection')]]
CONFIG = dict(study.CONFIG, dataset_scope='Glass',
    solver_revision='coefficient-first joint CD; unchanged fixed-scale kernel',
    numerical_sources={name:digest(ROOT/name) for name in DEPENDENCIES})
_original_fitted_paths = study.fitted_paths


def fitted_paths(X,y,columns,directory):
    def recorded_path(X,y,penalties,**kwargs):
        result = standardized_path(X,y,penalties,**kwargs)
        method = 'joint' if kwargs.get('estimate_scale',True) else 'fixed'
        np.savez_compressed(directory/(method+'-diagnostics.npz'),**result)
        return result
    previous = study.standardized_path
    study.standardized_path = recorded_path
    try:
        return _original_fitted_paths(X,y,columns,directory)
    finally:
        study.standardized_path = previous


def main():
    original = OUT/'optimized-real'
    manifest_path = original/'provenance.json'
    verify(json.loads(manifest_path.read_text()),source_paths=[
        'analysis/optimized_real_data.py','src/concomitant_huber/model_selection.py'])
    DEST.mkdir(exist_ok=True)
    study.DEST,study.CONFIG,study.fitted_paths = DEST,CONFIG,fitted_paths
    for joint in (False,True):
        standardized_path(np.eye(6),np.arange(6.),[.5],rho=study.RHO,a=study.A,
                          max_iter=5,estimate_scale=joint)
    X = np.loadtxt(ROOT/'sources/data/glass-X.tsv')
    y = np.loadtxt(ROOT/'sources/data/glass-y.tsv')
    records = []
    for outer in range(CONFIG['outer_repeats']):
        result_path = DEST/'Glass'/f'split-{outer:02d}'/'result.json'
        if result_path.exists() and json.loads(result_path.read_text())['configuration'] != CONFIG:
            raise ValueError('Stale glass checkpoint')
        records.append(study.run_case('Glass',X,y,outer))
        save(dict(configuration=CONFIG,results=records),DEST/'summary.json')
    checks = []
    for outer in range(CONFIG['outer_repeats']):
        relative = f'Glass/split-{outer:02d}'
        with np.load(DEST/relative/'evaluation.npz') as new,np.load(original/relative/'evaluation.npz') as old:
            for key in old.files:
                if key in ('train','test','fold_assignment','columns','x_mean','x_scale','y_mean','y_scale') or key.startswith('fold'):
                    np.testing.assert_array_equal(new[key],old[key])
            difference = float(np.max(abs(new['rome_prediction']-old['rome_prediction'])))
            checks.append(dict(split=outer,preprocessing_matches=True,
                               fixed_prediction_max_difference=difference))
        for folder in ('refit',*[f'fold-{k}' for k in range(CONFIG['folds'])]):
            for filename in ('X.tsv','y.tsv','lambda.tsv','columns.npy','anchors.json'):
                if digest(DEST/relative/folder/filename) != digest(original/relative/folder/filename):
                    raise AssertionError('Saved preprocessing or grid differs: '+relative+'/'+folder+'/'+filename)
    save(dict(scope='same splits, training transformations and grids as the archived glass study',
              results=checks),DEST/'protocol-checks.json')
    lines=['| Method | Test normalized MSE | Nonzero coefficients |', '|:--|--:|--:|']
    for method,label in [('rome','Fixed-scale CD (Python)'),('joint','Concomitant CD')]:
        rows=[r['methods'][method] for r in records]
        if any(r['status']!='returned' for r in rows):
            raise RuntimeError('A selected glass fit is unresolved')
        fmt=lambda key:f"{np.mean([r[key] for r in rows]):.3f} ({np.std([r[key] for r in rows],ddof=1):.3f})"
        lines.append(f"| {label} | {fmt('normalized_mse')} | {fmt('nonzero')} |")
    table = DEST/'results.qmd';table.write_text('\n'.join(lines)+'\n')
    outputs=[p for p in DEST.rglob('*') if p.is_file() and p.name!='provenance.json']
    save(capture(outputs,inputs=[manifest_path,ROOT/'sources/data/glass-X.tsv',
        ROOT/'sources/data/glass-y.tsv'],configuration=CONFIG,seed=CONFIG['seed']),DEST/'provenance.json')
    print('Completed ten glass splits and protocol checks',flush=True)


if __name__=='__main__':
    main()
