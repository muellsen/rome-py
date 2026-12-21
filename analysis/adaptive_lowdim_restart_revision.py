"""Low-dimensional Adaptive Huber example with corrected joint CD.

The original data-generation stream, threshold calibration, folds and
fixed-threshold objectives are preserved. Both fits use the optimized coefficient loop.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import json
import numpy as np
import adaptive_huber_example as study
from pipeline import ROOT,OUT,capture,digest,verify
from concomitant_huber.restart_safe import solve_restart_safe
from concomitant_huber.optimized import solve_warm

DEST=OUT/'adaptive-lowdim-restart'
DEPENDENCIES=['analysis/adaptive_lowdim_restart_revision.py','analysis/adaptive_huber_example.py',
 'analysis/configs/adaptive-huber-example.json',*['src/concomitant_huber/'+s+'.py' for s in
 ('restart_safe','optimized','scale_updates','solver')]]
CFG=dict(study.CFG,check_every=5,newton_every=0,boundary_contraction=.5,
 solver_revision='shared optimized coefficient loop; coefficient-first joint CD',
 numerical_sources={p:digest(ROOT/p) for p in DEPENDENCIES})


def huber(X,y,tau=None):
    joint=tau is None
    solver=solve_restart_safe if joint else solve_warm
    settings=dict(boundary_contraction=CFG['boundary_contraction']) if joint else {}
    result=solver(np.asfortranarray(X),np.asarray(y),CFG['penalty'],
        CFG['rho'] if joint else tau,CFG['a'],float(np.std(y)) if joint else 1.,
        joint,CFG['tolerance'],CFG['max_sweeps'],CFG['intercept'],CFG['scale_mm_steps'],
        np.zeros(X.shape[1]),CFG['check_every'],CFG['newton_every'],**settings)
    if not result[4]:raise RuntimeError('Joint fit did not meet its optimality tolerance')
    return result


def main():
    previous=OUT/'adaptive-huber-example'
    manifest=previous/'provenance.json'
    verify(json.loads(manifest.read_text()),source_paths=[
        'analysis/adaptive_huber_example.py','analysis/configs/adaptive-huber-example.json',
        'src/concomitant_huber/solver.py'])
    def recorded_capture(outputs,*,inputs=(),**kwargs):
        return capture(outputs,inputs=[*inputs,manifest,previous/'data.npz'],**kwargs)
    study.DEST=DEST;study.CFG=CFG;study.huber=huber;study.capture=recorded_capture
    study.main()
    with np.load(previous/'data.npz') as old,np.load(DEST/'data.npz') as new:
        for key in old.files:
            if key.endswith(('-X','-y','-ols')):
                np.testing.assert_array_equal(new[key],old[key])
    print('Saved data and OLS coefficients match exactly',flush=True)

if __name__=='__main__':main()
