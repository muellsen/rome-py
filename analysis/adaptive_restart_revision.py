"""Corrected CD on ten saved Adaptive Huber comparison datasets.

Native selections are verified historical inputs. Native fixed-parameter
refits are timed afresh. Native selection times remain explicitly archived.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import json,shutil
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import native_adaptive_comparison as study
from pipeline import ROOT,OUT,save,verify,digest,capture
from concomitant_huber.optimized import solve_warm
from concomitant_huber.restart_safe import solve_restart_safe,_kernel

DEST=OUT/'adaptive-restart-revision'
ARCHIVE=OUT/'native-adaptive-comparison'
ORIGINAL_RUN=study.subprocess.run
DEPENDENCIES=[*study.SOURCE_FILES,'analysis/adaptive_restart_revision.py',
 'analysis/adaptive_restart_refit.R','src/concomitant_huber/restart_safe.py',
 'src/concomitant_huber/scale_updates.py']
CFG=dict(study.CFG,reuse_verified_pilot=False,
 solver_revision='coefficient-first joint CD',
 native_selection='Verified archived native CV selection; historical selection CPU retained',
 numerical_sources={p:digest(ROOT/p) for p in DEPENDENCIES})


def solve(*args,**kwargs):
    return (solve_restart_safe if args[6] else solve_warm)(*args,**kwargs)


def native_refit(command,**kwargs):
    folder=Path(command[-1]);previous=ARCHIVE/folder.name
    verify(json.loads((previous/'provenance.json').read_text()),source_paths=['analysis/native_adaptive_comparison.R',
        'analysis/configs/native-adaptive-comparison.json','analysis/native_ilamm_pilot.py'])
    for name in ('X.bin','y.bin'):
        if digest(previous/name)!=digest(folder/name):raise ValueError('Native input differs')
    shutil.copyfile(previous/'native.json',folder/'native-archived.json')
    return ORIGINAL_RUN(['Rscript','--vanilla',str(ROOT/'analysis/adaptive_restart_refit.R'),
        str(ROOT),str(folder)],**kwargs)


def main():
    study.DEST=DEST;study.CFG=CFG;study.SOURCE_FILES=DEPENDENCIES
    study.solve_warm=solve
    # Warm the production argument pattern before the study starts its timers.
    study.joint_fit(np.asfortranarray(np.eye(4)),np.arange(4.),1.,1.,np.zeros(4),CFG['joint_cv_tolerance'])
    study.subprocess=SimpleNamespace(run=native_refit)
    def recorded_capture(outputs,*,inputs=(),**kwargs):
        archived=[ARCHIVE/f'rep{rep:02d}'/name for rep in range(CFG['replications'])
                  for name in ('provenance.json','native.json')]
        return capture(outputs,inputs=[*inputs,*archived],**kwargs)
    study.capture=recorded_capture
    study.main()

if __name__=='__main__':main()
