"""Independent checks of published calibration and fixed-threshold optimization."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import json,sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import huber
from pipeline import ROOT,OUT,capture,save,verify
from adaptive_huber_calibration import calibrate
sys.path.insert(0,str(ROOT/'src'))
from concomitant_huber.solver import _solve


def main():
    source=OUT/'adaptive-huber-example'
    verify(json.loads((source/'provenance.json').read_text()),source_paths=[
        'analysis/adaptive_huber_example.py','analysis/configs/adaptive-huber-example.json','src/concomitant_huber/solver.py'])
    rows=json.loads((source/'summary.json').read_text())['results'];checked=0
    with np.load(source/'data.npz') as data:
        for row in rows:
            if row['method']!='adaptive':continue
            tag=row['noise'].replace(' ','-')+f"-{row['replication']:02d}"
            actual=calibrate(data[tag+'-y'],5,row['selected_c'])['threshold']
            np.testing.assert_allclose(actual,row['tau'],rtol=1e-14,atol=1e-14)
            checked+=1
    rng=np.random.default_rng(20261129);X=rng.normal(size=(35,4));y=2*X[:,0]+rng.standard_t(2,size=35)
    checks=[]
    for mode in ('printed','reciprocal_sensitivity'):
        c=calibrate(y,4,.5,.5,penalty_scaling=mode);tau,lam=c['threshold'],c['penalty']
        fit=_solve(np.asfortranarray(X),y,lam,tau,.5,1.,False,1e-10,10000,False,8)
        def objective(v):
            beta=v[:4]-v[4:]
            # The package records a*sigma even when sigma=1 is fixed.
            return float(np.mean(huber(tau,y-X@beta))+.5+lam*np.sum(v))
        def gradient(v):
            r=y-X@(v[:4]-v[4:]);score=np.sign(r)*np.minimum(abs(r),tau)
            g=-X.T@score/len(y)
            return np.r_[g+lam,-g+lam]
        reference=minimize(objective,np.zeros(8),jac=gradient,bounds=[(0,None)]*8,
                           method='L-BFGS-B',options={'ftol':1e-14,'gtol':1e-10,'maxiter':10000})
        gap=abs(float(fit[3][-1])-reference.fun)
        if not fit[4] or gap>1e-8:raise AssertionError('Independent objective mismatch')
        checks.append(dict(mode=mode,objective_difference=gap,coordinate_residual=float(fit[5]),
                           independent_optimizer_success=bool(reference.success)))
    destination=OUT/'adaptive-huber-calibrated';destination.mkdir(exist_ok=True)
    path=destination/'calibration-audit.json'
    save(dict(low_dimensional_thresholds_checked=checked,low_dimensional_formula_matches=True,
              independent_optimization_checks=checks),path)
    save(capture([path],inputs=[source/'provenance.json',source/'summary.json',source/'data.npz'],
                 configuration={'purpose':'calibration and independent convex optimization audit'}),destination/'calibration-audit.provenance.json')
    print(path.read_text())


if __name__=='__main__':main()
