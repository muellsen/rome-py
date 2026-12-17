"""Verify software defaults and the independent preliminary Lasso objective."""
import json,os,subprocess
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from scipy.optimize import minimize
from pipeline import ROOT,OUT,capture,save,digest
from adaptive_huber_software import grids,fit,CFG


def main():
    source=ROOT/'sources/private/ilamm-reference'
    command=['Rscript','-e',
        'source("'+str(source/'R/RcppExports.R')+'"); f<-formals(cvNcvxHuberReg); '
        'cat(jsonlite::toJSON(list(nlambda=f$nlambda,ntau=f$ntau,nfolds=f$nfolds,penalty=f$penalty,intercept=f$intercept),auto_unbox=TRUE))']
    defaults=json.loads(subprocess.check_output(command,text=True))
    if defaults!={'nlambda':30,'ntau':5,'nfolds':3,'penalty':'SCAD','intercept':False}:
        raise AssertionError('Audited R defaults changed')
    rng=np.random.default_rng(20261129);X=np.asfortranarray(rng.normal(size=(36,5)))
    y=2*X[:,0]+rng.standard_t(2,size=36)
    penalties,thresholds,record=grids(X,y)
    maximum=max(np.max(abs(X.T@y)),abs(np.sum(y)))/len(y)
    np.testing.assert_allclose(penalties[[0,-1]],[.01*maximum,maximum],rtol=1e-14)
    np.testing.assert_allclose(thresholds/(record['residual_mad']*np.sqrt(len(y)/np.log(len(y)*X.shape[1]))),[.25,.5,1,2,4],rtol=1e-14)
    lam=record['preliminary_penalty'];result=fit(X,y,lam,max(np.linalg.norm(y),1.))
    p=X.shape[1]
    def objective(v):
        r=y-X@(v[:p]-v[p:]);return np.mean(r*r)/2+lam*np.sum(v)
    def gradient(v):
        g=-X.T@(y-X@(v[:p]-v[p:]))/len(y);return np.r_[g+lam,-g+lam]
    independent=minimize(objective,np.zeros(2*p),jac=gradient,bounds=[(0,None)]*(2*p),
                         method='L-BFGS-B',options={'ftol':1e-14,'gtol':1e-10,'maxiter':10000})
    actual=float(np.mean((y-X@result[0])**2)/2+lam*np.sum(abs(result[0])))
    difference=abs(actual-independent.fun)
    if not result[4] or difference>1e-7:raise AssertionError('Preliminary Lasso objective mismatch')
    destination=OUT/'adaptive-huber-software';destination.mkdir(exist_ok=True)
    path=destination/'defaults-audit.json'
    save(dict(native_R_defaults=defaults,selected_penalty_family='Lasso',grid_sizes=[len(penalties),len(thresholds)],
        threshold_factors=CFG['software_threshold_factors'],preliminary_objective_difference=difference,
        source_files={str(path.relative_to(ROOT)):digest(path) for path in [source/'src/ILAMM.cpp',source/'R/RcppExports.R']},
        implementation='Software grid constructions with shared compiled coordinate solver and training-only outer-fold calibration.'),path)
    save(capture([path],inputs=[ROOT/'sources/ilamm-reference.json',ROOT/'sources/ilamm-reference.tar.gz'],
                 configuration={'scope':'default grids, selected penalty, preliminary Lasso optimization'}),destination/'defaults-audit.provenance.json')
    print(path.read_text())


if __name__=='__main__':main()
