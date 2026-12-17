"""Sparse adaptive-Huber comparison on a selected Sun--Zhou--Fan design."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import json,sys,time
import numpy as np
from scipy.optimize import brentq
from pipeline import ROOT,OUT,capture,save,digest
sys.path.insert(0,str(ROOT/'src'))
from concomitant_huber.optimized import solve_warm
from concomitant_huber.solver import _diagnostics
from concomitant_huber.boundary import boundary_solution
CONFIG=ROOT/'analysis/configs/adaptive-huber-highdim.json'
CFG=json.loads(CONFIG.read_text());DEST=OUT/'adaptive-huber-highdim'


def setup(X,y,method,c=None):
    n,p=X.shape
    if method=='joint':
        rho=CFG['rho'];a=CFG['a']
        f=lambda s: np.mean(np.minimum((y/s)**2,rho*rho))/2-a
        sigma=brentq(f,np.finfo(float).tiny**.25,max(float(np.max(abs(y))),1.)*10)
    else:
        rho=float(c*np.std(y)*np.sqrt(n/(np.log(p)*np.log(n))));sigma=1.
    score=np.sign(y)*np.minimum(abs(y)/sigma,rho)
    maximum=float(np.max(abs(X.T@score))/n)
    return rho,sigma,maximum


def fit(X,y,lam,rho,sigma,method,beta=None,cv=False):
    return solve_warm(np.asfortranarray(X),np.asarray(y),lam,rho,CFG['a'],sigma,
      method=='joint',CFG['cv_tolerance'] if cv else CFG['final_tolerance'],
      CFG['max_sweeps'],False,CFG['scale_mm_steps'],
      np.zeros(X.shape[1]) if beta is None else beta,CFG['check_every'],0)


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    registry=ROOT/'sources/adaptive-huber.json';metadata=json.loads(registry.read_text())
    if digest(ROOT/metadata['path'])!=metadata['sha256']:raise ValueError('Paper checksum changed')
    rng=np.random.default_rng(CFG['seed']);beta=np.zeros(CFG['p'])
    beta[:len(CFG['beta_nonzero_prefix'])]=CFG['beta_nonzero_prefix']
    fractions=np.geomspace(1,CFG['penalty_fraction_min'],CFG['penalty_points'])
    warm=np.asfortranarray(rng.normal(size=(30,10)));wy=rng.normal(size=30)
    for method in ('joint','adaptive'):
        rho,sigma,maximum=setup(warm,wy,method,1.)
        fit(warm,wy,maximum,rho,sigma,method)
    rows=[];diagnostics=[];arrays={'beta0':beta,'fractions':fractions}
    for rep in range(CFG['replications']):
        X=np.asfortranarray(rng.normal(size=(CFG['n'],CFG['p'])))
        y=X@beta+rng.standard_t(CFG['student_df'],size=CFG['n'])
        testX=rng.normal(size=(CFG['test_n'],CFG['p']))
        folds=np.array_split(rng.permutation(len(y)),CFG['folds']);tag=f'rep{rep:02d}'
        arrays[tag+'-X']=X;arrays[tag+'-y']=y;arrays[tag+'-testX']=testX
        for k,v in enumerate(folds):arrays[tag+f'-fold{k}']=v
        for method in ('joint','adaptive'):
            start=time.process_time();constants=[None] if method=='joint' else CFG['threshold_constants']
            losses=np.zeros((len(constants),len(fractions)));eligible=np.ones_like(losses,dtype=bool)
            for k,validation in enumerate(folds):
                training=np.setdiff1d(np.arange(len(y)),validation)
                D=np.asfortranarray(X[training]);z=y[training];V=X[validation]
                for ci,c in enumerate(constants):
                    rho,sigma,maximum=setup(D,z,method,c);b=np.zeros(CFG['p']);boundary=None
                    for ell,f in enumerate(fractions):
                        lam=float(maximum*f);status='positive_scale';gap=None
                        if boundary is not None:
                            # An exact minimum-l1 interpolator remains optimal at smaller penalties.
                            ratio=lam/boundary['penalty'];v=ratio*boundary['dual_vector']
                            candidate=boundary['coefficients'];residual=z-D@candidate
                            primal=CFG['rho']*np.mean(abs(residual))+lam*np.sum(abs(candidate))
                            dual=float(z@v/len(z));gap=abs(primal-dual)/max(1.,abs(primal))
                            ok=bool(gap<=CFG['cv_tolerance'])
                            if not ok:raise RuntimeError('Boundary continuation certificate failed')
                            b=candidate.copy();sigma=0.;iterations=0;vb=0.;vs=0.;status='boundary_certified'
                        else:
                            result=fit(D,z,lam,rho,sigma,method,b,cv=True)
                            b,sigma=result[:2];ok=bool(result[4]) and sigma>0
                            iterations=int(result[2]);vb=float(result[5]);vs=float(result[6])
                            if not ok and method=='joint':
                                cert=boundary_solution(D,z,lam,rho=rho,a=CFG['a'],intercept=False,tol=CFG['cv_tolerance'])
                                if cert['certified']:
                                    b=cert['coefficients'];sigma=0.;ok=True;gap=cert['relative_gap']
                                    vb=cert['coefficient_kkt'];vs=cert['scale_kkt'];status='boundary_certified'
                                    if np.max(abs(z-D@b))<=CFG['interpolation_tolerance']:
                                        boundary=dict(cert,penalty=lam)
                                else:status='uncertified'
                        diagnostics.append(dict(replication=rep,method=method,fold=k,constant=c,index=ell,
                            converged=ok,status=status,iterations=iterations,coefficient_residual=vb,
                            scale_residual=vs,scale=float(sigma),normalized_gap=gap))
                        if ok:losses[ci,ell]+=float(np.sum((y[validation]-V@b)**2))/len(y)
                        else:eligible[ci,ell]=False
                print('CV',rep,method,'fold',k+1,'complete',flush=True)
            losses[~eligible]=np.inf
            if not np.isfinite(losses).any():raise RuntimeError('No accurate CV candidates')
            ci,ell=np.unravel_index(np.argmin(losses),losses.shape);c=constants[ci]
            rho,initial,maximum=setup(X,y,method,c);lam=float(maximum*fractions[ell])
            tuning=time.process_time()-start;times=[]
            for repeat in range(CFG['timing_repeats']):
                start=time.process_time();result=fit(X,y,lam,rho,initial,method)
                times.append(time.process_time()-start)
                if not result[4]:raise RuntimeError('Final fit did not converge')
            b,sigma=result[:2]
            vb,vs=_diagnostics(X,y-X@b,b,sigma,rho,CFG['a'],lam,False)
            if vb>CFG['final_tolerance'] or (method=='joint' and vs>CFG['final_tolerance']):
                raise RuntimeError('Independent final KKT audit failed')
            arrays[tag+'-'+method+'-beta']=b;arrays[tag+'-'+method+'-cv_losses']=losses
            support=abs(b)>CFG['support_tolerance'];truth=beta!=0
            rows.append(dict(replication=rep,method=method,l2_error=float(np.linalg.norm(b-beta)),
                prediction_mse=float(np.mean((testX@(b-beta))**2)),support=int(sum(support)),
                true_positives=int(sum(support&truth)),false_positives=int(sum(support&~truth)),
                cpu_ms=float(1000*np.median(times)),tuning_cpu_ms=1000*tuning,
                selected_fraction=float(fractions[ell]),penalty=lam,selected_c=c,rho=rho,
                sigma=float(sigma) if method=='joint' else None,cv_mse=float(losses[ci,ell]),
                coefficient_residual=float(vb),scale_residual=float(vs) if method=='joint' else None,
                iterations=int(result[2]),grid_endpoint=bool(ell==0 or ell==len(fractions)-1)))
            print('RESULT',rows[-1],flush=True)
        save(dict(configuration=CFG,results=rows,diagnostics=diagnostics),DEST/'checkpoint.json')
    save(dict(configuration=CFG,results=rows,diagnostics=diagnostics),DEST/'summary.json')
    np.savez_compressed(DEST/'data.npz',**arrays)
    save(capture([DEST/'summary.json',DEST/'data.npz'],inputs=[CONFIG,registry,ROOT/metadata['path']],
        configuration=CFG,seed=CFG['seed']),DEST/'provenance.json')


if __name__=='__main__':main()
