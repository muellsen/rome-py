"""Boundary-aware MM coordinate-descent CV on extended riboflavin grids.

The saved sample split, fold membership, filters and transformations are reused.
Every candidate must satisfy a primal-dual gap, including zero-scale solutions.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import json,time
import numpy as np
from scipy.io import loadmat
from pipeline import ROOT,OUT,capture,save,verify
import riboflavin_application as protocol
from concomitant_huber.optimized import solve_warm
from concomitant_huber.boundary import boundary_solution
from concomitant_huber.qualified_path import accuracy

CONFIG=ROOT/'analysis/configs/riboflavin-cv-extended.json'
CFG=json.loads(CONFIG.read_text());DEST=OUT/'riboflavin-cv-extended'


def fit(X,y,lam,sigma,joint,beta):
    rho=CFG['rho'];a=CFG['scale_penalty'];cert=None;attempts=[]
    if joint and sigma==0:
        cert=boundary_solution(X,y,lam,rho=rho,a=a,intercept=False,tol=CFG['gap_tolerance'])
    if cert is None or not cert['certified']:
        result=solve_warm(X,y,lam,rho,a,sigma if sigma>0 else protocol.anchor(X,y,joint)[1],joint,
            CFG['tolerance'],CFG['max_sweeps'],False,CFG['scale_mm_steps'],beta,CFG['check_every'],CFG['newton_every'])
        beta,sigma=result[:2];q=accuracy(X,y,beta,sigma,lam,rho=rho,a=a,estimate_scale=joint);q.pop('dual_vector')
        attempts.append(dict(iterations=int(result[2]),converged=bool(result[4]),scale=float(sigma),**q))
        good=(q['coefficient_kkt']<=CFG['tolerance'] and (not joint or q['scale_kkt']<=CFG['tolerance']) and q['normalized_gap']<=CFG['gap_tolerance'])
        if good:return beta,float(sigma),dict(status='positive_scale',accurate=True,attempts=attempts,**q)
        if joint:cert=boundary_solution(X,y,lam,rho=rho,a=a,intercept=False,tol=CFG['gap_tolerance'])
        if cert is None or not cert['certified']:
            # Restart away from the boundary, with tighter tolerance for the gap check.
            result=solve_warm(X,y,lam,rho,a,protocol.anchor(X,y,joint)[1],joint,
                CFG['refinement_tolerance'],CFG['refinement_max_sweeps'],False,CFG['scale_mm_steps'],beta,
                CFG['check_every'],CFG['newton_every'])
            beta,sigma=result[:2];q=accuracy(X,y,beta,sigma,lam,rho=rho,a=a,estimate_scale=joint);q.pop('dual_vector')
            attempts.append(dict(iterations=int(result[2]),converged=bool(result[4]),scale=float(sigma),**q))
            good=(q['coefficient_kkt']<=CFG['tolerance'] and (not joint or q['scale_kkt']<=CFG['tolerance']) and q['normalized_gap']<=CFG['gap_tolerance'])
            return beta,float(sigma),dict(status='positive_scale_refined' if good else 'unresolved',accurate=bool(good),attempts=attempts,
                boundary_gap=None if cert is None else cert.get('relative_gap'),**q)
    beta=cert['coefficients']
    return beta,0.,dict(status='boundary_certified',accurate=True,attempts=attempts,objective=cert['objective'],
        dual_lower_bound=cert['dual'],normalized_gap=cert['relative_gap'],coefficient_kkt=cert['coefficient_kkt'],scale_kkt=cert['scale_kkt'])


def main():
    DEST.mkdir(exist_ok=True);original=OUT/'riboflavin-application'
    verify(json.loads((original/'provenance.json').read_text()),source_paths=[
        'analysis/riboflavin_application.py','analysis/configs/riboflavin.json',
        *['src/concomitant_huber/'+x+'.py' for x in ('solver','path','model_selection')]])
    with np.load(original/'data.npz') as archive:data={key:archive[key] for key in archive.files}
    raw=loadmat(ROOT/'sources/data/riboflavinData.mat')['riboData'];X=raw[1:].T;y=raw[0]
    oldfractions=data['fractions'].copy()
    fractions=np.r_[oldfractions,np.geomspace(oldfractions[-1],CFG['minimum_fraction'],CFG['additional_positions']+1)[1:]]
    data['fractions']=fractions;records=[]
    for method in ('fixed','joint'):data[method+'_cv_loss']=np.full((CFG['folds'],len(fractions)),np.nan)
    for k in range(CFG['folds']):
        training=data[f'fold{k}_training'];validation=data[f'fold{k}_validation']
        columns=data[f'fold{k}_columns'];xm=data[f'fold{k}_x_mean'];xs=data[f'fold{k}_x_scale']
        ym=float(data[f'fold{k}_y_mean']);ys=float(data[f'fold{k}_y_scale'])
        D=np.asfortranarray((X[training][:,columns]-xm)/xs);z=(y[training]-ym)/ys;V=(X[validation][:,columns]-xm)/xs
        checkpoint=DEST/f'fold-{k}.npz';recordfile=DEST/f'fold-{k}.json'
        if checkpoint.exists():
            cached=np.load(checkpoint);fold=json.loads(recordfile.read_text())
            if fold['configuration']!=CFG:raise ValueError('Stale checkpoint configuration')
            for method in ('fixed','joint'):data[method+'_cv_loss'][k]=cached[method+'_loss']
            records.extend(fold['records']);print('Reused fold',k,flush=True);continue
        fold=[];stored={}
        for method in ('fixed','joint'):
            maximum,sigma=protocol.anchor(D,z,method=='joint');beta=np.zeros(D.shape[1]);coefs=[];scales=[]
            for index,fraction in enumerate(fractions):
                start=time.process_time();beta,sigma,q=fit(D,z,float(maximum*fraction),sigma,method=='joint',beta)
                prediction=ym+ys*(V@beta)
                row=dict(fold=k,method=method,index=index,fraction=float(fraction),penalty=float(maximum*fraction),scale=sigma,
                         cpu_seconds=time.process_time()-start,**q)
                if q['accurate']:data[method+'_cv_loss'][k,index]=float(np.mean((y[validation]-prediction)**2))
                fold.append(row);coefs.append(beta.copy());scales.append(sigma)
                print(json.dumps(row),flush=True)
            stored[method+'_loss']=data[method+'_cv_loss'][k].copy();stored[method+'_coefficients']=np.array(coefs);stored[method+'_scales']=np.array(scales)
        save(dict(configuration=CFG,records=fold),recordfile);np.savez_compressed(checkpoint,**stored);records.extend(fold)
    summary=dict(configuration=CFG,records=records,accurate_fits=sum(r['accurate'] for r in records),total_fits=len(records),
                 eligible_positions={m:int(np.isfinite(data[m+'_cv_loss']).all(0).sum()) for m in ('fixed','joint')})
    save(summary,DEST/'summary.json');np.savez_compressed(DEST/'data.npz',**data)
    save(capture([DEST/'summary.json',DEST/'data.npz',*DEST.glob('fold-*.json'),*DEST.glob('fold-*.npz')],
        inputs=[CONFIG,original/'provenance.json',original/'data.npz',ROOT/'sources/data/riboflavinData.mat'],configuration=CFG,seed=CFG['seed']),DEST/'provenance.json')
    print('COMPLETE',summary['accurate_fits'],summary['total_fits'],summary['eligible_positions'],flush=True)

if __name__=='__main__':main()
