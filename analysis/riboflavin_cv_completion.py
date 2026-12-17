"""Complete saved riboflavin folds without changing data or penalty grids."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import json,sys,time
import numpy as np
from scipy.io import loadmat
from pipeline import ROOT,OUT,capture,save,verify
import riboflavin_application as protocol
from concomitant_huber.path import _solve_warm
from concomitant_huber.boundary import boundary_solution
from concomitant_huber.qualified_path import accuracy
from concomitant_huber.optimized import solve_warm

CONFIG=ROOT/'analysis/configs/riboflavin-cv-completion.json'
CFG=json.loads(CONFIG.read_text());DEST=OUT/'riboflavin-cv-completion'


def main():
    DEST.mkdir(exist_ok=True)
    original=OUT/'riboflavin-application'
    verify(json.loads((original/'provenance.json').read_text()),source_paths=[
        'analysis/riboflavin_application.py','analysis/configs/riboflavin.json',
        *['src/concomitant_huber/'+x+'.py' for x in ('solver','path','model_selection')]])
    old=json.loads((original/'summary.json').read_text())
    with np.load(original/'data.npz') as archive:data={key:archive[key] for key in archive.files}
    raw=loadmat(ROOT/'sources/data/riboflavinData.mat')['riboData'];X=raw[1:].T;y=raw[0]
    records=[];rho=CFG['rho'];a=CFG['scale_penalty']
    for k in range(CFG['folds']):
        training=data[f'fold{k}_training'];validation=data[f'fold{k}_validation']
        columns=data[f'fold{k}_columns'];xm=data[f'fold{k}_x_mean'];xs=data[f'fold{k}_x_scale']
        ym=float(data[f'fold{k}_y_mean']);ys=float(data[f'fold{k}_y_scale'])
        D=np.asfortranarray((X[training][:,columns]-xm)/xs);z=(y[training]-ym)/ys
        V=(X[validation][:,columns]-xm)/xs
        maximum,initial=protocol.anchor(D,z,True);beta=np.zeros(D.shape[1]);sigma=initial
        fold=[];coefs=[];scales=[]
        for index,fraction in enumerate(data['fractions']):
            lam=float(maximum*fraction);before=next(r for r in old['cv_fits'] if r['fold']==k and r['method']=='joint' and r['index']==index)
            cpu=time.process_time()
            result=_solve_warm(D,z,lam,rho,a,sigma if sigma>0 else initial,True,
                CFG['tolerance'],CFG['max_sweeps'],False,CFG['scale_mm_steps'],beta)
            beta,sigma=result[:2];q=accuracy(D,z,beta,sigma,lam,rho=rho,a=a,estimate_scale=True)
            q.pop('dual_vector');status='positive_scale' if result[4] else 'unresolved'
            cert=None
            if not result[4]:
                cert=boundary_solution(D,z,lam,rho=rho,a=a,intercept=False,tol=CFG['boundary_tolerance'])
                if cert['certified']:
                    beta=cert['coefficients'];sigma=0.;status='boundary_certified'
                    q=dict(objective=cert['objective'],dual_lower_bound=cert['dual'],normalized_gap=cert['relative_gap'],
                           coefficient_kkt=cert['coefficient_kkt'],scale_kkt=cert['scale_kkt'])
                else:
                    # Objective-safeguarded support Newton polishing retains the MM scale update.
                    polished=solve_warm(D,z,lam,rho,a,initial,True,CFG['tolerance'],
                        CFG['max_sweeps'],False,CFG['scale_mm_steps'],beta,
                        CFG['check_every'],CFG['newton_every'])
                    beta,sigma=polished[:2]
                    q=accuracy(D,z,beta,sigma,lam,rho=rho,a=a,estimate_scale=True);q.pop('dual_vector')
                    if polished[4]:status='positive_scale_polished'
            good=status!='unresolved' and q['normalized_gap']<=CFG['gap_tolerance']
            prediction=ym+ys*(V@beta)
            data['joint_cv_loss'][k,index]=float(np.mean((y[validation]-prediction)**2)) if good else np.nan
            row=dict(fold=k,index=index,fraction=float(fraction),penalty=lam,scale=float(sigma),
                original_converged=before['converged'],original_scale=before['scale'],
                iterations=int(result[2]),positive_scale_converged=bool(result[4]),
                status=status,accurate=bool(good),cpu_seconds=time.process_time()-cpu,**q)
            if cert is not None:row['boundary_check']={name:cert[name] for name in ('certified','status','relative_gap') if name in cert}
            fold.append(row);records.append(row);coefs.append(beta.copy());scales.append(sigma)
            print(json.dumps(row),flush=True)
            save(dict(configuration=CFG,records=fold),DEST/f'fold-{k}.json')
        data[f'completed_fold{k}_coefficients']=np.array(coefs);data[f'completed_fold{k}_scales']=np.array(scales)
    summary=dict(configuration=CFG,records=records,accurate_fits=sum(r['accurate'] for r in records),
        original_failed_fits=sum(not r['original_converged'] for r in records),
        completed_grid_positions=int(np.isfinite(data['joint_cv_loss']).all(0).sum()))
    save(summary,DEST/'summary.json');np.savez_compressed(DEST/'data.npz',**data)
    save(capture([DEST/'summary.json',DEST/'data.npz',*DEST.glob('fold-*.json')],
        inputs=[CONFIG,original/'provenance.json',original/'summary.json',original/'data.npz',ROOT/'sources/data/riboflavinData.mat'],
        configuration=CFG,seed=CFG['seed']),DEST/'provenance.json')
    print('COMPLETE',summary['accurate_fits'],summary['completed_grid_positions'],flush=True)

if __name__=='__main__':main()
