"""Adaptive Huber with I-LAMM default grids and shared training-only CV."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import json,time
import numpy as np
from pipeline import ROOT,OUT,capture,save,verify
import adaptive_huber_highdim as reference

CONFIG=ROOT/'analysis/configs/adaptive-huber-software.json'
CFG=json.loads(CONFIG.read_text());DEST=OUT/'adaptive-huber-software'


def penalty_grid(X,y):
    # The native code includes its intercept slot even when its coefficient is fixed at zero.
    maximum=max(float(np.max(abs(X.T@y))),abs(float(np.sum(y))))/len(y)
    return np.geomspace(CFG['software_penalty_min_fraction']*maximum,maximum,
                        CFG['software_penalty_points'])


def contiguous_folds(n):
    size=n//CFG['software_preliminary_folds']
    return [np.arange(k*size,(k+1)*size if k<CFG['software_preliminary_folds']-1 else n)
            for k in range(CFG['software_preliminary_folds'])]


def fit(X,y,lam,rho,beta=None,cv=True):
    return reference.fit(X,y,float(lam),float(rho),1.,'adaptive',beta,cv=cv)


def grids(X,y):
    penalties=penalty_grid(X,y);folds=contiguous_folds(len(y));scores=np.zeros(len(penalties))
    eligible=np.ones(len(penalties),dtype=bool);checks=[]
    for k,validation in enumerate(folds):
        training=np.setdiff1d(np.arange(len(y)),validation)
        D=np.asfortranarray(X[training]);z=y[training];b=np.zeros(X.shape[1])
        # A least-squares descent from zero has ||residual||_2 <= ||y||_2.
        quadratic_threshold=max(float(np.linalg.norm(z)),1.)
        for j in reversed(range(len(penalties))):
            result=fit(D,z,penalties[j],quadratic_threshold,b)
            eligible[j]&=bool(result[4])
            checks.append(dict(fold=k,penalty_index=j,converged=bool(result[4]),
                               coefficient_residual=float(result[5]),iterations=int(result[2])))
            b=result[0];scores[j]+=float(np.sum((y[validation]-X[validation]@b)**2))/len(y)
    scores[~eligible]=np.inf
    if not np.isfinite(scores).any():raise RuntimeError('No accurate preliminary Lasso CV candidate')
    selected=int(np.argmin(scores))
    preliminary=fit(X,y,penalties[selected],max(float(np.linalg.norm(y)),1.))
    if not preliminary[4]:raise RuntimeError('Preliminary Lasso refit failed its coefficient tolerance')
    residual=y-X@preliminary[0]
    mad=float(np.median(abs(residual-np.median(residual)))/CFG['mad_normalizer'])
    thresholds=mad*np.sqrt(len(y)/np.log(len(y)*X.shape[1]))*np.array(CFG['software_threshold_factors'])
    if np.any(thresholds<=0):raise RuntimeError('Nonpositive software threshold grid')
    return penalties,thresholds,dict(preliminary_index=selected,preliminary_penalty=float(penalties[selected]),
        residual_mad=mad,preliminary_cv_mse=scores.tolist(),penalties=penalties.tolist(),thresholds=thresholds.tolist(),
        preliminary_coefficient_residual=float(preliminary[5]),preliminary_checks=checks)


def main():
    DEST.mkdir(exist_ok=True);source=OUT/'adaptive-huber-highdim'
    verify(json.loads((source/'provenance.json').read_text()),source_paths=[
        'analysis/adaptive_huber_highdim.py','analysis/configs/adaptive-huber-highdim.json',
        *['src/concomitant_huber/'+name+'.py' for name in ('solver','optimized','boundary')]])
    old=json.loads((source/'summary.json').read_text())
    rows=[dict(r) for r in old['results'] if r['method']=='joint'];diagnostics=[];calibrations=[]
    arrays={}
    fit(np.asfortranarray(np.eye(5)),np.arange(5.),.1,10.,cv=True)
    with np.load(source/'data.npz') as data:
        beta=data['beta0'];arrays['beta0']=beta
        for rep in range(CFG['replications']):
            checkpoint=DEST/f'rep{rep:02d}.json';binary=checkpoint.with_suffix('.npz')
            if checkpoint.exists():
                saved=json.loads(checkpoint.read_text())
                if saved['configuration']!=CFG:raise ValueError('Software-grid configuration mismatch')
                rows.append(saved['row']);diagnostics+=saved['diagnostics'];calibrations+=saved['calibrations']
                with np.load(binary) as previous:arrays.update({key:previous[key] for key in previous.files})
                continue
            tag=f'rep{rep:02d}';X=data[tag+'-X'];y=data[tag+'-y'];testX=data[tag+'-testX']
            folds=[data[tag+f'-fold{k}'] for k in range(CFG['folds'])]
            start=time.process_time();scores=np.zeros((CFG['software_penalty_points'],len(CFG['software_threshold_factors'])))
            eligible=np.ones_like(scores,dtype=bool);current=[];grid_records=[]
            for k,validation in enumerate(folds):
                training=np.setdiff1d(np.arange(len(y)),validation)
                D=np.asfortranarray(X[training]);z=y[training]
                penalties,thresholds,record=grids(D,z);grid_records.append(dict(replication=rep,fold=k,**record))
                for ti,tau in enumerate(thresholds):
                    b=np.zeros(X.shape[1])
                    for li in reversed(range(len(penalties))):
                        result=fit(D,z,penalties[li],tau,b);b=result[0];ok=bool(result[4])
                        eligible[li,ti]&=ok
                        loss=float(np.sum((y[validation]-X[validation]@b)**2))/len(y)
                        scores[li,ti]+=loss
                        current.append(dict(replication=rep,fold=k,penalty_index=li,threshold_index=ti,
                            penalty=float(penalties[li]),threshold=float(tau),converged=ok,
                            iterations=int(result[2]),coefficient_residual=float(result[5]),mse_contribution=loss))
                print('Software-grid CV',rep,k+1,flush=True)
            scores[~eligible]=np.inf
            if not np.isfinite(scores).any():raise RuntimeError('No accurate software-grid candidate')
            li,ti=np.unravel_index(np.argmin(scores.ravel(order='F')),scores.shape,order='F')
            penalties,thresholds,record=grids(X,y);grid_records.append(dict(replication=rep,fold='refit',**record))
            lam,tau=float(penalties[li]),float(thresholds[ti]);tuning=time.process_time()-start;times=[]
            for repeat in range(CFG['timing_repeats']):
                start=time.process_time();result=fit(X,y,lam,tau,cv=False);times.append(time.process_time()-start)
                if not result[4]:raise RuntimeError('Software-grid final fit not accurate')
            b=result[0];support=abs(b)>CFG['support_tolerance'];truth=beta!=0
            row=dict(replication=rep,method='adaptive',l2_error=float(np.linalg.norm(b-beta)),
                prediction_mse=float(np.mean((testX@(b-beta))**2)),support=int(sum(support)),
                true_positives=int(sum(support&truth)),false_positives=int(sum(support&~truth)),
                cpu_ms=float(1000*np.median(times)),tuning_cpu_ms=1000*tuning,penalty=lam,rho=tau,
                penalty_index=int(li),threshold_index=int(ti),threshold_factor=CFG['software_threshold_factors'][ti],
                cv_mse=float(scores[li,ti]),coefficient_residual=float(result[5]),scale_residual=None,
                grid_endpoint=bool(li in (0,len(penalties)-1) or ti in (0,len(thresholds)-1)))
            local={tag+'-beta':b,tag+'-cv_mse':scores};np.savez_compressed(binary,**local);arrays.update(local)
            save(dict(configuration=CFG,row=row,diagnostics=current,calibrations=grid_records),checkpoint)
            rows.append(row);diagnostics+=current;calibrations+=grid_records
            print('Software-grid result',row,flush=True)
    save(dict(configuration=CFG,results=rows,diagnostics=diagnostics,calibrations=calibrations),DEST/'summary.json')
    np.savez_compressed(DEST/'data.npz',**arrays)
    save(capture([DEST/'summary.json',DEST/'data.npz'],inputs=[CONFIG,source/'provenance.json',source/'summary.json',source/'data.npz',
        ROOT/'sources/ilamm-reference.json',ROOT/'sources/ilamm-reference.tar.gz'],configuration=CFG,seed=CFG['seed']),DEST/'provenance.json')


if __name__=='__main__':main()
