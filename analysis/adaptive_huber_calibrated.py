"""Paper-calibrated sparse Adaptive Huber fits on the saved paired designs."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import json,time
import numpy as np
from pipeline import ROOT,OUT,capture,save,verify,digest
from adaptive_huber_calibration import calibrate
import adaptive_huber_highdim as original

CONFIG=ROOT/'analysis/configs/adaptive-huber-calibrated.json'
CFG=json.loads(CONFIG.read_text());DEST=OUT/'adaptive-huber-calibrated'


def main():
    DEST.mkdir(exist_ok=True)
    source=OUT/'adaptive-huber-highdim'
    verify(json.loads((source/'provenance.json').read_text()),source_paths=[
        'analysis/adaptive_huber_highdim.py','analysis/configs/adaptive-huber-highdim.json',
        *['src/concomitant_huber/'+s+'.py' for s in ('solver','optimized','boundary')]])
    reference=json.loads((source/'summary.json').read_text())
    rows=[dict(r,method='joint') for r in reference['results'] if r['method']=='joint']
    records=[];arrays={}
    with np.load(source/'data.npz') as data:
        beta=data['beta0'];arrays['beta0']=beta
        # Warm the shared fixed-scale kernel before timing calibration or fitting.
        original.fit(np.asfortranarray(np.eye(5)),np.arange(5.),.1,1.,1.,'adaptive')
        for rep in range(CFG['replications']):
            tag=f'rep{rep:02d}';X=data[tag+'-X'];y=data[tag+'-y'];testX=data[tag+'-testX']
            folds=[data[tag+f'-fold{k}'] for k in range(CFG['folds'])]
            for mode in CFG['adaptive_calibrations']:
                start=time.process_time()
                scores=np.zeros((len(CFG['threshold_constants']),len(CFG['penalty_constants'])))
                eligible=np.ones_like(scores,dtype=bool)
                for k,validation in enumerate(folds):
                    training=np.setdiff1d(np.arange(len(y)),validation)
                    D=np.asfortranarray(X[training]);z=y[training]
                    for ci,ct in enumerate(CFG['threshold_constants']):
                        for li,cl in enumerate(CFG['penalty_constants']):
                            calibration=calibrate(z,X.shape[1],ct,cl,penalty_scaling=mode)
                            result=original.fit(D,z,calibration['penalty'],calibration['threshold'],1.,'adaptive',cv=True)
                            ok=bool(result[4]);eligible[ci,li]&=ok
                            loss=float(np.sum((y[validation]-X[validation]@result[0])**2))/len(y)
                            scores[ci,li]+=loss
                            records.append(dict(replication=rep,mode=mode,fold=k,c_tau=ct,c_lambda=cl,
                                converged=ok,iterations=int(result[2]),coefficient_residual=float(result[5]),
                                pooled_mse_contribution=loss,**calibration))
                scores[~eligible]=np.inf
                if not np.isfinite(scores).any():raise RuntimeError('No accurate calibration candidate')
                ci,li=np.unravel_index(np.argmin(scores),scores.shape)
                ct=CFG['threshold_constants'][ci];cl=CFG['penalty_constants'][li]
                calibration=calibrate(y,X.shape[1],ct,cl,penalty_scaling=mode)
                tuning=time.process_time()-start;times=[]
                for repeat in range(CFG['timing_repeats']):
                    start=time.process_time()
                    result=original.fit(X,y,calibration['penalty'],calibration['threshold'],1.,'adaptive')
                    times.append(time.process_time()-start)
                    if not result[4] or result[5]>CFG['final_tolerance']:raise RuntimeError('Final calibrated fit not accurate')
                b=result[0];support=abs(b)>CFG['support_tolerance'];truth=beta!=0
                arrays[tag+'-'+mode+'-beta']=b;arrays[tag+'-'+mode+'-cv_losses']=scores
                row=dict(replication=rep,method='adaptive' if mode=='printed' else 'adaptive_reciprocal',
                    calibration=mode,l2_error=float(np.linalg.norm(b-beta)),prediction_mse=float(np.mean((testX@(b-beta))**2)),
                    support=int(sum(support)),true_positives=int(sum(support&truth)),false_positives=int(sum(support&~truth)),
                    cpu_ms=float(1000*np.median(times)),tuning_cpu_ms=1000*tuning,
                    selected_c=ct,selected_c_lambda=cl,penalty=calibration['penalty'],rho=calibration['threshold'],
                    cv_mse=float(scores[ci,li]),coefficient_residual=float(result[5]),scale_residual=None,
                    grid_endpoint=bool(ci in (0,len(CFG['threshold_constants'])-1) or li in (0,len(CFG['penalty_constants'])-1)))
                rows.append(row);print(rep,mode,row['l2_error'],row['support'],flush=True)
    save(dict(configuration=CFG,results=rows,diagnostics=records),DEST/'summary.json')
    np.savez_compressed(DEST/'data.npz',**arrays)
    save(capture([DEST/'summary.json',DEST/'data.npz'],inputs=[CONFIG,source/'provenance.json',source/'summary.json',source/'data.npz',
        ROOT/'sources/adaptive-huber.json',ROOT/'sources/adaptive-huber.pdf',ROOT/'sources/ilamm-reference.json'],
        configuration=CFG,seed=CFG['seed']),DEST/'provenance.json')


if __name__=='__main__':main()
