"""Small Section 6.1 statistical comparison from Sun, Zhou and Fan (2020)."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import json,sys,time
import numpy as np
from pipeline import ROOT,OUT,capture,save,verify
sys.path.insert(0,str(ROOT/'src'))
from concomitant_huber.solver import _solve,_diagnostics
CONFIG=ROOT/'analysis/configs/adaptive-huber-example.json'
CFG=json.loads(CONFIG.read_text())
DEST=OUT/'adaptive-huber-example'


def threshold(y,c):
    return float(c*np.std(y)*np.sqrt(len(y)/np.log(len(y))))


def huber(X,y,tau=None):
    joint=tau is None
    rho=CFG['rho'] if joint else tau
    initial=float(np.std(y)) if joint else 1.
    result=_solve(np.asfortranarray(X),np.asarray(y),CFG['penalty'],rho,CFG['a'],initial,
                  joint,CFG['tolerance'],CFG['max_sweeps'],CFG['intercept'],CFG['scale_mm_steps'])
    if not result[4]:raise RuntimeError('Huber fit did not meet its optimality tolerance')
    return result


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    registry=ROOT/'sources/adaptive-huber.json'
    metadata=json.loads(registry.read_text())
    from pipeline import digest
    if digest(ROOT/metadata['path'])!=metadata['sha256']:raise ValueError('Reference paper checksum changed')
    rng=np.random.default_rng(CFG['seed']);beta=np.array(CFG['beta0'],float)
    # Warm numerical routines before measuring any fitting or tuning.
    warmX=np.asfortranarray(rng.normal(size=(CFG['n'],CFG['p'])))
    warmy=warmX@beta+rng.normal(size=CFG['n'])
    huber(warmX,warmy);huber(warmX,warmy,tau=CFG['rho']);np.linalg.lstsq(warmX,warmy,rcond=None)
    rows=[];arrays={}
    for noise in CFG['noise']:
        for replication in range(CFG['replications']):
            X=np.asfortranarray(rng.normal(size=(CFG['n'],CFG['p'])))
            if noise=='Gaussian':error=CFG['normal_sd']*rng.normal(size=CFG['n'])
            elif noise=='Student t':error=rng.standard_t(CFG['student_df'],size=CFG['n'])
            else:error=rng.lognormal(CFG['lognormal_log_mean'],CFG['lognormal_log_sd'],size=CFG['n'])
            y=X@beta+error
            folds=np.array_split(rng.permutation(len(y)),CFG['folds'])
            start=time.process_time();loss=[]
            for c in CFG['threshold_constants']:
                total=0.
                for validation in folds:
                    training=np.setdiff1d(np.arange(len(y)),validation)
                    fitted=huber(X[training],y[training],threshold(y[training],c))
                    total+=float(np.sum((y[validation]-X[validation]@fitted[0])**2))
                loss.append(total/len(y))
            c=float(CFG['threshold_constants'][int(np.argmin(loss))])
            tau=threshold(y,c);tuning_cpu=time.process_time()-start
            tag=noise.replace(' ','-')+f'-{replication:02d}'
            arrays[tag+'-X']=X;arrays[tag+'-y']=y
            for method in ('adaptive','joint','ols'):
                times=[]
                for repeat in range(CFG['timing_repeats']):
                    start=time.process_time()
                    if method=='ols':
                        coef=np.linalg.lstsq(X,y,rcond=None)[0];scale=None
                    else:
                        fitted=huber(X,y,tau if method=='adaptive' else None);coef,scale=fitted[:2]
                    times.append(time.process_time()-start)
                arrays[tag+'-'+method]=coef.copy()
                if method!='ols':
                    rb,rs=_diagnostics(X,y-X@coef,coef,scale,tau if method=='adaptive' else CFG['rho'],CFG['a'],0.,False)
                    if rb>CFG['tolerance'] or (method=='joint' and rs>CFG['tolerance']):raise RuntimeError('Independent stationarity check failed')
                rows.append(dict(noise=noise,replication=replication,method=method,
                    l2_error=float(np.linalg.norm(coef-beta)),cpu_ms=float(1000*np.median(times)),
                    tuning_cpu_ms=1000*tuning_cpu if method=='adaptive' else 0.,
                    tau=tau if method=='adaptive' else (CFG['rho']*float(scale) if method=='joint' else None),
                    scale=float(scale) if method=='joint' else None,
                    selected_c=c if method=='adaptive' else None,
                    cv_losses=loss if method=='adaptive' else None))
        print('Completed:',noise,flush=True)
    save(dict(configuration=CFG,results=rows),DEST/'summary.json')
    np.savez_compressed(DEST/'data.npz',**arrays)
    save(capture([DEST/'summary.json',DEST/'data.npz'],inputs=[CONFIG,registry,ROOT/metadata['path']],
         configuration=CFG,seed=CFG['seed']),DEST/'provenance.json')
    for noise in CFG['noise']:
        print(noise,[(method,float(np.mean([r['l2_error'] for r in rows if r['noise']==noise and r['method']==method]))) for method in ['adaptive','joint','ols']],flush=True)


if __name__=='__main__':main()
