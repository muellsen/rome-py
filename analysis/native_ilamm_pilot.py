"""One-dataset native author-code integration check, not a manuscript benchmark."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import json,sys,subprocess,time
import numpy as np
from pipeline import ROOT,OUT,capture,save,verify
sys.path.insert(0,str(ROOT/'src'))
from concomitant_huber.optimized import solve_warm

CONFIG=ROOT/'analysis/configs/native-ilamm-pilot.json'
CFG=json.loads(CONFIG.read_text());DEST=OUT/'native-ilamm-pilot'


def diagnostics(X,y,beta,lam,tau):
    residual=y-X@beta
    score=np.sign(residual)*np.minimum(abs(residual),tau)
    gradient=-(X.T@score)/len(y)
    nonzero=beta!=0
    error=np.where(nonzero,abs(gradient+lam*np.sign(beta)),np.maximum(abs(gradient)-lam,0.))
    loss=np.where(abs(residual)<=tau,.5*residual**2,tau*abs(residual)-.5*tau**2)
    return dict(objective=float(np.mean(loss)+lam*sum(abs(beta))),coefficient_kkt=float(max(error)))


def main():
    DEST.mkdir(exist_ok=True)
    install=OUT/'ilamm-install.provenance.json'
    verify(json.loads(install.read_text()),source_paths=['analysis/install_ilamm_reference.py','analysis/fetch_ilamm_reference.py','sources/ilamm-reference.json'])
    source=OUT/'adaptive-huber-highdim'
    verify(json.loads((source/'provenance.json').read_text()),source_paths=[
        'analysis/adaptive_huber_highdim.py','analysis/configs/adaptive-huber-highdim.json',
        *['src/concomitant_huber/'+name+'.py' for name in ('solver','optimized','boundary')]])
    with np.load(source/'data.npz') as data:
        tag=f"rep{CFG['replication']:02d}";X=np.asfortranarray(data[tag+'-X']);y=data[tag+'-y'];truth=data['beta0'];testX=data[tag+'-testX']
    np.asarray(X,dtype='<f8').ravel(order='F').tofile(DEST/'X.bin');np.asarray(y,dtype='<f8').tofile(DEST/'y.bin')
    save(dict(n=len(y),p=X.shape[1]),DEST/'input.json')
    print('Running unchanged authors\' native CV and refits',flush=True)
    subprocess.run(['Rscript','--vanilla',str(ROOT/'analysis/native_ilamm_pilot.R'),str(ROOT),str(DEST)],cwd=ROOT,check=True)
    native=json.loads((DEST/'native.json').read_text())
    beta=np.array(native['beta'][1:]);lam=native['penalty'];tau=native['threshold']
    reference=solve_warm(X,y,lam,tau,1.,1.,False,CFG['python_tolerance'],CFG['python_max_sweeps'],False,1,np.zeros(X.shape[1]),5,0)
    if not reference[4]:raise RuntimeError('Independent fixed-threshold reference did not converge')
    q=diagnostics(X,y,beta,lam,tau);ref=diagnostics(X,y,reference[0],lam,tau)
    gap=abs(q['objective']-ref['objective'])/max(1.,abs(ref['objective']))
    result=dict(configuration=CFG,author_revision=json.loads((ROOT/'sources/ilamm-reference.json').read_text())['commit'],
        penalty=lam,threshold=tau,native_final=q,python_reference=ref,relative_objective_difference=gap,
        maximum_coefficient_difference=float(max(abs(beta-reference[0]))),
        coefficient_l2_error=float(np.linalg.norm(beta-truth)),prediction_mse=float(np.mean((testX@(beta-truth))**2)),
        support=int(sum(abs(beta)>CFG['support_tolerance'])),
        final_fit_cpu_ms=float(1000*np.median(native['final_fit_cpu_seconds'])),
        cv_including_refit_cpu_seconds=native['cv_including_refit_cpu_seconds'],
        qualified=bool(gap<=CFG['objective_gap_tolerance'] and q['coefficient_kkt']<=CFG['coefficient_kkt_tolerance']),
        timing_definition='Native R function CPU. Compilation, R startup, input serialization and independent checks excluded. CV time includes preliminary calibration and its final refit. Final high-accuracy refit timed separately.',
        comparison_scope='Fixed-threshold coefficient agreement validates integration only. Adaptive Huber and Concomitant CD are different estimators.')
    save(result,DEST/'summary.json');np.savez_compressed(DEST/'solutions.npz',native_beta=beta,python_beta=reference[0])
    outputs=[DEST/name for name in ('native.json','summary.json','solutions.npz','input.json')]
    save(capture(outputs,inputs=[CONFIG,install,source/'provenance.json',source/'data.npz',ROOT/'analysis/native_ilamm_pilot.R',ROOT/'sources/ilamm-reference.json'],configuration=CFG,seed=CFG['seed']),DEST/'provenance.json')
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
