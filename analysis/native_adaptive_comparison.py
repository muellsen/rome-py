"""Ten paired datasets: native authors' Adaptive Huber and Concomitant CD."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import json,sys,subprocess,time,shutil
import numpy as np
from scipy.optimize import brentq
from pipeline import ROOT,OUT,capture,save,verify,digest
sys.path.insert(0,str(ROOT/'src'))
from concomitant_huber.optimized import solve_warm
from concomitant_huber.boundary import boundary_solution
from concomitant_huber.qualified_path import accuracy
from native_ilamm_pilot import diagnostics

CONFIG=ROOT/'analysis/configs/native-adaptive-comparison.json'
CFG=json.loads(CONFIG.read_text());DEST=OUT/'native-adaptive-comparison'
SOURCE_FILES=['analysis/native_adaptive_comparison.py','analysis/native_adaptive_comparison.R',
              'analysis/configs/native-adaptive-comparison.json','analysis/native_ilamm_pilot.py',
              *['src/concomitant_huber/'+s+'.py' for s in ('optimized','boundary','solver','qualified_path')]]


def null_anchor(X,y):
    rho=CFG['rho'];a=CFG['scale_penalty']
    lower=np.finfo(float).tiny**.25;upper=max(float(np.max(abs(y))),1.)
    sigma=brentq(lambda s:.5*np.mean(np.minimum((y/s)**2,rho*rho))-a,lower,upper)
    score=np.sign(y)*np.minimum(abs(y)/sigma,rho)
    return float(np.max(abs(X.T@score))/len(y)),float(sigma)


def joint_fit(X,y,lam,sigma,beta,tol):
    rho=CFG['rho'];a=CFG['scale_penalty']
    result=solve_warm(X,y,lam,rho,a,sigma,True,tol,CFG['joint_max_sweeps'],False,
        CFG['joint_scale_mm_steps'],beta,CFG['joint_check_every'],CFG['joint_newton_every'])
    b,s=result[:2];status='positive_scale';iterations=int(result[2])
    if not result[4]:
        cert=boundary_solution(X,y,lam,rho=rho,a=a,intercept=False,tol=tol)
        if cert['certified']:
            return cert['coefficients'],0.,dict(status='boundary_certified',iterations=iterations,
                objective=cert['objective'],normalized_gap=cert['relative_gap'],
                coefficient_kkt=cert['coefficient_kkt'],scale_kkt=cert['scale_kkt'],dual_vector=cert['dual_vector'])
        _,initial=null_anchor(X,y)
        result=solve_warm(X,y,lam,rho,a,initial,True,tol,CFG['joint_refinement_max_sweeps'],False,
            CFG['joint_scale_mm_steps'],b,CFG['joint_check_every'],CFG['joint_refinement_newton_every'])
        b,s=result[:2];iterations+=int(result[2]);status='positive_scale_refined'
        if not result[4]:raise RuntimeError('Unresolved concomitant fit at penalty '+str(lam))
    q=accuracy(X,y,b,s,lam,rho=rho,a=a,estimate_scale=True)
    if max(q['coefficient_kkt'],q['scale_kkt'])>tol:raise RuntimeError('Concomitant KKT audit failed')
    return b,float(s),dict(status=status,iterations=iterations,**q)


def joint_cv(X,y,folds):
    fractions=np.geomspace(1.,CFG['joint_minimum_fraction'],CFG['joint_penalty_points'])
    losses=np.zeros(len(fractions));records=[];coefficients=[];scales=[]
    for k,validation in enumerate(folds):
        training=np.setdiff1d(np.arange(len(y)),validation);D=np.asfortranarray(X[training]);z=y[training]
        maximum,sigma=null_anchor(D,z);b=np.zeros(X.shape[1]);boundary=None
        fold_b=[];fold_s=[]
        for index,fraction in enumerate(fractions):
            lam=float(maximum*fraction)
            if boundary is not None:
                b=boundary['beta'];sigma=0.;v=boundary['dual']*(lam/boundary['penalty'])
                primal=CFG['rho']*np.mean(abs(z-D@b))+lam*sum(abs(b));dual=float(z@v/len(z))
                gap=abs(primal-dual)/max(1.,abs(primal))
                if gap>CFG['joint_cv_tolerance']:raise RuntimeError('Boundary continuation failed')
                q=dict(status='boundary_continued',iterations=0,objective=float(primal),normalized_gap=float(gap),coefficient_kkt=0.,scale_kkt=0.)
            else:
                b,sigma,q=joint_fit(D,z,lam,sigma,b,CFG['joint_cv_tolerance'])
                if sigma==0 and np.max(abs(z-D@b))<=CFG['interpolation_tolerance']:
                    boundary=dict(beta=b.copy(),dual=q['dual_vector'].copy(),penalty=lam)
                q.pop('dual_vector',None)
            losses[index]+=np.sum((y[validation]-X[validation]@b)**2)/len(y)
            records.append(dict(fold=k,index=index,penalty=lam,scale=sigma,**q));fold_b.append(b.copy());fold_s.append(sigma)
        coefficients.append(np.array(fold_b));scales.append(fold_s)
    return fractions,losses,records,np.array(coefficients),np.array(scales)


def metrics(beta,truth,testX):
    selected=abs(beta)>CFG['support_tolerance'];active=truth!=0
    return dict(l2_error=float(np.linalg.norm(beta-truth)),prediction_mse=float(np.mean((testX@(beta-truth))**2)),
        support=int(selected.sum()),true_positives=int(sum(selected&active)),false_positives=int(sum(selected&~active)))


def run_case(rep,X,y,truth,testX,source,install):
    folder=DEST/f'rep{rep:02d}';folder.mkdir(exist_ok=True)
    manifest=folder/'provenance.json'
    if manifest.exists():
        verify(json.loads(manifest.read_text()),source_paths=SOURCE_FILES)
        return json.loads((folder/'summary.json').read_text())
    np.asarray(X,dtype='<f8').ravel(order='F').tofile(folder/'X.bin');np.asarray(y,dtype='<f8').tofile(folder/'y.bin')
    save(dict(n=len(y),p=X.shape[1]),folder/'input.json');extra=[]
    pilot=OUT/'native-ilamm-pilot'
    if rep==0 and CFG['reuse_verified_pilot']:
        verify(json.loads((pilot/'provenance.json').read_text()),source_paths=['analysis/native_ilamm_pilot.py','analysis/native_ilamm_pilot.R','analysis/configs/native-ilamm-pilot.json'])
        native=json.loads((pilot/'native.json').read_text())
        keys=['folds','native_penalty','native_penalty_points','native_threshold_points','native_cv_tolerance','native_cv_max_iterations',
              'native_fit_tolerance','native_fit_max_iterations','timing_repeats','phi0','gamma','intercept']
        if any(native['configuration'][key]!=CFG[key] for key in keys):raise RuntimeError('Pilot settings differ')
        if digest(pilot/'X.bin')!=digest(folder/'X.bin') or digest(pilot/'y.bin')!=digest(folder/'y.bin'):raise RuntimeError('Pilot data differ')
        shutil.copyfile(pilot/'native.json',folder/'native.json');extra=[pilot/'provenance.json']
    else:
        print('Native CV',rep,'started',flush=True)
        subprocess.run(['Rscript','--vanilla',str(ROOT/'analysis/native_adaptive_comparison.R'),str(ROOT),str(folder)],check=True,cwd=ROOT)
        native=json.loads((folder/'native.json').read_text())
    ids=np.array(native['fold_id'],int);n=len(y);size=n//CFG['folds']
    expected=np.minimum(np.arange(n)//size+1,CFG['folds'])
    if not np.array_equal(ids,expected):raise RuntimeError('Native folds differ from declared folds')
    folds=[np.flatnonzero(ids==k+1) for k in range(CFG['folds'])]
    beta_native=np.array(native['beta'][1:]);lam=native['penalty'];tau=native['threshold']
    ref=solve_warm(X,y,lam,tau,1.,1.,False,CFG['reference_tolerance'],CFG['reference_max_sweeps'],False,1,
                   np.zeros(X.shape[1]),CFG['joint_check_every'],0)
    if not ref[4]:raise RuntimeError('Native fixed-threshold reference did not converge')
    native_quality=diagnostics(X,y,beta_native,lam,tau);refq=diagnostics(X,y,ref[0],lam,tau)
    objective_gap=abs(native_quality['objective']-refq['objective'])/max(1.,abs(refq['objective']))
    if native_quality['coefficient_kkt']>CFG['coefficient_kkt_tolerance'] or objective_gap>CFG['objective_gap_tolerance']:
        raise RuntimeError('Native selected fit fails final accuracy checks')
    rows=[dict(replication=rep,method='adaptive',penalty=lam,rho=tau,scale=None,
        cpu_ms=float(1000*np.median(native['final_fit_cpu_seconds'])),
        tuning_cpu_ms=1000*native['cv_including_refit_cpu_seconds'],
        coefficient_residual=native_quality['coefficient_kkt'],relative_objective_difference=objective_gap,
        maximum_reference_beta_difference=float(max(abs(beta_native-ref[0]))),**metrics(beta_native,truth,testX))]
    print('Concomitant CV',rep,'started',flush=True)
    start=time.process_time();fractions,losses,records,fold_b,fold_s=joint_cv(X,y,folds)
    index=int(losses.argmin());maximum,initial=null_anchor(X,y);penalty=float(maximum*fractions[index])
    # Include the initial selected refit in selection time, matching native CV timing.
    b,s,q=joint_fit(X,y,penalty,initial,np.zeros(X.shape[1]),CFG['joint_fit_tolerance'])
    tuning=time.process_time()-start;times=[]
    for repeat in range(CFG['timing_repeats']):
        start=time.process_time();b,s,q=joint_fit(X,y,penalty,initial,np.zeros(X.shape[1]),CFG['joint_fit_tolerance']);times.append(time.process_time()-start)
    q.pop('dual_vector',None)
    if q['normalized_gap']>CFG['objective_gap_tolerance']:raise RuntimeError('Selected concomitant primal-dual gap fails')
    rows.append(dict(replication=rep,method='joint',penalty=penalty,rho=CFG['rho'],scale=s,
        fraction=float(fractions[index]),cv_mse=float(losses[index]),cpu_ms=float(1000*np.median(times)),tuning_cpu_ms=1000*tuning,
        coefficient_residual=q['coefficient_kkt'],scale_residual=q['scale_kkt'],normalized_gap=q['normalized_gap'],**metrics(b,truth,testX)))
    arrays=dict(native_beta=beta_native,joint_beta=b,joint_scale=np.array(s),native_reference_beta=ref[0],
                fractions=fractions,joint_cv_losses=losses,fold_id=ids,joint_fold_coefficients=fold_b,joint_fold_scales=fold_s)
    np.savez_compressed(folder/'solutions.npz',**arrays)
    result=dict(configuration=CFG,results=rows,diagnostics=records,native_reused_from_pilot=bool(extra),
        timing_definition='Native and concomitant selection CPU includes an initial selected refit. Separate final-fit CPU is median of five cold starts. Compilation, R startup, file transfer and independent native audit excluded. Concomitant internal accuracy checks and certified LAD computations included.')
    save(result,folder/'summary.json')
    outputs=[folder/name for name in ('summary.json','native.json','solutions.npz','input.json')]
    save(capture(outputs,inputs=[CONFIG,install,source/'provenance.json',source/'data.npz',ROOT/'sources/ilamm-reference.json',*extra],configuration=CFG,seed=CFG['seed']),manifest)
    print('Completed paired dataset',rep,[(r['method'],r['l2_error'],r['cpu_ms'],r['tuning_cpu_ms']/1000) for r in rows],flush=True)
    return result


def main():
    DEST.mkdir(exist_ok=True);source=OUT/'adaptive-huber-highdim';install=OUT/'ilamm-install.provenance.json'
    verify(json.loads(install.read_text()),source_paths=['analysis/install_ilamm_reference.py','analysis/fetch_ilamm_reference.py','sources/ilamm-reference.json'])
    verify(json.loads((source/'provenance.json').read_text()),source_paths=['analysis/adaptive_huber_highdim.py','analysis/configs/adaptive-huber-highdim.json',
        *['src/concomitant_huber/'+name+'.py' for name in ('solver','optimized','boundary')]])
    warm=np.asfortranarray(np.eye(4));joint_fit(warm,np.arange(4.),1.,1.,np.zeros(4),CFG['joint_cv_tolerance'])
    cases=[]
    with np.load(source/'data.npz') as data:
        for rep in range(CFG['replications']):
            tag=f'rep{rep:02d}'
            cases.append(run_case(rep,np.asfortranarray(data[tag+'-X']),data[tag+'-y'],data['beta0'],data[tag+'-testX'],source,install))
    result=dict(configuration=CFG,results=[r for c in cases for r in c['results']],diagnostics=[r for c in cases for r in c['diagnostics']],
        native_revision=json.loads((ROOT/'sources/ilamm-reference.json').read_text())['commit'],
        timing_definition=cases[0]['timing_definition'],complete=True)
    save(result,DEST/'summary.json')
    np.savez_compressed(DEST/'data.npz',**{f'rep{rep:02d}-'+key:values[key] for rep in range(CFG['replications'])
        for values in [np.load(DEST/f'rep{rep:02d}/solutions.npz')] for key in values.files})
    outputs=[DEST/'summary.json',DEST/'data.npz'];inputs=[CONFIG,*[DEST/f'rep{rep:02d}/provenance.json' for rep in range(CFG['replications'])]]
    save(capture(outputs,inputs=inputs,configuration=CFG,seed=CFG['seed']),DEST/'provenance.json')
    print('All ten paired datasets complete',flush=True)

if __name__=='__main__':main()
