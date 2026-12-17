"""Training-only CV and common-objective CD/AMP comparison on riboflavin.

This experiment replaces the old separate prediction and preset-penalty AMP
examples. Archived results and solver sources remain unchanged.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import importlib.util,json,sys,time
import numpy as np
from scipy.io import loadmat
from scipy.optimize import brentq
from pipeline import ROOT,OUT,capture,save,digest
sys.path.insert(0,str(ROOT/'src'))
from concomitant_huber.model_selection import low_correlation_columns
from concomitant_huber.solver import _diagnostics,_objective
from concomitant_huber.path import _solve_warm

CONFIG_PATH=ROOT/'analysis/configs/riboflavin.json'
CFG=json.loads(CONFIG_PATH.read_text())
DEST=OUT/'riboflavin-application'


def transform(X,y,indices):
    columns=low_correlation_columns(X[indices],CFG['retained_genes'])
    mean=X[indices][:,columns].mean(0)
    sd=X[indices][:,columns].std(0);sd[sd==0]=1
    ym=float(y[indices].mean());ys=float(y[indices].std(ddof=1))
    return columns,mean,sd,ym,ys


def apply(X,y,indices,t):
    columns,mean,sd,ym,ys=t
    return np.asfortranarray((X[indices][:,columns]-mean)/sd),(y[indices]-ym)/ys


def anchor(X,y,joint):
    rho=CFG['rho'];a=CFG['scale_penalty']
    sigma=brentq(lambda s:.5*np.mean(np.minimum((y/s)**2,rho*rho))-a,
                 CFG['root_lower'],CFG['root_upper'],xtol=CFG['root_tolerance']) if joint else 1.
    score=np.sign(y)*np.minimum(abs(y)/sigma,rho)
    return float(max(abs(X.T@score))/len(y)),float(sigma)


def solve(X,y,lam,sigma,joint,beta=None,cv=False):
    return _solve_warm(X,y,lam,CFG['rho'],CFG['scale_penalty'],sigma,joint,
                  CFG['cv_tolerance'] if cv else CFG['fit_tolerance'],
                  CFG['cv_max_sweeps'] if cv else CFG['fit_max_sweeps'],False,
                  CFG['scale_mm_steps'],np.zeros(X.shape[1]) if beta is None else beta)


def quality(X,y,b,s,lam,joint,target=None):
    rb,rs=_diagnostics(X,y-X@b,b,s,CFG['rho'],CFG['scale_penalty'],lam,False)
    value=float(_objective(y-X@b,b,s,CFG['rho'],CFG['scale_penalty'],lam,False))
    gap=0. if target is None else abs(value-target)/max(1.,abs(target))
    ok=rb<=CFG['coefficient_and_scale_tolerance'] and (not joint or rs<=CFG['coefficient_and_scale_tolerance']) and gap<=CFG['objective_tolerance']
    return dict(coefficient_residual=float(rb),scale_residual=float(rs),objective=value,
                relative_objective_difference=float(gap),accurate=bool(ok))


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    source=ROOT/'sources/amp-aistats2027/perspective_huber_ramp_solver.py'
    registry=json.loads((ROOT/'sources/amp-reference.json').read_text())
    expected=next(r['sha256'] for r in registry['files'] if r['path']==str(source.relative_to(ROOT)))
    if digest(source)!=expected:raise ValueError('AMP source differs from the recorded reference')
    spec=importlib.util.spec_from_file_location('riboflavin_reference_amp',source)
    ramp=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ramp;spec.loader.exec_module(ramp)
    data=loadmat(ROOT/'sources/data/riboflavinData.mat');raw=data['riboData'];X=raw[1:].T;y=raw[0]
    rng=np.random.default_rng(CFG['seed']);perm=rng.permutation(len(y))
    train=np.sort(perm[:CFG['training_size']]);test=np.sort(perm[CFG['training_size']:])
    folds=[np.sort(v) for v in np.array_split(rng.permutation(train),CFG['folds'])]
    fractions=np.exp(np.linspace(0,np.log(CFG['minimum_fraction']),CFG['path_length']))
    losses={m:np.full((CFG['folds'],len(fractions)),np.nan) for m in ('fixed','joint')}
    stored=dict(train=train,test=test,fractions=fractions);cv_records=[]
    # Compile outside CV measurements and final timers.
    solve(np.asfortranarray(np.eye(4)),np.arange(4.),.5,1.,True,cv=True)
    for k,validation in enumerate(folds):
        fitting=np.setdiff1d(train,validation)
        t=transform(X,y,fitting);D,z=apply(X,y,fitting,t);V,_=apply(X,y,validation,t)
        stored[f'fold{k}_columns']=t[0];stored[f'fold{k}_x_mean']=t[1];stored[f'fold{k}_x_scale']=t[2];stored[f'fold{k}_y_mean']=np.array(t[3]);stored[f'fold{k}_y_scale']=np.array(t[4]);stored[f'fold{k}_training']=fitting;stored[f'fold{k}_validation']=validation
        for method in losses:
            joint=method=='joint';maximum,sigma=anchor(D,z,joint);b=np.zeros(D.shape[1])
            for ell,fraction in enumerate(fractions):
                result=solve(D,z,maximum*fraction,sigma,joint,b,cv=True)
                b,sigma=result[:2]
                cv_records.append(dict(fold=k,method=method,index=ell,penalty=float(maximum*fraction),
                    scale=float(sigma),iterations=int(result[2]),converged=bool(result[4]),
                    coefficient_residual=float(result[5]),scale_residual=float(result[6])))
                if result[4] and (not joint or sigma>0):
                    prediction=t[3]+t[4]*(V@b)
                    losses[method][k,ell]=float(np.mean((y[validation]-prediction)**2))
            print('CV fold',k,method,'complete',flush=True)
    t=transform(X,y,train);D,z=apply(X,y,train,t);V,_=apply(X,y,test,t)
    n,p=D.shape;stored.update(X=D,y=z,test_X=V,test_y=y[test],columns=t[0],x_mean=t[1],x_scale=t[2],y_mean=np.array(t[3]),y_scale=np.array(t[4]))
    selection={};solutions={};candidate_records=[]
    amp_design=D/np.sqrt(n)
    def amp(lam,omega):
        B,h=ramp.run_perspective_huber_ramp(amp_design,z,lam=lam*np.sqrt(n),omega=omega,
          iterations=CFG['amp_max_iterations'],a=CFG['scale_penalty'],params=ramp.HuberSpec(c=CFG['rho']),
          convergence=ramp.SolverConvergence(max_iterations=CFG['amp_max_iterations'],
              beta_tol=CFG['amp_beta_tolerance'],calibration_tol=CFG['amp_calibration_tolerance']))
        return B/np.sqrt(n),float(h[-1]['sigma']),h
    for method in losses:
        scores=losses[method];valid=np.isfinite(scores).all(0)
        means=np.average(scores,axis=0,weights=[len(f) for f in folds]);means[~valid]=np.inf
        best=int(np.argmin(means));se=float(np.std(scores[:,best],ddof=1)/np.sqrt(CFG['folds']))
        candidates=np.array(sorted(np.flatnonzero(valid),key=lambda ell:(means[ell],ell)))
        if not len(candidates):raise RuntimeError('No eligible CV penalty')
        maximum,initial=anchor(D,z,method=='joint')
        for ell in candidates:
            lam=float(maximum*fractions[ell]);r=solve(D,z,lam,initial,method=='joint')
            b,s=r[:2];support=int(sum(abs(b)>CFG['support_tolerance']))
            entry=dict(method=method,index=int(ell),fraction=float(fractions[ell]),penalty=lam,scale=float(s),support=support)
            candidate_records.append(entry)
            if not r[4]:entry['reason']='coefficient/scale tolerance';continue
            if method=='joint':
                if s<=0 or support==0:entry['reason']='AMP requires nonzero support and positive scale';continue
                try:
                    ba,sa,h=amp(lam,support/p)
                    q=quality(D,z,ba,sa,lam,True,float(r[3][-1]))
                    entry['amp_quality']=q;entry['amp_iterations']=len(h)
                    if not q['accurate'] or int(sum(abs(ba)>CFG['support_tolerance']))!=support:
                        entry['reason']='AMP did not solve the same objective';print('Excluded',entry,flush=True);continue
                except (RuntimeError,ValueError,FloatingPointError,OverflowError) as error:
                    entry['reason']=str(error);print('Excluded',entry,flush=True);continue
                solutions['amp']=(ba,sa)
            solutions[method]=(b,float(s));selection[method]=dict(index=int(ell),fraction=float(fractions[ell]),penalty=lam,
                null_maximum=maximum,initial_scale=initial,cv_minimum_index=best,cv_minimum=float(means[best]),
                cv_standard_error=se,selected_cv_error=float(means[ell]),support=support)
            stored[method+'_cv_loss']=scores;stored[method+'_cv_mean']=means
            break
        if method not in selection:
            save(dict(method=method,candidates=candidate_records,cv_means=means.tolist()),DEST/'selection-diagnostic.json')
            raise RuntimeError('No common-objective final fit on the declared CV grid: '+str(candidate_records))
    timing=[]
    for repeat in range(CFG['timing_repeats']):
        for method in (['fixed','joint','amp'] if repeat%2==0 else ['amp','joint','fixed']):
            selected=selection['joint' if method=='amp' else method];lam=selected['penalty']
            start=time.process_time();wall=time.perf_counter()
            if method=='amp':b,s,h=amp(lam,selection['joint']['support']/p);iterations=len(h)
            else:
                r=solve(D,z,lam,selected['initial_scale'],method=='joint');b,s=r[:2];iterations=int(r[2])
            cpu=time.process_time()-start;elapsed=time.perf_counter()-wall
            target=float(_objective(z-D@solutions['joint'][0],solutions['joint'][0],solutions['joint'][1],CFG['rho'],CFG['scale_penalty'],lam,False)) if method!='fixed' else None
            q=quality(D,z,b,s,lam,method!='fixed',target)
            if not q['accurate']:raise RuntimeError('Final timed fit fails the stated accuracy')
            timing.append(dict(method=method,repeat=repeat,cpu_seconds=cpu,wall_seconds=elapsed,iterations=iterations,**q))
    records=[]
    for method,(b,s) in solutions.items():
        training_prediction=t[3]+t[4]*(D@b);prediction=t[3]+t[4]*(V@b)
        record=dict(method=method,scale_standardized=float(s),scale_original=float(t[4]*s),
          nonzero=int(sum(abs(b)>CFG['support_tolerance'])),
          train_r2=float(1-np.sum((y[train]-training_prediction)**2)/np.sum((y[train]-y[train].mean())**2)),
          test_r2=float(1-np.sum((y[test]-prediction)**2)/np.sum((y[test]-y[test].mean())**2)),
          normalized_test_mse=float(np.mean((y[test]-prediction)**2)/t[4]**2),
          test_rmse=float(np.sqrt(np.mean((y[test]-prediction)**2))),
          cpu_ms=float(1000*np.median([r['cpu_seconds'] for r in timing if r['method']==method])))
        records.append(record);stored[method+'_beta']=b;stored[method+'_scale']=np.array(s)
        stored[method+'_train_prediction']=training_prediction;stored[method+'_test_prediction']=prediction
    stored['train_y']=y[train]
    names=[]
    for value in data['riboTags'][:,0]:
        item=value[0];names.append(''.join(item.astype(str).tolist()) if isinstance(item,np.ndarray) else str(item))
    selected=np.flatnonzero(abs(solutions['joint'][0])>CFG['support_tolerance'])
    genes=[dict(gene=names[t[0][j]],original_index=int(t[0][j]),coefficient=float(solutions['joint'][0][j])) for j in selected]
    comparison=dict(maximum_beta_difference=float(max(abs(solutions['joint'][0]-solutions['amp'][0]))),
                    scale_difference=float(abs(solutions['joint'][1]-solutions['amp'][1])))
    history=[{key:(None if isinstance(value,float) and not np.isfinite(value) else value) for key,value in row.items()} for row in h]
    save(history,DEST/'amp-history.json')
    summary=dict(configuration=CFG,n_train=len(train),n_test=len(test),selection=selection,
                 candidates=candidate_records,cv_fits=cv_records,metrics=records,timing=timing,comparison=comparison,selected_genes=genes)
    save(summary,DEST/'summary.json');np.savez_compressed(DEST/'data.npz',**stored)
    package_files=[ROOT/'src/concomitant_huber'/name for name in ['solver.py','model_selection.py','path.py']]
    save(capture([DEST/'summary.json',DEST/'data.npz',DEST/'amp-history.json'],inputs=[CONFIG_PATH,ROOT/'sources/data/riboflavinData.mat',
                 ROOT/'sources/amp-reference.json',source,*package_files],configuration=CFG,seed=CFG['seed']),DEST/'provenance.json')
    print('Selected',selection,'Metrics',records,'Agreement',comparison,flush=True)


if __name__=='__main__':main()
