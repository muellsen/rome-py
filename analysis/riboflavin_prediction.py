"""Unrestricted CV prediction and a separate revised-AMP numerical comparison."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import importlib.util,json,sys,time
import numpy as np
from scipy.io import loadmat
from pipeline import ROOT,OUT,capture,save,verify,digest
import riboflavin_application as protocol

CONFIG=ROOT/'analysis/configs/riboflavin-prediction.json'
CFG=json.loads(CONFIG.read_text())
DEST=OUT/'riboflavin-prediction'


def main():
    DEST.mkdir(exist_ok=True)
    original=OUT/'riboflavin-application'
    dependencies=['analysis/riboflavin_application.py','analysis/configs/riboflavin.json',
                  *['src/concomitant_huber/'+name+'.py' for name in ('solver','path','model_selection')]]
    verify(json.loads((original/'provenance.json').read_text()),source_paths=dependencies)
    previous=json.loads((original/'summary.json').read_text())
    with np.load(original/'data.npz') as archive:
        data={key:archive[key] for key in archive.files if not key.startswith('amp_')}
    X,y=data['X'],data['y'];n,p=X.shape
    selection={};fits={};metrics=[];timing=[]
    protocol.solve(np.asfortranarray(np.eye(4)),np.arange(4.),.5,1.,True)
    for method in ('fixed','joint'):
        losses=data[method+'_cv_loss']
        weights=[len(data[f'fold{k}_validation']) for k in range(CFG['folds'])]
        eligible=np.isfinite(losses).all(axis=0)
        means=np.average(losses,axis=0,weights=weights)
        means[~eligible]=np.inf
        if not eligible.any():raise RuntimeError('No eligible CV candidate')
        index=int(np.argmin(means))
        maximum,initial=protocol.anchor(X,y,method=='joint')
        penalty=float(maximum*data['fractions'][index])
        selected=dict(index=index,fraction=float(data['fractions'][index]),penalty=penalty,
                      cv_error=float(means[index]),initial_scale=initial,null_maximum=maximum)
        selection[method]=selected
        for repeat in range(CFG['timing_repeats']):
            cpu=time.process_time();wall=time.perf_counter()
            result=protocol.solve(X,y,penalty,initial,method=='joint')
            elapsed_cpu=time.process_time()-cpu;elapsed_wall=time.perf_counter()-wall
            beta,sigma=result[:2]
            q=protocol.quality(X,y,beta,sigma,penalty,method=='joint')
            if not result[4] or not q['accurate']:raise RuntimeError('CV-selected final fit not accurate')
            timing.append(dict(method=method,repeat=repeat,cpu_seconds=elapsed_cpu,
                               wall_seconds=elapsed_wall,iterations=int(result[2]),**q))
        fits[method]=(beta,sigma)
        prediction=float(data['y_mean'])+float(data['y_scale'])*(data['test_X']@beta)
        train_prediction=float(data['y_mean'])+float(data['y_scale'])*(X@beta)
        for key,value in [('beta',beta),('scale',np.array(sigma)),('test_prediction',prediction),('train_prediction',train_prediction)]:
            data[method+'_'+key]=value
        truth=data['test_y']
        metrics.append(dict(method=method,nonzero=int(sum(abs(beta)>CFG['support_tolerance'])),
                            scale_standardized=float(sigma),scale_original=float(sigma*data['y_scale']),
                            normalized_test_mse=float(np.mean((truth-prediction)**2)/data['y_scale']**2),
                            test_r2=float(1-np.sum((truth-prediction)**2)/np.sum((truth-truth.mean())**2)),
                            cpu_ms=float(1000*np.median([r['cpu_seconds'] for r in timing if r['method']==method]))))
    registry_path=ROOT/'sources/amp-revision.json'
    registry=json.loads(registry_path.read_text());source=ROOT/registry['local_copy']
    if digest(source)!=registry['sha256']:raise ValueError('Revised AMP source changed')
    spec=importlib.util.spec_from_file_location('revised_riboflavin_amp',source)
    ramp=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ramp;spec.loader.exec_module(ramp)
    amp_checks=[]
    for label,selected in [('unrestricted_cv',selection['joint']),('previous_common',previous['selection']['joint'])]:
        lam=selected['penalty'];reference=protocol.solve(X,y,lam,selected['initial_scale'],True)
        if not reference[4]:raise RuntimeError('AMP comparison reference not accurate')
        row=dict(case=label,penalty=lam,fraction=selected['fraction'],initialization='zero',damping='none',timing=[])
        for repeat in range(CFG['timing_repeats']):
            cd_cpu=time.process_time();cd_wall=time.perf_counter()
            repeated=protocol.solve(X,y,lam,selected['initial_scale'],True)
            cd_cpu=time.process_time()-cd_cpu;cd_wall=time.perf_counter()-cd_wall
            if not repeated[4]:raise RuntimeError('Matched CD timing did not converge')
            try:
                cpu=time.process_time();wall=time.perf_counter()
                with np.errstate(over='raise',invalid='raise'):
                    beta,history=ramp.run_penalized_perspective_huber_ramp(X/np.sqrt(n),y,
                        lam=lam*np.sqrt(n),a=CFG['scale_penalty'],params=ramp.HuberSpec(c=CFG['rho']),
                        convergence=ramp.SolverConvergence(max_iterations=CFG['amp_max_iterations'],
                            beta_tol=CFG['amp_beta_tolerance'],calibration_tol=CFG['amp_calibration_tolerance']))
                cpu=time.process_time()-cpu;wall=time.perf_counter()-wall
                beta=beta/np.sqrt(n);sigma=float(history[-1]['sigma'])
                q=protocol.quality(X,y,beta,sigma,lam,True,float(reference[3][-1]))
                row.update(status=history[-1]['status'],iterations=len(history),**q,
                    maximum_beta_difference=float(max(abs(beta-reference[0]))),
                    scale_difference=float(abs(sigma-reference[1])))
                row['timing'].append(dict(repeat=repeat,cpu_seconds=cpu,wall_seconds=wall,
                                         cd_cpu_seconds=cd_cpu,cd_wall_seconds=cd_wall))
                save(history,DEST/(label+'-amp-history.json'))
                if not q['accurate']:break
            except (RuntimeError,ValueError,FloatingPointError,OverflowError) as error:
                row.update(status='failure',accurate=False,error=str(error));break
        if row['timing']:
            row['cpu_ms']=float(1000*np.median([r['cpu_seconds'] for r in row['timing']]))
            row['cd_cpu_ms']=float(1000*np.median([r['cd_cpu_seconds'] for r in row['timing']]))
        amp_checks.append(row)
    tags=loadmat(ROOT/'sources/data/riboflavinData.mat')['riboTags'][:,0]
    genes=[]
    for j in np.flatnonzero(abs(fits['joint'][0])>CFG['support_tolerance']):
        item=tags[data['columns'][j]][0]
        name=''.join(item.astype(str).tolist()) if isinstance(item,np.ndarray) else str(item)
        genes.append(dict(gene=name,original_index=int(data['columns'][j]),coefficient=float(fits['joint'][0][j])))
    summary=dict(configuration=CFG,selection=selection,metrics=metrics,timing=timing,
                 amp_checks=amp_checks,selected_genes=genes,
                 cv_reuse='Verified original saved folds, transformations and CV predictions. Final fits and timings recomputed. No AMP-based restriction.')
    save(summary,DEST/'summary.json');np.savez_compressed(DEST/'data.npz',**data)
    outputs=[DEST/'summary.json',DEST/'data.npz',*DEST.glob('*-amp-history.json')]
    save(capture(outputs,inputs=[CONFIG,original/'provenance.json',original/'summary.json',original/'data.npz',registry_path,source],configuration=CFG,seed=CFG['seed']),DEST/'provenance.json')
    print(json.dumps(dict(selection=selection,metrics=metrics,amp_checks=amp_checks),indent=2))


if __name__=='__main__':main()
