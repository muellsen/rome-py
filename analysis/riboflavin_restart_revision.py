"""Recompute the saved riboflavin CV grid with coefficient-first joint CD.

The archived grid, folds, transformations and per-position accuracy thresholds
are retained. Every grid point is refitted, including previously saved points.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import json,time
import numpy as np
from scipy.io import loadmat
import riboflavin_cv_extended as base
from pipeline import ROOT,OUT,capture,save,digest,verify
from concomitant_huber.restart_safe import solve_restart_safe
from concomitant_huber.optimized import solve_warm

DEST=OUT/'riboflavin-restart-revision'
DEPENDENCIES=['analysis/riboflavin_restart_revision.py','analysis/riboflavin_cv_extended.py',
 'analysis/riboflavin_application.py',*['src/concomitant_huber/'+s+'.py' for s in
 ('restart_safe','optimized','scale_updates','qualified_path','boundary','solver')]]
CONFIG=dict(base.CFG,solver_revision='coefficient-first joint CD',
 per_position_tolerance='Original extended positions 1e-6; inserted positions 1e-7',
 numerical_sources={p:digest(ROOT/p) for p in DEPENDENCIES})


def solve(*args,**kwargs):
    # The fixed-scale numerical kernel is unchanged.
    return (solve_restart_safe if args[6] else solve_warm)(*args,**kwargs)


def main():
    source=OUT/'riboflavin-cv-refined';extended=OUT/'riboflavin-cv-extended'
    manifest=json.loads((source/'provenance.json').read_text())
    verify(manifest,source_paths=['analysis/riboflavin_cv_refined.py',
        'analysis/configs/riboflavin-cv-refined.json'])
    with np.load(source/'data.npz') as archive:
        data={k:archive[k] for k in archive.files if not k.startswith('amp_')}
    with np.load(extended/'data.npz') as archive:original_fractions=archive['fractions'].copy()
    inserted=~np.isin(data['fractions'],original_fractions)
    raw=loadmat(ROOT/'sources/data/riboflavinData.mat')['riboData'];X=raw[1:].T;y=raw[0]
    DEST.mkdir(exist_ok=True);base.solve_warm=solve;records=[]
    for method in ('fixed','joint'):
        data[method+'_cv_loss']=np.full((CONFIG['folds'],len(data['fractions'])),np.nan)
    for k in range(CONFIG['folds']):
        checkpoint=DEST/f'fold-{k}.npz';recordfile=DEST/f'fold-{k}.json'
        if checkpoint.exists():
            cached=json.loads(recordfile.read_text())
            if cached['configuration']!=CONFIG:raise ValueError('Stale checkpoint')
            with np.load(checkpoint) as archive:
                for method in ('fixed','joint'):data[method+'_cv_loss'][k]=archive[method+'_loss']
            records.extend(cached['records']);continue
        train=data[f'fold{k}_training'];val=data[f'fold{k}_validation']
        columns=data[f'fold{k}_columns'];xm=data[f'fold{k}_x_mean'];xs=data[f'fold{k}_x_scale']
        ym=float(data[f'fold{k}_y_mean']);ys=float(data[f'fold{k}_y_scale'])
        # Recompute the training-only filter and transformations independently.
        cols,mean,scale,ymean,yscale=base.protocol.transform(X,y,train)
        for actual,expected in [(columns,cols),(xm,mean),(xs,scale),(ym,ymean),(ys,yscale)]:
            np.testing.assert_array_equal(actual,expected)
        D=np.asfortranarray((X[train][:,columns]-xm)/xs);z=(y[train]-ym)/ys
        V=(X[val][:,columns]-xm)/xs;fold=[];stored={}
        for method in ('fixed','joint'):
            maximum,sigma=base.protocol.anchor(D,z,method=='joint');beta=np.zeros(D.shape[1]);coefs=[];scales=[]
            for index,fraction in enumerate(data['fractions']):
                tolerance=1e-7 if inserted[index] else CONFIG['tolerance']
                base.CFG.update(tolerance=tolerance,gap_tolerance=tolerance)
                start=time.process_time()
                beta,sigma,q=base.fit(D,z,float(maximum*fraction),sigma,method=='joint',beta)
                loss=float(np.mean((y[val]-(ym+ys*(V@beta)))**2))
                if q['accurate']:data[method+'_cv_loss'][k,index]=loss
                fold.append(dict(fold=k,method=method,index=index,fraction=float(fraction),
                    penalty=float(maximum*fraction),scale=sigma,tolerance=tolerance,
                    cpu_seconds=time.process_time()-start,**q))
                coefs.append(beta.copy());scales.append(sigma)
            stored[method+'_coefficients']=np.array(coefs);stored[method+'_scales']=np.array(scales)
            stored[method+'_loss']=data[method+'_cv_loss'][k].copy()
            print('Completed',k,method,sum(r['accurate'] for r in fold if r['method']==method),flush=True)
        np.savez_compressed(checkpoint,**stored);save(dict(configuration=CONFIG,records=fold),recordfile);records.extend(fold)
    weights=[len(data[f'fold{k}_validation']) for k in range(CONFIG['folds'])];selection={}
    for method in ('fixed','joint'):
        losses=data[method+'_cv_loss'];eligible=np.isfinite(losses).all(0)
        means=np.average(losses,axis=0,weights=weights);means[~eligible]=np.inf
        if not eligible.any():raise RuntimeError('No eligible CV penalty')
        index=int(np.argmin(means));selection[method]=dict(index=index,
            fraction=float(data['fractions'][index]),cv_error=float(means[index]),eligible_positions=int(eligible.sum()))
    save(dict(configuration=CONFIG,selection=selection,total_fits=len(records),
        accurate_fits=sum(r['accurate'] for r in records),records=records),DEST/'summary.json')
    np.savez_compressed(DEST/'data.npz',**data)
    outputs=[p for p in DEST.iterdir() if p.name!='provenance.json']
    save(capture(outputs,inputs=[source/'provenance.json',source/'data.npz',extended/'data.npz',
        ROOT/'sources/data/riboflavinData.mat'],configuration=CONFIG,seed=CONFIG['seed']),DEST/'provenance.json')
    print(json.dumps(selection,indent=2),flush=True)

if __name__=='__main__':main()
