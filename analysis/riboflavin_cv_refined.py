"""Local-grid resolution check around both completed riboflavin CV minima."""
import riboflavin_cv_extended as base
import json,numpy as np,time
from scipy.io import loadmat
from pipeline import ROOT,OUT,capture,save,verify

CONFIG=ROOT/'analysis/configs/riboflavin-cv-refined.json'
CFG=json.loads(CONFIG.read_text());DEST=OUT/'riboflavin-cv-refined'


def main():
    DEST.mkdir(exist_ok=True);source=base.DEST
    verify(json.loads((source/'provenance.json').read_text()),source_paths=[
        'analysis/riboflavin_cv_extended.py','analysis/configs/riboflavin-cv-extended.json',
        *['src/concomitant_huber/'+x+'.py' for x in ('optimized','solver','boundary','qualified_path')]])
    with np.load(source/'data.npz') as old:data={key:old[key] for key in old.files}
    oldfractions=data['fractions'].copy();weights=[len(data[f'fold{k}_validation']) for k in range(CFG['folds'])]
    intervals={};add=[]
    for method in ('fixed','joint'):
        scores=np.average(data[method+'_cv_loss'],axis=0,weights=weights)
        best=int(scores.argmin());lo,hi=oldfractions[best+1],oldfractions[best-1]
        intervals[method]=dict(old_index=best,old_fraction=float(oldfractions[best]),lower=float(lo),upper=float(hi))
        add.extend(np.geomspace(lo,hi,CFG['positions_per_interval'])[1:-1])
    add=[float(f) for f in add if not np.isclose(f,oldfractions,rtol=CFG['grid_duplicate_tolerance'],atol=0.).any()]
    fractions=np.array(sorted(set(oldfractions.tolist()+add),reverse=True));data['fractions']=fractions
    indices=np.array([int(np.flatnonzero(fractions==f)[0]) for f in oldfractions]);new=np.setdiff1d(np.arange(len(fractions)),indices)
    for method in ('fixed','joint'):
        loss=np.full((CFG['folds'],len(fractions)),np.nan);loss[:,indices]=data[method+'_cv_loss'];data[method+'_cv_loss']=loss
    raw=loadmat(ROOT/'sources/data/riboflavinData.mat')['riboData'];X=raw[1:].T;y=raw[0];records=[]
    base.CFG.update(tolerance=CFG['tolerance'],gap_tolerance=CFG['gap_tolerance'])
    for k in range(CFG['folds']):
        train=data[f'fold{k}_training'];val=data[f'fold{k}_validation'];cols=data[f'fold{k}_columns'];xm=data[f'fold{k}_x_mean'];xs=data[f'fold{k}_x_scale'];ym=float(data[f'fold{k}_y_mean']);ys=float(data[f'fold{k}_y_scale'])
        D=np.asfortranarray((X[train][:,cols]-xm)/xs);z=(y[train]-ym)/ys;V=(X[val][:,cols]-xm)/xs
        oldfit=np.load(source/f'fold-{k}.npz');stored={};fold=[]
        for method in ('fixed','joint'):
            maximum,initial=base.protocol.anchor(D,z,method=='joint')
            coefficients=np.zeros((len(fractions),D.shape[1]));scales=np.zeros(len(fractions))
            coefficients[indices]=oldfit[method+'_coefficients'];scales[indices]=oldfit[method+'_scales']
            for index in new:
                previous=index-1;beta=coefficients[previous].copy();sigma=scales[previous]
                if previous in new and not np.isfinite(data[method+'_cv_loss'][k,previous]):raise RuntimeError('Unresolved warm start')
                cpu=time.process_time();beta,sigma,q=base.fit(D,z,float(maximum*fractions[index]),sigma,method=='joint',beta)
                coefficients[index]=beta;scales[index]=sigma
                prediction=ym+ys*(V@beta)
                if q['accurate']:data[method+'_cv_loss'][k,index]=np.mean((y[val]-prediction)**2)
                row=dict(fold=k,method=method,index=int(index),fraction=float(fractions[index]),penalty=float(maximum*fractions[index]),scale=sigma,cpu_seconds=time.process_time()-cpu,**q)
                fold.append(row);print(method,k,index,q['accurate'],flush=True)
            stored[method+'_coefficients']=coefficients;stored[method+'_scales']=scales;stored[method+'_loss']=data[method+'_cv_loss'][k].copy()
        np.savez_compressed(DEST/f'fold-{k}.npz',**stored);save(dict(configuration=CFG,records=fold),DEST/f'fold-{k}.json');records+=fold
    selection={}
    for method in ('fixed','joint'):
        scores=np.average(data[method+'_cv_loss'],axis=0,weights=weights);best=int(scores.argmin())
        selection[method]=dict(**intervals[method],index=best,fraction=float(fractions[best]),cv_error=float(scores[best]),all_eligible=bool(np.isfinite(scores).all()))
    result=dict(configuration=CFG,selection=selection,records=records,positions=len(fractions),new_positions=len(new),
                all_accurate=all(r['accurate'] for r in records))
    save(result,DEST/'summary.json');np.savez_compressed(DEST/'data.npz',**data)
    save(capture([DEST/'summary.json',DEST/'data.npz',*DEST.glob('fold-*.npz'),*DEST.glob('fold-*.json')],
        inputs=[CONFIG,source/'provenance.json',source/'data.npz'],configuration=CFG,seed=CFG['seed']),DEST/'provenance.json')
    print(json.dumps(selection,indent=2),flush=True)

if __name__=='__main__':main()
