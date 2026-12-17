"""Cold-start, tighter-tolerance check of extended-CV minima and neighbors."""
import riboflavin_cv_extended as run
import json,numpy as np
from scipy.io import loadmat
from pipeline import ROOT,OUT,capture,save,verify


def main():
    folder=OUT/'riboflavin-cv-refined'
    verify(json.loads((folder/'provenance.json').read_text()),source_paths=[
        'analysis/riboflavin_cv_refined.py','analysis/configs/riboflavin-cv-refined.json',
        'analysis/riboflavin_cv_extended.py','analysis/configs/riboflavin-cv-extended.json',
        *['src/concomitant_huber/'+x+'.py' for x in ('optimized','solver','boundary','qualified_path')]])
    d=np.load(folder/'data.npz');raw=loadmat(ROOT/'sources/data/riboflavinData.mat')['riboData'];X=raw[1:].T;y=raw[0]
    settings=dict(run.CFG,tolerance=1e-8,gap_tolerance=1e-8,max_sweeps=100000,refinement_tolerance=1e-9,refinement_max_sweeps=100000)
    run.CFG.update(settings);records=[];selection={}
    weights=[len(d[f'fold{k}_validation']) for k in range(settings['folds'])]
    for method in ('fixed','joint'):
        scores=d[method+'_cv_loss'];mean=np.average(scores,axis=0,weights=weights);best=int(mean.argmin())
        indices=[best-1,best,best+1];losses=np.empty((settings['folds'],3))
        for k in range(settings['folds']):
            train=d[f'fold{k}_training'];val=d[f'fold{k}_validation'];cols=d[f'fold{k}_columns']
            D=np.asfortranarray((X[train][:,cols]-d[f'fold{k}_x_mean'])/d[f'fold{k}_x_scale']);z=(y[train]-d[f'fold{k}_y_mean'])/d[f'fold{k}_y_scale']
            V=(X[val][:,cols]-d[f'fold{k}_x_mean'])/d[f'fold{k}_x_scale'];maximum,sigma=run.protocol.anchor(D,z,method=='joint')
            old=np.load(folder/f'fold-{k}.npz')[method+'_coefficients']
            for j,index in enumerate(indices):
                beta,scale,q=run.fit(D,z,float(maximum*d['fractions'][index]),sigma,method=='joint',np.zeros(D.shape[1]))
                pred=float(d[f'fold{k}_y_mean'])+float(d[f'fold{k}_y_scale'])*(V@beta)
                losses[k,j]=np.mean((y[val]-pred)**2)
                row=dict(method=method,fold=k,index=index,scale=scale,
                    maximum_standardized_prediction_difference=float(max(abs(V@(beta-old[index])))),
                    maximum_coefficient_difference=float(max(abs(beta-old[index]))),**q)
                records.append(row);print(method,k,index,q['accurate'],row['maximum_standardized_prediction_difference'],flush=True)
        refined=np.average(losses,axis=0,weights=weights)
        selection[method]=dict(original_index=best,refined_index=int(indices[int(refined.argmin())]),
            indices=indices,original_cv_error=mean[indices].tolist(),refined_cv_error=refined.tolist())
    result=dict(configuration=settings,records=records,selection=selection,
        all_accurate=all(r['accurate'] for r in records),
        same_minima=all(r['original_index']==r['refined_index'] for r in selection.values()),
        maximum_standardized_prediction_difference=max(r['maximum_standardized_prediction_difference'] for r in records))
    save(result,folder/'tolerance-audit.json')
    save(capture([folder/'tolerance-audit.json'],inputs=[folder/'provenance.json',folder/'data.npz'],configuration=settings),folder/'tolerance-audit.provenance.json')
    print('AUDIT',result['all_accurate'],result['same_minima'],result['maximum_standardized_prediction_difference'],flush=True)

if __name__=='__main__':main()
