"""Tables from the corrected low- and high-dimensional comparisons."""
import json
import numpy as np
from pipeline import ROOT,OUT,capture,save,verify
import paper_figures as figures

DEST=OUT/'adaptive-restart-display'
AUDIT_TIE_TOLERANCE=1e-10
MAPPING={'native-adaptive-comparison/':'adaptive-restart-revision/',
         'adaptive-huber-example/':'adaptive-lowdim-restart/'}


def protocol_checks():
    high=OUT/'adaptive-restart-revision';oldhigh=OUT/'native-adaptive-comparison'
    current=json.loads((high/'summary.json').read_text())
    archived=json.loads((oldhigh/'summary.json').read_text())
    inputs=[oldhigh/'summary.json'];unchanged=[]
    for rep in range(current['configuration']['replications']):
        tag=f'rep{rep:02d}'
        verify(json.loads((high/tag/'provenance.json').read_text()),
            source_paths=list(current['configuration']['numerical_sources']))
        with np.load(high/tag/'solutions.npz') as new,np.load(oldhigh/tag/'solutions.npz') as old:
            for key in ('fractions','fold_id'):np.testing.assert_array_equal(new[key],old[key])
        inputs.extend([oldhigh/tag/'solutions.npz',high/tag/'solutions.npz'])
        for method in ('adaptive','joint'):
            new=next(r for r in current['results'] if r['replication']==rep and r['method']==method)
            old=next(r for r in archived['results'] if r['replication']==rep and r['method']==method)
            if new['penalty']!=old['penalty']:raise ValueError('High-dimensional selection changed')
            unchanged.append(dict(replication=rep,method=method,penalty=new['penalty'],
                coefficient_error_change=new['l2_error']-old['l2_error']))
    low=OUT/'adaptive-lowdim-restart';oldlow=OUT/'adaptive-huber-example'
    current=json.loads((low/'summary.json').read_text())
    archived=json.loads((oldlow/'summary.json').read_text());ties=[]
    inputs.extend([low/'summary.json',oldlow/'summary.json',oldlow/'data.npz'])
    with np.load(low/'data.npz') as new,np.load(oldlow/'data.npz') as old:
        for key in old.files:
            if key.endswith(('-X','-y','-ols')):np.testing.assert_array_equal(new[key],old[key])
    for new,old in zip(current['results'],archived['results']):
        if (new['noise'],new['replication'],new['method'])!=(old['noise'],old['replication'],old['method']):
            raise ValueError('Dataset ordering changed')
        if new['method']=='adaptive' and new['selected_c']!=old['selected_c']:
            spread=max(new['cv_losses'])-min(new['cv_losses'])
            if spread>AUDIT_TIE_TOLERANCE*max(1.,abs(min(new['cv_losses']))):
                raise ValueError('Changed selection is not a numerical CV tie')
            ties.append(dict(noise=new['noise'],replication=new['replication'],
                old_constant=old['selected_c'],new_constant=new['selected_c'],
                cv_loss_spread=spread,coefficient_error_change=new['l2_error']-old['l2_error']))
    path=DEST/'protocol-checks.json'
    save(dict(highdim_penalties_unchanged=unchanged,lowdim_data_and_ols_identical=True,
        lowdim_changed_threshold_choices=ties,tie_audit_relative_tolerance=AUDIT_TIE_TOLERANCE,
        tie_handling='Audit only. The original argmin selection rule is unchanged.'),path)
    figures.OUTPUTS.append(path)
    return inputs


def main():
    inputs=[]
    for folder in ('adaptive-restart-revision','adaptive-lowdim-restart'):
        source=OUT/folder;result=json.loads((source/'summary.json').read_text())
        manifest=source/'provenance.json'
        verify(json.loads(manifest.read_text()),source_paths=list(result['configuration']['numerical_sources']))
        inputs.append(manifest)
    DEST.mkdir(exist_ok=True);figures.DEST=DEST
    inputs.extend(protocol_checks())
    old_read=figures.read
    def read(path):
        for before,after in MAPPING.items():path=path.replace(before,after,1)
        return old_read(path)
    figures.read=read
    figures.adaptive_example_table();figures.adaptive_highdim_table()
    note=DEST/'timing-note.qmd'
    note.write_text('The high-dimensional native Adaptive Huber selections and selection CPU times are verified archived results. Native final-fit CPU times and all Concomitant CD fits and timings are recomputed.\n')
    figures.OUTPUTS.append(note)
    save(capture(figures.OUTPUTS,inputs=[*inputs,*figures.INPUTS,ROOT/'analysis/configs/figures.json'],
        configuration=dict(sources=list(MAPPING.values()))),DEST/'provenance.json')

if __name__=='__main__':main()
