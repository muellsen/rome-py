"""Canonical reviewed manuscript inputs and explicit historical source checks."""
import json
from copy import deepcopy
from pipeline import ROOT,OUT,digest,verify

ALIASES={
 'figure1-complete/':'figure1-restart-revision/',
 'revision-r4-pr60/results.qmd':'r4-restart-display/results.qmd',
 'revision-r4-pr60/':'r4-dr-budget-revision/',
 'optimized-real/':'glass-restart-revision/',
 'riboflavin-prediction-refined/':'riboflavin-prediction-restart/',
 'native-adaptive-comparison/':'adaptive-restart-revision/',
 'adaptive-huber-example/':'adaptive-lowdim-restart/'}


def resolve(relative):
    for before,after in ALIASES.items():
        if relative.startswith(before):return relative.replace(before,after,1)
    return relative


# Dependencies are recorded by each corrected experiment at execution time.
CHECKS={}
for folder,filename in [('figure1-restart-revision','summary.json'),
 ('r4-restart-validated','scaling.json'),('glass-restart-revision','summary.json'),
 ('riboflavin-restart-revision','summary.json'),
 ('adaptive-restart-revision','summary.json'),('adaptive-lowdim-restart','summary.json')]:
    manifest=OUT/folder/'provenance.json'
    # The source tree remains importable for frozen-display rebuilds without results.
    if manifest.exists():
        result=json.loads((OUT/folder/filename).read_text())
        if 'numerical_sources' in result['configuration']:
            CHECKS[folder+'/provenance.json']=list(result['configuration']['numerical_sources'])
CHECKS.update({
 'figure1-restart-revision/provenance.json':['analysis/figure1_restart_revision.py',
    'analysis/figure1_complete.py','analysis/revision_rome_reference.R',
    *['src/concomitant_huber/'+s+'.py' for s in ('restart_safe','qualified_path','optimized','scale_solver','scale_updates','boundary','solver')]],
 'r4-dr-budget-revision/provenance.json':['analysis/r4_dr_budget_revision.py','analysis/r4_restart_revision.py',
    'analysis/revision_r4_pr60.py','analysis/classo_pr60.py','sources/classo-pr60.json',
    *['src/concomitant_huber/'+s+'.py' for s in ('restart_safe','restart_diagnostics','optimized','scale_updates','solver','fast_estimator','elastic_net')]],
 'figure1-restart-revision/accuracy.provenance.json':['analysis/figure1_accuracy.py'],
 'r4-restart-display/provenance.json':['analysis/r4_restart_display.py','analysis/paper_figures.py'],
 'riboflavin-prediction-restart/provenance.json':['analysis/riboflavin_prediction_restart.py',
   'analysis/riboflavin_restart_revision.py',*['src/concomitant_huber/'+s+'.py' for s in
    ('restart_safe','optimized','scale_updates','qualified_path','boundary','solver')]],
 'optimized-paper/provenance.json':['analysis/optimized_assemble.py'],
 'python-scale-timing/provenance.json':['analysis/python_scale_timing.py',
    *['src/concomitant_huber/'+s+'.py' for s in ('optimized','boundary','solver')]],
 'scale-strategies/provenance.json':['analysis/scale_strategy_comparison.py',
    *['src/concomitant_huber/'+s+'.py' for s in ('solver','optimized','scale_updates','scale_solver','fast_estimator')]],
 'scale-path-benchmark/provenance.json':['analysis/scale_path_benchmark.py',
    *['src/concomitant_huber/'+s+'.py' for s in ('solver','optimized','scale_solver','scale_updates','boundary')]],
 'scale-path-benchmark/report.provenance.json':['analysis/scale_path_report.py'],
 'adahuber/provenance.json':['analysis/adahuber_benchmark.py','analysis/adahuber_reference.R',
    'analysis/rome_paper_experiment.py',
    *['src/concomitant_huber/'+s+'.py' for s in ('solver','optimized','scale_solver','scale_updates',
       'fast_estimator','qualified_path','diagnostics','model_selection','path','boundary')],
    *['src/rome_py/'+s+'.py' for s in ('__init__','qualified_path','model_selection')]]})
if 'adaptive-restart-revision/provenance.json' in CHECKS:
    for rep in range(json.loads((ROOT/'analysis/configs/native-adaptive-comparison.json').read_text())['replications']):
        CHECKS[f'adaptive-restart-revision/rep{rep:02d}/provenance.json']=CHECKS['adaptive-restart-revision/provenance.json']


def verify_result(name):
    manifest=deepcopy(json.loads((OUT/name).read_text()));dependencies=[]
    for path in CHECKS[name]:
        expected=manifest['sources'][path]
        if digest(ROOT/path)!=expected and path in (
                'src/concomitant_huber/fast_estimator.py','src/concomitant_huber/qualified_path.py'):
            snapshot='sources/legacy-kernels/'+path.rsplit('/',1)[1]
            if digest(ROOT/snapshot)!=expected:raise ValueError('Historical kernel mismatch: '+path)
            manifest['sources'][snapshot]=expected;dependencies.append(snapshot)
        else:dependencies.append(path)
    verify(manifest,source_paths=dependencies)
