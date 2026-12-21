"""Verify the focused paper's numerical inputs and render or record its output."""
import argparse,json,subprocess
from pathlib import Path
from pipeline import ROOT,OUT,capture,save,verify
from fetch_algorithm_template import ensure

from manuscript_results import CHECKS,verify_result


def run(fmt,record=False,draft=False):
    ensure()
    for name,dependencies in CHECKS.items():
        if draft and (name.startswith('revision-rome/') or not (OUT/name).exists()):continue
        verify_result(name)
    command=['quarto','render','paper/manuscript.qmd','--to',fmt]
    if not record:subprocess.run(command,cwd=ROOT,check=True)
    document=ROOT/'_build/paper'/('manuscript.'+fmt)
    if not document.exists():raise RuntimeError('Rendered manuscript missing')
    sources=[ROOT/'paper'/n for n in ('manuscript.qmd','algorithm.qmd','algorithm-html.qmd','scale-options.qmd','supplement.qmd','numerical-controls.qmd','support-step.qmd','jcgs-preamble.tex','references.bib','blue-additions.lua')]
    sources.append(ROOT/'_quarto.yml')
    if document.stat().st_mtime<max(p.stat().st_mtime for p in sources):raise ValueError('Manuscript output predates current sources')
    inputs=[OUT/n for n in CHECKS if not(draft and n.startswith('revision-rome/'))]
    figure_manifest=json.loads((OUT/'paper-figures/provenance.json').read_text())
    verify(figure_manifest,source_paths=['analysis/paper_figures.py','analysis/configs/figures.json',
        'analysis/pipeline.py','analysis/render_optimized.py','analysis/manuscript_results.py'])
    inputs.extend(ROOT/name for name in figure_manifest['outputs'] if name.endswith(('.pdf','.qmd')))
    inputs.append(OUT/'paper-figures/provenance.json')
    save(capture([document],inputs=inputs,configuration={'format':fmt,'focused_rewrite':True,'draft':draft},
                 command=command),OUT/f'manuscript-optimized-{fmt}.provenance.json')
    print('Verified and recorded:',document)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('format',choices=['pdf','html'])
    p.add_argument('--record-existing',action='store_true');p.add_argument('--draft',action='store_true')
    args=p.parse_args();run(args.format,args.record_existing,args.draft)
