"""Audit and display the complete revised Figure 1 without replacing old figures."""
import json
from pipeline import ROOT, OUT, capture, save, verify
import figure1_accuracy as audit
import paper_figures as figures

SOURCE = OUT / 'figure1-restart-revision'
DEST = OUT / 'figure1-restart-display'
CONFIG_PATH = ROOT / 'analysis/configs/figure1-restart-display.json'


def main():
    dependencies = ['analysis/figure1_restart_revision.py',
                    'analysis/figure1_complete.py',
                    'analysis/revision_rome_reference.R',
                    'src/concomitant_huber/restart_safe.py',
                    'src/concomitant_huber/qualified_path.py',
                    'src/concomitant_huber/optimized.py',
                    'src/concomitant_huber/scale_solver.py',
                    'src/concomitant_huber/scale_updates.py',
                    'src/concomitant_huber/boundary.py',
                    'src/concomitant_huber/solver.py']
    verify(json.loads((SOURCE / 'provenance.json').read_text()), source_paths=dependencies)
    audit.DEST = SOURCE
    audit.main()
    study = json.loads((SOURCE / 'summary.json').read_text())
    if len(study['results']) != 360:
        raise ValueError('The revision display requires all 360 datasets')
    DEST.mkdir(exist_ok=True)
    figures.DEST = DEST
    original_read = figures.read

    def read(relative):
        return original_read(relative.replace('figure1-complete/',
                                              'figure1-restart-revision/', 1))

    figures.read = read
    figures.CFG = dict(figures.CFG, **json.loads(CONFIG_PATH.read_text()))
    figures.style()
    figures.simulation('huber')
    figures.simulation('lad')
    figures.timing_decomposition()
    save(capture(figures.OUTPUTS, inputs=[SOURCE / 'provenance.json',
        SOURCE / 'accuracy.provenance.json', *figures.INPUTS,
        ROOT / 'analysis/configs/figures.json', CONFIG_PATH],
        configuration=dict(source='figure1-restart-revision',
                           scope='complete revised Figure 1 and separate LAD timings')),
         DEST / 'provenance.json')


if __name__ == '__main__':
    main()
