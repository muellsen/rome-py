"""Glass CV and prediction figure from the corrected ten-split experiment."""
import json
from pipeline import ROOT, OUT, capture, save, verify
import paper_figures as figures

SOURCE = OUT/'glass-restart-revision'
DEST = OUT/'glass-restart-display'


def main():
    study = json.loads((SOURCE/'summary.json').read_text())
    if len(study['results']) != study['configuration']['outer_repeats']:
        raise ValueError('Incomplete glass study')
    dependencies = list(study['configuration']['numerical_sources'])
    verify(json.loads((SOURCE/'provenance.json').read_text()),source_paths=dependencies)
    DEST.mkdir(exist_ok=True)
    figures.DEST = DEST
    old_read,old_arrays = figures.read,figures.arrays
    figures.read = lambda path: old_read(path.replace('optimized-real/','glass-restart-revision/',1))
    figures.arrays = lambda path: old_arrays(path.replace('optimized-real/','glass-restart-revision/',1))
    figures.style(); figures.prediction()
    save(capture(figures.OUTPUTS,inputs=[SOURCE/'provenance.json',SOURCE/'protocol-checks.json',
        *figures.INPUTS,ROOT/'analysis/configs/figures.json'],
        configuration=dict(source='glass-restart-revision',split=figures.CFG['prediction_split'])),
        DEST/'provenance.json')


if __name__=='__main__':
    main()
