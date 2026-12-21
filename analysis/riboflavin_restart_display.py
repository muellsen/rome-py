"""Display the corrected riboflavin CV, prediction and matched AMP results."""
import json
from pipeline import ROOT,OUT,capture,save,verify
import paper_figures as figures

SOURCE=OUT/'riboflavin-prediction-restart'
CV=OUT/'riboflavin-restart-revision'
DEST=OUT/'riboflavin-restart-display'


def main():
    cv=json.loads((CV/'summary.json').read_text())
    verify(json.loads((CV/'provenance.json').read_text()),
           source_paths=list(cv['configuration']['numerical_sources']))
    verify(json.loads((SOURCE/'provenance.json').read_text()),source_paths=[
        'analysis/riboflavin_prediction_restart.py','analysis/riboflavin_restart_revision.py',
        *['src/concomitant_huber/'+s+'.py' for s in
          ('restart_safe','optimized','scale_updates','qualified_path','boundary','solver')]])
    DEST.mkdir(exist_ok=True);figures.DEST=DEST
    old_read,old_arrays=figures.read,figures.arrays
    figures.read=lambda p:old_read(p.replace('riboflavin-prediction-refined/','riboflavin-prediction-restart/',1))
    figures.arrays=lambda p:old_arrays(p.replace('riboflavin-prediction-refined/','riboflavin-prediction-restart/',1))
    figures.style();figures.riboflavin()
    save(capture(figures.OUTPUTS,inputs=[CV/'provenance.json',SOURCE/'provenance.json',
        *figures.INPUTS,ROOT/'analysis/configs/figures.json'],
        configuration=dict(source='riboflavin-prediction-restart')),DEST/'provenance.json')

if __name__=='__main__':main()
