"""Paired regression audit before replacing the paper's frozen experiments.

Each selected simulation uses its entire saved path. Application checks hold
selection fixed and are explicitly not a replacement for cross-validation.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import hashlib
import json
import subprocess
import sys
import types
import numpy as np
from pipeline import ROOT, OUT, capture, digest, save
sys.path.insert(0, str(ROOT / 'src'))
from concomitant_huber.qualified_path import qualified_path

CONFIG = dict(baseline_commit='e831854899af84e91c79ba70d308281dbfa44df2',
              n=100, p=100, seed=71, rho=.5, tolerance=1e-6,
              max_sweeps=4000, practical_gap_tolerance=1e-4,
              application_tolerance=1e-9, application_max_sweeps=100000,
              scope='four complete simulation paths and selected riboflavin refits; CV unchanged')
DEST = OUT / 'restart-revision'


def checked_input(path, manifest):
    relative = str(path.relative_to(ROOT))
    expected = manifest['inputs'].get(relative, manifest['outputs'].get(relative))
    if expected is None or digest(path) != expected:
        raise ValueError('Saved input does not match recorded provenance: ' + relative)
    return path


def baseline(manifest):
    source = subprocess.check_output(['git', 'show', CONFIG['baseline_commit'] +
                                     ':src/concomitant_huber/qualified_path.py'], cwd=ROOT)
    expected = manifest['sources']['src/concomitant_huber/qualified_path.py']
    if hashlib.sha256(source).hexdigest() != expected:
        raise ValueError('Archived path source differs from the recorded benchmark')
    # Its relative imports deliberately select the unchanged historical kernels.
    module = types.ModuleType('concomitant_huber._recorded_qualified_path')
    module.__package__ = 'concomitant_huber'
    exec(compile(source, '<recorded-qualified-path>', 'exec'), module.__dict__)
    return module.qualified_path, source


def comparison(old, X, y, penalties, *, rho, a, initial_scale, tol, max_iter):
    arrays = {}; information = {}
    for name, function in [('recorded', old), ('corrected', qualified_path)]:
        arrays[name], information[name] = function(
            X, y, penalties, rho=rho, a=a, initial_scale=initial_scale,
            tol=tol, max_iter=max_iter,
            practical_gap_tol=CONFIG['practical_gap_tolerance'])
    left, right = arrays['recorded'], arrays['corrected']
    both = left['strict'] & right['strict']
    difference = np.abs(left['objective'] - right['objective']) / np.maximum(
        1., np.abs(left['objective']))
    statistics = dict(methods=information, points=len(penalties),
        common_strict_points=int(both.sum()),
        maximum_relative_objective_difference=float(difference.max()),
        maximum_common_strict_objective_difference=(float(difference[both].max())
                                                    if both.any() else None),
        maximum_coefficient_l2_difference=float(np.linalg.norm(
            left['coefficients'] - right['coefficients'], axis=1).max()),
        maximum_scale_difference=float(abs(left['scales'] - right['scales']).max()))
    return statistics, {name + '_' + key: value for name, data in arrays.items()
                        for key, value in data.items()}


def main():
    DEST.mkdir(exist_ok=True)
    original = OUT / 'figure1-complete'
    manifest_path = original / 'provenance.json'
    manifest = json.loads(manifest_path.read_text())
    old, source = baseline(manifest)
    snapshot = DEST / 'recorded_qualified_path.py'
    snapshot.write_bytes(source)
    summary_path = checked_input(original / 'summary.json', manifest)
    previous = json.loads(summary_path.read_text())
    rows = [r for r in previous['results'] if (r['n'], r['p'], r['seed']) ==
            (CONFIG['n'], CONFIG['p'], CONFIG['seed'])]
    if len(rows) != 4:
        raise ValueError('Expected one dataset from each of four designs')
    # Exclude compilation and first LP initialization from prepared-path timing.
    for function in (old, qualified_path):
        function(np.asfortranarray(np.eye(6)), np.arange(6.), [.1],
                 rho=.5, a=previous['configuration']['a'], max_iter=6)
    records = []; inputs = [manifest_path, summary_path]
    for row in rows:
        folder = original / row['case']
        paths = [checked_input(folder / name, manifest)
                 for name in ('X.tsv', 'y.tsv', 'lambda.tsv')]
        inputs.extend(paths)
        X = np.asfortranarray(np.loadtxt(paths[0])); y = np.loadtxt(paths[1])
        penalties = np.loadtxt(paths[2])
        record, arrays = comparison(old, X, y, penalties, rho=CONFIG['rho'],
            a=previous['configuration']['a'], initial_scale=1.,
            tol=CONFIG['tolerance'], max_iter=CONFIG['max_sweeps'])
        record.update(case=row['case'], design=row['design'], scope='full 100-point path')
        np.savez_compressed(DEST / (row['case'] + '.npz'), **arrays)
        records.append(record)
        print(json.dumps(record), flush=True)
    app = OUT / 'riboflavin-prediction-refined'
    app_manifest_path = app / 'provenance.json'
    app_manifest = json.loads(app_manifest_path.read_text())
    app_summary_path = checked_input(app / 'summary.json', app_manifest)
    app_data_path = checked_input(app / 'data.npz', app_manifest)
    settings = json.loads(app_summary_path.read_text())
    selection = settings['selection']['joint']; config = settings['configuration']
    with np.load(app_data_path) as data:
        record, arrays = comparison(old, np.asfortranarray(data['X']), data['y'],
            [selection['penalty']], rho=config['rho'], a=config['scale_penalty'],
            initial_scale=selection['initial_scale'], tol=CONFIG['application_tolerance'],
            max_iter=CONFIG['application_max_sweeps'])
        corrected_beta = arrays['corrected_coefficients'][0]
        record['saved_coefficient_l2_difference'] = float(np.linalg.norm(
            corrected_beta - data['joint_beta']))
        record['saved_scale_difference'] = float(abs(
            arrays['corrected_scales'][0] - data['joint_scale']))
    record.update(case='riboflavin-selected', scope='selected penalty held fixed; CV not rerun')
    records.append(record); np.savez_compressed(DEST / 'riboflavin-selected.npz', **arrays)
    inputs.extend([app_manifest_path, app_summary_path, app_data_path])
    print(json.dumps(record), flush=True)
    save(dict(configuration=CONFIG, results=records), DEST / 'summary.json')
    outputs = [DEST / 'summary.json', snapshot, *DEST.glob('*.npz')]
    save(capture(outputs, inputs=inputs, configuration=CONFIG, seed=CONFIG['seed']),
         DEST / 'provenance.json')


if __name__ == '__main__':
    main()
