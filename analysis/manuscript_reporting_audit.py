"""Reproduce manuscript reporting corrections from the recorded fits."""
import json
from collections import Counter

import numpy as np

from pipeline import OUT, capture, save


def main():
    dest = OUT / 'manuscript-reporting-audit'
    simulation = OUT / 'figure1-restart-revision'
    inputs = [simulation / 'summary.json', simulation / 'accuracy.json',
              OUT / 'glass-restart-revision/summary.json',
              OUT / 'r4-restart-validated/scaling.json',
              OUT / 'riboflavin-prediction-restart/summary.json']
    study, accuracy, glass, r4, rib = [json.loads(p.read_text()) for p in inputs]
    budget = study['configuration']['max_sweeps']
    misses = Counter()
    difficult = {name: [] for name in ('AR-t2', 'Contaminated-AR')}
    for row in study['results']:
        for method in ('fixed', 'joint'):
            path = simulation / row['case'] / (method + '.npz')
            inputs.append(path)
            with np.load(path) as fits:
                failed = ~fits['strict']
                iterations = fits['iterations']
                misses[method + '_at_limit'] += int(np.sum(failed & (iterations >= budget)))
                misses[method + '_below_limit'] += int(np.sum(failed & (iterations < budget)))
                if (method == 'joint' and row['n'] == 500 and row['p'] == 1000
                        and row['design'] in difficult):
                    difficult[row['design']].append({
                        'seed': row['seed'], 'sweeps': int(iterations.sum()),
                        'at_limit': int(np.sum(iterations >= budget))})
    maximum = max(accuracy['results'],
                  key=lambda r: r['methods']['joint']['maximum_normalized_gap'])
    result = {
        'simulation_misses': dict(misses),
        'simulation_sweep_budget': budget,
        'difficult_cells': difficult,
        'maximum_joint_gap_bound': {
            'case': maximum['case'],
            'value': maximum['methods']['joint']['maximum_normalized_gap']},
        'glass_exclusions': [
            {'outer_split': i, 'eligible_penalties': row['methods']['joint']['eligible_cv_points']}
            for i, row in enumerate(glass['results'])
            if row['methods']['joint']['eligible_cv_points'] < len(glass['configuration']['fractions'])],
        'r4_excluded_calls': [
            {key: row[key] for key in ('n', 'p', 'seed', 'repeat', 'method')}
            for row in r4['results'] if not row['qualified']],
        'riboflavin_variance_ratios': {
            row['method']: row['normalized_test_mse'] / (1 - row['test_r2'])
            for row in rib['metrics']}}
    dest.mkdir(exist_ok=True)
    output = dest / 'summary.json'
    save(result, output)
    save(capture([output], inputs=inputs,
                 configuration={'scope': 'Reporting audit, no model fitting',
                                'indexing': 'zero-based saved split indices'}),
         dest / 'provenance.json')
    print('Saved reporting checks and provenance:', output)


if __name__ == '__main__':
    main()
