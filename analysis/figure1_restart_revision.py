"""Versioned full Figure 1 rerun using coefficient-first concomitant CD.

The original driver and its saved measurements remain unchanged. Prepared
path timings are serial and single-threaded, including fresh R/C baselines.
"""
import argparse
from pipeline import ROOT, OUT, digest
import figure1_complete as protocol

protocol.DEST = OUT / 'figure1-restart-revision'
protocol.CONFIG = dict(protocol.CONFIG,
    solver_revision='coefficient-first MM/CD with finite sparse-residual MM steps',
    boundary_contraction=.5,
    zero_restart='cached LAD certificate; if uncertified, positive-scale coefficient sweep before MM')
_original_dependencies = protocol.dependencies


def dependencies():
    result = _original_dependencies()
    for name in ('analysis/figure1_restart_revision.py',
                 'src/concomitant_huber/restart_safe.py'):
        result[name] = digest(ROOT / name)
    return result


protocol.dependencies = dependencies

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=None,
                        help='Declared partial validation only; omitted for all 360 datasets')
    protocol.main(parser.parse_args().limit)
