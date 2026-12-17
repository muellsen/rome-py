"""Native/prepared R4 equivalence before any PR60 timing claims."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = '1'
import json
import numpy as np
from classo_pr60 import prepare, diagnostics, qualified, r4, source_identity, trace_dr
from pipeline import OUT, ROOT, capture, save


def main():
    destination = OUT/'revision-r4-pr60'
    destination.mkdir(exist_ok=True)
    records = []
    for seed in (9, 51):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(25,6)); y = 2*X[:,0]+rng.normal(size=25)
        for name, method in [('Path-Alg-eps0','Path-Alg'), ('DR-balanced','DR')]:
            pb = r4.problem_R4((X,np.empty((0,6)),y),method,1.345,intercept=False)
            pb.c, pb.N, pb.tol = 1., 5000, 1e-7
            expected = r4.Classo_R4(pb,2*len(y)*.2/pb.lambdamax)
            actual = prepare(name,X,y,.2,1.)()
            np.testing.assert_allclose(actual[0],expected[0],atol=1e-11,rtol=1e-11)
            np.testing.assert_allclose(actual[1],expected[1],atol=1e-11,rtol=1e-11)
            target = diagnostics(X,y,*expected,.2)['objective']
            d = diagnostics(X,y,*actual,.2)
            if not qualified(d,target):
                raise AssertionError('Prepared result fails the common accuracy check')
            records.append(dict(seed=seed,method=method,maximum_beta_difference=float(max(abs(actual[0]-expected[0]))),
                                scale_difference=float(abs(actual[1]-expected[1])),**d))
    traced = trace_dr(X,y,.2,tol=1e-7)
    np.testing.assert_allclose(traced[0],expected[0],atol=1e-11,rtol=1e-11)
    np.testing.assert_allclose(traced[1],expected[1],atol=1e-11,rtol=1e-11)
    save(dict(source=source_identity(),checks=records,trace_matches_native=True),destination/'adapter-audit.json')
    save(capture([destination/'adapter-audit.json'],inputs=[ROOT/'sources/classo-pr60.json'],
                 configuration={'scope':'untimed native/prepared and trace equivalence'}),destination/'adapter-audit.provenance.json')
    print(json.dumps(records,indent=2))


if __name__ == '__main__':
    main()
