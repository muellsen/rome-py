"""Sun--Zhou--Fan Section 6.1 calibration, with an explicit penalty audit."""
import numpy as np


def calibrate(y,p,c_tau,c_lambda=None,*,penalty_scaling='printed'):
    """Use population response SD and t=log(n) on the fitting observations.

    The published Section 6.1 prints sqrt(n_eff/t) for both parameters.
    The reciprocal penalty scaling is a separate sensitivity analysis,
    motivated by the decreasing penalty order in Theorem 3. It is never
    substituted for the printed formula without an explicit argument.
    """
    y=np.asarray(y,dtype=float)
    n=len(y)
    if n<=1 or p<1 or c_tau<=0 or (c_lambda is not None and c_lambda<=0):
        raise ValueError('Positive dimensions and calibration constants required')
    if penalty_scaling not in ('printed','reciprocal_sensitivity'):
        raise ValueError('Unknown penalty calibration')
    effective=n if p<n else n/np.log(p)
    t=np.log(n);sd=float(np.std(y,ddof=0))
    factor=float(np.sqrt(effective/t))
    threshold=float(c_tau*sd*factor)
    penalty=None if c_lambda is None else float(c_lambda*sd*(factor if penalty_scaling=='printed' else 1/factor))
    return dict(threshold=threshold,penalty=penalty,response_sd=sd,
                effective_sample_size=float(effective),confidence=float(t),
                penalty_scaling=penalty_scaling)
