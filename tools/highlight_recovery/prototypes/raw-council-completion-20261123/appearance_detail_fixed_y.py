"""Apply RAW-derived chroma without changing the luminance already selected."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

from appearance_detail_combined import combine
from appearance_local_curvature import evaluate


def retain_luma(d,current):
    images, report = combine(d,current)
    luma_out = images['bandpass_Y']
    donor = images['independent_q_and_bandpass_Y']
    coef = d['y_coeff']
    active = np.any(luma_out != donor,axis=-1)
    y = luma_out[active]@coef
    q_a = luma_out[active]/y[:,None]
    q_b = donor[active]/(donor[active]@coef)[:,None]
    q_min = d['before'][...,1][active]/y
    blend = np.ones_like(y)
    needs_projection = q_b[:,1] < q_min
    denom = q_a[needs_projection,1] - q_b[needs_projection,1]
    numerator = q_a[needs_projection,1] - q_min[needs_projection]
    projected = np.divide(numerator,denom,out=np.zeros_like(denom),where=denom > 0.)
    blend[needs_projection] = np.clip(projected,0.,1.)
    estimate = luma_out.copy()
    estimate[active] = (q_a+blend[:,None]*(q_b-q_a))*y[:,None]
    estimate[...,1][active] = np.maximum(estimate[...,1][active],d['before'][...,1][active])
    denom = np.maximum(1.,abs(y))
    deviation = float(np.max(abs(estimate[active]@coef-y)/denom)) if active.any() else 0.
    assert deviation < 1e-13
    keep = d['core'] | (d['weight']==0) | (current<0).any(-1)
    assert np.isfinite(estimate).all() and np.array_equal(estimate[keep],current[keep])
    images['independent_q_fixed_Y'] = estimate
    report['constrained_colour_sites'] = int(needs_projection.sum())
    report['deviation_luma_relative'] = deviation
    return images, report


if __name__ == '__main__':
    Path(sys.argv[1]).write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cases=evaluate(recovery=retain_luma)), indent=2,allow_nan=False)+'\n')

