"""Transfer only the spatially varying luminance correction at fixed colour."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter

from appearance_local_detail import normalized, transfer
from appearance_local_curvature import evaluate


def bandpass(d,current):
    images, info = transfer(d,current)
    coef = d['y_coeff']
    local = images['local']
    active = np.any(images['majority'] != current,axis=-1)
    active &= (current>0).all(-1) & (local>0).all(-1)
    base_y, local_y = current@coef,local@coef
    valid = active & (base_y>0) & (local_y>0)
    delta = np.zeros(valid.shape,float)
    delta[valid] = np.log(local_y[valid]/base_y[valid])
    coarse, _ = normalized(delta, valid, 3.)
    high = delta - coarse
    # Taper the new structure across the boundary of the edit.
    taper = gaussian_filter(valid.astype(float),1.,truncate=2.)
    out = current.astype(float).copy()
    gain = np.exp(high[valid]*taper[valid])
    minimum = d['before'][...,1][valid]/current[...,1][valid]
    changed_gain = np.maximum(gain,minimum)
    out[valid] = current[valid]*changed_gain[:,None]
    out[...,1][valid] = np.maximum(out[...,1][valid],d['before'][...,1][valid])
    assert np.array_equal(out[~valid],current[~valid]) and np.isfinite(out).all()
    assert np.array_equal(out[d['core']|(d['weight']==0)],current[d['core']|(d['weight']==0)])
    images['bandpass_Y'] = out
    info['bandpass_floor'] = int((gain < minimum).sum())
    return images, info


if __name__ == '__main__':
    cases = evaluate(recovery=bandpass)
    Path(sys.argv[1]).write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cases=cases), indent=2, allow_nan=False)+'\n')

