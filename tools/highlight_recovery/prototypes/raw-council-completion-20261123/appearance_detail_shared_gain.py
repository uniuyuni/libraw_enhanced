"""Require agreement across channels for the scalar luminance correction."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter

from appearance_local_detail import normalized
from appearance_detail_bandpass import bandpass
from appearance_local_curvature import evaluate
import appearance_stage_factor as stage


def shared_gain(d,current):
    images, stats = bandpass(d,current)
    local = images['local']
    active = np.any(images['majority']!=current,axis=-1)
    active &= (current>0).all(-1) & (local>0).all(-1)
    delta = np.zeros(active.shape)
    delta[active] = np.median(np.log(local[active]/current[active]),axis=-1)
    broad,_ = normalized(delta,active,3.)
    gain = np.exp((delta-broad)[active]*gaussian_filter(active.astype(float),1.,truncate=2.)[active])
    minimum = d['before'][...,1][active]/current[...,1][active]
    out = current.astype(float).copy()
    out[active] = current[active]*np.maximum(gain,minimum)[:,None]
    out[...,1][active] = np.maximum(out[...,1][active],d['before'][...,1][active])
    assert np.isfinite(out).all() and np.array_equal(out[~active],current[~active])
    images['shared_gain'] = out
    stats['supported_raw_color']=0
    return images,stats


if __name__ == '__main__':
    stage.combine = shared_gain
    Path(sys.argv[1]).write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        wb_control=stage.evaluate(wb_control=True),cases=evaluate(recovery=shared_gain)),
        indent=2,allow_nan=False)+'\n')

