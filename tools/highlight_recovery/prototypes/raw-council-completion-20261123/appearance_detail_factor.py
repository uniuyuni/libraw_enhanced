"""Isolate luminance and chromaticity gains from the local residual candidate."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from appearance_local_detail import transfer
from appearance_local_curvature import evaluate


def components(d,current):
    images, info = transfer(d,current)
    local = images['local']
    majority = images['majority']
    coef = d['y_coeff']
    active = (np.any(majority != current,axis=-1) &
              (current > 0).all(-1) & (local > 0).all(-1) & (majority > 0).all(-1))
    keep = ~active
    luminances = {k: rgb[active]@coef for k,rgb in images.items()}
    chroma = {k: rgb[active]/luminances[k][:,None] for k,rgb in images.items()}
    floor = d['before'][...,1][active].astype(float)
    checks = {}
    for mode, yi, qi in (
        ('detail_Y', 'local', 'fusion'),
        ('detail_q', 'fusion', 'local'),
        ('harmonic_Y', 'majority', 'fusion'),
        ('harmonic_q', 'fusion', 'majority'),
        ('detail_Y_harmonic_q', 'local', 'majority'),
        ('harmonic_Y_detail_q', 'majority', 'local'),
    ):
        y = luminances[yi]
        q = chroma[qi]
        assert (q[:,1] > 0).all()
        minimum_luminance = floor/q[:,1]
        out = current.astype(float).copy()
        applied = np.maximum(y,minimum_luminance)
        out[active] = q*applied[:,None]
        out[...,1][active] = np.maximum(out[...,1][active],floor)
        assert (out[...,1][active] >= floor).all()
        assert np.array_equal(out[keep],current[keep]) and np.isfinite(out).all()
        images[mode] = out
        checks[mode] = dict(floor_sites=int((minimum_luminance>y+1e-10).sum()),
                            floor_y_cost=float(np.mean(applied-y)) if active.any() else 0.,
                            max_q_error=float(abs((out[active]/(out[active]@coef)[:,None])-q).max())
                            if active.any() else 0.)
    info['factor'] = checks
    return images, info


if __name__ == '__main__':
    cases = evaluate(recovery=components)
    out = dict(code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), cases=cases)
    Path(sys.argv[1]).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')

