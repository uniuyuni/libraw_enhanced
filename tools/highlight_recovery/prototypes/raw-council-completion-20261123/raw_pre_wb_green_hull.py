"""Reject unsupported RAW green detail and separate planar illumination."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from scipy.ndimage import gaussian_filter

from appearance_core_majority import O, render
from appearance_local_curvature import evaluate
from appearance_local_detail import normalized
from highlight_raw_luminance import local_plane
sys.path.insert(0,str(O.parent/'raw-ratio-propagation-20261117'))
from hull import enclosed
import raw_pre_wb_paired as paired


def recover(d,current):
    g = d['valid'] & (d['cfa'] == 1) & (d['mosaic'] > 0)
    log_raw = np.log(np.where(g,d['mosaic'].astype(float),1.))
    appearance, info = render(d,current)
    active = (np.any(appearance!=current,axis=-1) & (current>0).all(-1))
    outputs = dict(fusion=current,majority=appearance)
    metadata = {}
    if active.any():
        local_hull = enclosed(g,3)
        simple,_ = normalized(log_raw,g,3.)
        plane, plane_known, _ = local_plane(log_raw,g.astype(float),radius=3)
        structures = [
            ('green_hull', simple, g, local_hull),
            ('green_plane_hull', plane, g & plane_known & local_hull, local_hull),
        ]
        for name, baseline, sample, support in structures:
            residual = np.where(sample,log_raw-baseline,0.)
            detail,field = normalized(residual,sample,1.5)
            use = active & field & support
            taper = gaussian_filter(use.astype(float),1.,truncate=2.)
            multiplier = np.exp(detail[use]*taper[use])
            floor = d['before'][...,1][use]/current[...,1][use]
            out = current.astype(float).copy()
            out[use] = current[use]*np.maximum(multiplier,floor)[:,None]
            out[...,1][use] = np.maximum(out[...,1][use],d['before'][...,1][use])
            assert np.isfinite(out).all() and np.array_equal(out[~use],current[~use])
            outputs[name] = out
            metadata[name] = dict(supported=int(use.sum()),
                floor=int((floor>multiplier).sum()),
                field_p95=float(np.quantile(abs(detail[use]),.95)) if use.any() else 0.)
    else:
        for name in ('green_hull','green_plane_hull'):
            outputs[name] = current.copy()
            metadata[name] = dict(supported=0,floor=0,field_p95=0.)
    return outputs, dict(initial_appearance=info['changed'],metadata=metadata)


if __name__ == '__main__':
    Path(sys.argv[1]).write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cases=evaluate(recovery=recover),wb=paired.evaluate(recovery=recover)),
        indent=2,allow_nan=False)+'\n')

