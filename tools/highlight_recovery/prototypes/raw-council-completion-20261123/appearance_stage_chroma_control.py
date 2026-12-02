"""Use paired native stage outputs to bound a chroma appearance correction."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

from appearance_anchor_chroma import log_chroma
from appearance_core_majority import R, native, read
from appearance_local_curvature import evaluate
from raw_pre_wb_green_hull import recover as green
import raw_pre_wb_paired as paired


def project(source, style, difference):
    direction = style-source
    square = np.sum(direction**2,axis=1)
    numer = np.sum(direction*difference,axis=1)
    blend = np.divide(numer,square,out=np.zeros_like(square),where=square>1e-18)
    return source+np.clip(blend,0.,1.)[:,None]*direction


def recover(d,current):
    images, meta = green(d,current)
    prior = images['majority']
    baseline = images['green_plane_hull']
    active = np.any(prior!=current,axis=-1) & (baseline>0).all(-1) & (prior>0).all(-1)
    if not active.any():
        images.update(white_effect=baseline.copy(),fusion_effect=baseline.copy())
        meta['colour_updates'] = [0,0]
        return images,meta
    frozen = read(R/'tests/results/original-sun-comparison/linear.npz')
    before = d['before']
    if np.array_equal(before,frozen['before']):
        on,off=frozen['on'],frozen['off']
    else:
        on=native.recover(before,.5,white_average=True)
        off=native.recover(before,.5,white_average=False)
    coeff = d['y_coeff']
    active &= (on>0).all(-1) & (off>0).all(-1) & (d['base']>0).all(-1)
    old,style,stage = [log_chroma(img[active].astype(float)) for img in (baseline,prior,d['base'])]
    white_effect = log_chroma(off[active].astype(float))-log_chroma(on[active].astype(float))
    out_y = baseline[active]@coeff
    floor = before[...,1][active]
    counts = []
    for name,difference in [('white_effect',white_effect),('fusion_effect',stage-old)]:
        result = project(old,style,difference)
        change = np.any(result!=old,axis=1)
        colour = np.column_stack((np.exp(result[:,0]),np.ones(len(result)),np.exp(result[:,1])))
        q = colour/(colour@coeff)[:,None]
        adjusted = q*np.maximum(out_y,floor/q[:,1])[:,None]
        adjusted[:,1]=np.maximum(adjusted[:,1],floor)
        out = baseline.copy()
        block = out[active].copy()
        block[change] = adjusted[change]
        out[active]=block
        assert np.isfinite(out).all() and np.array_equal(out[~active],baseline[~active])
        images[name]=out
        counts.append(int(change.sum()))
    meta['colour_updates']=counts
    meta['white_nonzero']=int(np.any(abs(white_effect)>1e-8,axis=-1).sum())
    return images,meta


if __name__ == '__main__':
    Path(sys.argv[1]).write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cases=evaluate(recovery=recover),wb=paired.evaluate(recovery=recover)),
        indent=2,allow_nan=False)+'\n')

