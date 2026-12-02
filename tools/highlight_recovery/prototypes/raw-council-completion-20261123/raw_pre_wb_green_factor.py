"""Transfer pre-WB green structure while keeping the chosen RGB colour."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

from appearance_core_majority import render
from appearance_local_curvature import evaluate
from appearance_local_detail import normalized
import raw_pre_wb_paired as paired


def recover(d,current):
    g = d['valid'] & (d['cfa']==1) & (d['mosaic']>0)
    log_raw = np.log(np.where(g,d['mosaic'].astype(float),1.))
    low,_ = normalized(log_raw,g,3.)
    detail,supported = normalized(log_raw-low,g,1.5)
    appearance, info = render(d,current)
    active = np.any(appearance!=current,axis=-1) & (current>0).all(-1) & supported
    coef = d['y_coeff']
    outputs = dict(fusion=current,majority=appearance)
    floors = {}
    for name,source,colour in (
        ('green_on_fusion',current,current),
        ('green_on_appearance',appearance,appearance),
        ('green_appearance_Y_fusion_q',appearance,current),
    ):
        y = (source[active]@coef)*np.exp(detail[active])
        q = colour[active]/(colour[active]@coef)[:,None]
        floor = d['before'][...,1][active]
        min_y = floor/q[:,1]
        out = current.astype(float).copy()
        out[active] = np.maximum(y,min_y)[:,None]*q
        out[...,1][active] = np.maximum(out[...,1][active],floor)
        assert np.isfinite(out).all() and np.array_equal(out[~active],current[~active])
        outputs[name] = out
        floors[name] = int((min_y>y).sum())
    return outputs, dict(initial_appearance=info['changed'],support=int(active.sum()),floors=floors)


if __name__ == '__main__':
    Path(sys.argv[1]).write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cases=evaluate(recovery=recover),wb=paired.evaluate(recovery=recover)),
        indent=2,allow_nan=False)+'\n')

