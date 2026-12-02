"""Estimate a local luminance correction from matched pre-WB CFA residuals."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from scipy.ndimage import gaussian_filter

from appearance_local_detail import normalized
from appearance_local_curvature import evaluate
from appearance_core_majority import render
import appearance_stage_factor as stage


def derive_gain(d, reference, *, use_all_channels):
    m,c,v,wb = (d[k] for k in ('mosaic','cfa','valid','wb'))
    own = np.take_along_axis(reference,c[...,None],-1)[...,0].astype(float) / wb[c]
    valid = v & (m>0) & (own>0)
    residual = np.zeros(m.shape,float)
    residual[valid] = np.log(m[valid].astype(float)/own[valid])
    # Both observed and predicted signals use exactly the same CFA positions.
    # Only the change relative to the per-colour smooth residual is transferred.
    detail, support = [], []
    for k in ((0,1,2) if use_all_channels else (1,)):
        keep = valid & (c==k)
        broad,_ = normalized(residual,keep,3.)
        narrow,ok = normalized(residual-broad,keep,1.5)
        detail.append(narrow)
        support.append(ok)
    values,supported = np.stack(detail,-1),np.stack(support,-1)
    count = supported.sum(-1)
    delta = np.divide(np.sum(values,axis=-1),count,out=np.zeros_like(residual),where=count>0)
    return delta,count


def recover(d,current):
    appearance, metadata = render(d,current)
    editable = np.any(appearance!=current,axis=-1) & (current>0).all(-1)
    images = dict(fusion=current,majority=appearance)
    use_stats = {}
    for name,source,all_colors in (
        ('matched_green',current,False),
        ('matched_all',current,True),
        ('raw_delta_to_neutral',d.get('before_pre_wb',d['before']),True),
    ):
        # If a separately decoded neutral reference is available, project it
        # only for derive_gain's consistent mapping to actual pre-WB samples.
        if name == 'raw_delta_to_neutral':
            source = source.astype(float)*d['wb'] if 'before_pre_wb' in d else source
        detail,support = derive_gain(d,source,use_all_channels=all_colors)
        use = editable & (support>0)
        transition = gaussian_filter(use.astype(float),1.,truncate=2.)
        out = current.astype(float).copy()
        proposal = np.exp(detail[use]*transition[use])
        lower = d['before'][...,1][use]/current[...,1][use]
        out[use] = current[use]*np.maximum(proposal,lower)[:,None]
        out[...,1][use] = np.maximum(out[...,1][use],d['before'][...,1][use])
        assert np.array_equal(out[~use],current[~use]) and np.isfinite(out).all()
        images[name] = out
        use_stats[name] = dict(
            pixels=int(use.sum()), lower_binds=int((lower>proposal).sum()),
            changed=int(np.any(out!=current,axis=-1).sum()),
            max_log_gain=float(abs(detail[use]).max()) if use.any() else 0.)
    return images, dict(supported_raw_color=0,initial_appearance=metadata['changed'],
                        use=use_stats)


if __name__ == '__main__':
    stage.combine = recover
    cases = evaluate(recovery=recover)
    wb = stage.evaluate(wb_control=True)
    Path(sys.argv[1]).write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cases=cases, wb_control=wb),indent=2,allow_nan=False)+'\n')

