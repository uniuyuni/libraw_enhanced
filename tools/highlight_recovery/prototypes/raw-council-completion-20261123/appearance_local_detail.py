"""Transfer colour-specific observed detail after removing its common smooth part."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from scipy.ndimage import gaussian_filter

import appearance_local_curvature as trial
from appearance_core_majority import render


def normalized(values, sites, sigma):
    weight = gaussian_filter(sites.astype(float), sigma, truncate=2.)
    accepted = weight > 1e-10
    out = np.divide(gaussian_filter(np.where(sites, values, 0.),sigma,truncate=2.),
                    weight, out=np.zeros_like(weight),where=accepted)
    return out, accepted


def transfer(d, current):
    appearance, info = render(d, current)
    use = np.any(appearance != current, axis=-1)
    use &= (appearance > 0).all(-1) & (current > 0).all(-1)
    output = appearance.copy()
    v, c, m, wb = (d[k] for k in ('valid','cfa','mosaic','wb'))
    own = np.take_along_axis(appearance,c[...,None],-1)[...,0]
    valid = v & (m > 0) & (own > 0)
    residual = np.zeros_like(own,dtype=float)
    residual[valid] = np.log(m[valid].astype(float)*wb[c[valid]]/own[valid])
    channel_support = np.zeros_like(appearance,dtype=bool)
    if use.any():
        broad = [normalized(residual,valid&(c==k),3.) for k in range(3)]
        fields = np.stack([v for v,_ in broad],-1)
        supported = np.stack([ok for _,ok in broad],-1)
        general = np.divide(fields.sum(-1),supported.sum(-1),
                            out=np.zeros(use.shape),where=supported.any(-1))
        independently_supported = supported.all(-1)
        detail = residual-general
        for k in range(3):
            samples = valid & (c == k) & independently_supported
            correction, support = normalized(detail,samples,1.5)
            allowed = use & support
            channel_support[...,k] = allowed
            # Apply only in the interval already explained by the two existing
            # outputs. One channel's detail cannot move the other two channels.
            signal = appearance[...,k][allowed]
            endpoint = np.log(current[...,k][allowed]/signal)
            applied = np.clip(correction[allowed],np.minimum(endpoint,0.),np.maximum(endpoint,0.))
            output[...,k][allowed] = signal*np.exp(applied)
        output[...,1][use] = np.maximum(output[...,1][use],d['before'][...,1][use])
    keep = d['core'] | (d['weight']==0) | (d['base']<0).any(-1)
    assert np.array_equal(output[keep],current[keep]) and np.isfinite(output).all()
    assert np.array_equal(output[~use],current[~use])
    return dict(fusion=current, majority=appearance, local=output), dict(
        initial_appearance=info['changed'], changed=int(np.any(output != current,axis=-1).sum()),
        detail_support_rgb=channel_support.sum((0,1)).tolist())


if __name__ == '__main__':
    cases = trial.evaluate(recovery=transfer)
    Path(sys.argv[1]).write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cases=cases),indent=2,allow_nan=False)+'\n')

