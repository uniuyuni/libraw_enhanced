"""Apply structure-aligned interpolation to pre-WB green detail."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from scipy.ndimage import convolve, gaussian_filter

from appearance_core_majority import render
from appearance_local_curvature import evaluate
from appearance_local_detail import normalized
from raw_pre_wb_green_hull import local_plane, enclosed
import raw_pre_wb_paired as paired
import raw_pre_wb_line_response as response


ANGLES = np.arange(4)*np.pi/4.


def directional_fields(residual,samples):
    guide,_ = normalized(residual,samples,1.2)
    dy,dx = np.gradient(guide)
    a,b,c = (gaussian_filter(s,1.5) for s in (dx*dx,dx*dy,dy*dy))
    anisotropy = np.hypot(a-c,2*b)
    coherence = np.divide(anisotropy,a+c,out=np.zeros_like(a),where=(a+c)>1e-14)
    tangent = .5*np.arctan2(2*b,a-c)+np.pi/2.
    # Blend angle bins smoothly. The support test remains separate from the
    # learned direction, with kernels centred on each applied pixel.
    y,x = np.mgrid[-3:4,-3:4]
    iso, known = normalized(residual,samples,.9)
    accumulated, denom = np.zeros_like(iso),np.zeros_like(iso)
    for angle in ANGLES:
        u,v = x*np.cos(angle)+y*np.sin(angle),-x*np.sin(angle)+y*np.cos(angle)
        kernel = np.exp(-.5*((u/1.5)**2+(v/.65)**2))
        mass = convolve(samples.astype(float),kernel,mode='constant')
        values = convolve(residual,kernel,mode='constant')
        blend = np.maximum(0.,1. - abs((tangent-angle+np.pi/2.)%np.pi-np.pi/2.)/(np.pi/4.))
        accumulated += blend*values
        denom += blend*mass
    directed = np.divide(accumulated,denom,out=iso.copy(),where=denom>1e-8)
    result = iso+coherence*(directed-iso)
    return dict(isotropic_narrow=iso,aligned=result),known,coherence


def recover(d,current):
    prior,info = render(d,current)
    region = np.any(prior!=current,axis=-1)&(current>0).all(-1)
    outputs = dict(fusion=current,majority=prior)
    stats = dict(initial_appearance=info['changed'])
    if not region.any():
        for mode in ('isotropic_narrow','aligned'):
            outputs[mode]=current.copy()
        return outputs,stats
    g = d['valid'] & (d['cfa']==1) & (d['mosaic']>0)
    log_raw = np.log(np.where(g,d['mosaic'].astype(float),1.))
    plane,supported,_ = local_plane(log_raw,g.astype(float),radius=3)
    hull = enclosed(g,3)
    sample = g&supported&hull
    residual = np.where(sample,log_raw-plane,0.)
    fields,field_support,coherence = directional_fields(residual,sample)
    use = region & hull & field_support
    taper = gaussian_filter(use.astype(float),1.,truncate=2.)
    lower = d['before'][...,1][use]/current[...,1][use]
    for name,field in fields.items():
        out = current.astype(float).copy()
        gain = np.exp(field[use]*taper[use])
        out[use] = current[use]*np.maximum(lower,gain)[:,None]
        out[...,1][use]=np.maximum(out[...,1][use],d['before'][...,1][use])
        assert np.isfinite(out).all() and np.array_equal(out[~use],current[~use])
        outputs[name]=out
    stats.update(supported=int(use.sum()),mean_coherence=float(coherence[use].mean()) if use.any() else 0.)
    return outputs,stats


if __name__ == '__main__':
    line = {}
    for sensor in ('bayer','xtrans'):
        for k,wb in [('unit',(1.,1.,1.)),('nonunit',(1.8,1.,1.65))]:
            line[f'{sensor}_{k}']=response.evaluate(sensor,wb,recovery=recover)
    Path(sys.argv[1]).write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        line_response=line,cases=evaluate(recovery=recover),
        wb=paired.evaluate(recovery=recover)),indent=2,allow_nan=False)+'\n')

