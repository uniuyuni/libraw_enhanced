"""Preserve measured curvature in the neighbourhood of an appearance edit."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, maximum_filter

from appearance_core_majority import (
    C, EXE, O, R, RAW, apply, derive_preserve_mask, headroom_weight, load,
    masked_recovery, native, propagate, read, render, retain_green, score,
)


def witnessed_reduction(d, current, prior, *, tangent=None):
    """Estimate which measured triplets favour retaining the current detail."""
    c, v, m, wb = (d[k] for k in ('cfa','valid','mosaic','wb'))
    obs = m.astype(float) * wb[c]
    source = np.take_along_axis(current, c[..., None], axis=-1)[..., 0]
    proposal = np.take_along_axis(prior, c[..., None], axis=-1)[..., 0]
    good = v & (obs > 0) & (source > 0) & (proposal > 0)
    fields = [np.log(np.where(good, a, 1.)) for a in (obs, source, proposal)]
    cover = np.zeros(v.shape, np.uint8)
    loss = np.zeros(v.shape, float)
    h, w = v.shape
    for direction, (dy, dx) in enumerate(((0,1),(1,0),(1,1),(1,-1))):
        seen = np.zeros_like(good)
        # First independently valid symmetric pair per direction.
        for step in (1,2,3,4,5,6):
            i, j = dy*step, dx*step
            iy, ix = abs(i), abs(j)
            center = np.s_[iy:h-iy,ix:w-ix]
            low = np.s_[iy-i:h-iy-i,ix-j:w-ix-j]
            high = np.s_[iy+i:h-iy+i,ix+j:w-ix+j]
            use = (good[center] & good[low] & good[high] & ~seen[center] &
                   (c[center] == c[low]) & (c[center] == c[high]))
            if tangent is not None:
                use &= tangent[center] == direction
            if not use.any():
                continue
            seen[center] |= use
            raw, base, fill = [2*f[center][use] - f[low][use] - f[high][use] for f in fields]
            a, b = base - fill, raw - fill
            # When observed curvature favours the old output, project the desired
            # curvature onto the interval between the log-space endpoints.
            changed = abs(a) > 64 * np.finfo(float).eps
            keep = np.zeros(a.shape)
            keep[changed] = np.clip(b[changed] / a[changed], 0., 1.)
            keep[abs(raw - base) >= abs(raw - fill)] = 0.
            for region in (center, low, high):
                loss[region][use] = np.maximum(loss[region][use], keep)
                cover[region][use] += 1
    # A six-pixel witness can straddle different CFA locations; dilate to
    # neighbouring RGB pixels and taper rather than forming a CFA lattice.
    keep = gaussian_filter(maximum_filter(loss, size=5), 1.)
    return keep, cover


def recover(d, current, *, witness=witnessed_reduction):
    prior, info = render(d, current)
    keep, cover = witness(d, current, prior)
    changed = np.any(prior != current, axis=-1)
    active = changed & (current > 0).all(-1) & (prior > 0).all(-1)
    out = current.astype(float).copy()
    out[active] = prior[active]
    mixed = active & (keep > 0)
    out[mixed] = np.exp((1. - keep[mixed, None])*np.log(prior[mixed]) +
                        keep[mixed, None]*np.log(current[mixed]))
    out[active, 1] = np.maximum(out[active, 1], d['before'][active, 1])
    protected = d['core'] | (d['weight'] == 0) | (d['base'] < 0).any(-1)
    assert np.isfinite(out).all() and np.array_equal(out[protected], current[protected])
    assert np.array_equal(out[~active], current[~active])
    assert (out[...,1][active] >= d['before'][...,1][active]).all()
    for_guard = dict(initial_appearance=info['changed'], changed=int(np.any(out != current, axis=-1).sum()),
                     direct_witness=int((active & (cover>0)).sum()),
                     protected_by_taper=int(mixed.sum()),
                     retained_fraction_mean=float(keep[active].mean()) if active.any() else 0.)
    return dict(fusion=current, majority=prior, local=out), for_guard


def scene(sensor, phase, kind):
    path = RAW['_DSF4124' if sensor == 'xtrans' else 'IMGP1858']
    p = np.array([int(v) for v in subprocess.check_output(
        [str(EXE), str(path)], text=True).split()]).reshape(6,6)
    yy, xx = np.indices((240,240))
    x, y = xx-119.5, yy-119.5
    u, v = .8*x+.6*y, -.6*x+.8*y
    r = np.sqrt((u/41.)**2 + (v/34.)**2)
    line_dist = v + .23*u - 43.
    intensity = .18 + 5.4*np.exp(-r*r) + .20*np.exp(-(line_dist/1.26)**2)
    coeff, wb = np.array([.2126,.7152,.0722]), np.ones(3)
    if kind == 'warm':
        transition = 1. / (1. + np.exp(-10.*(r-1.25)))
    else:
        transition = (.72*u-.69*v > 1.5).astype(float)
    q0, q1 = (np.array([1.18,.88,.58]), np.array([1.12,.72,1.12]))
    q0, q1 = q0/(q0@coeff), q1/(q1@coeff)
    truth = intensity[...,None] * (q0 + transition[...,None]*(q1-q0))
    cfa = p[(yy+phase)%6,(xx+phase)%6].astype(np.uint8)
    raw = np.take_along_axis(truth, cfa[...,None],axis=-1)[...,0]
    mosaic = np.minimum(1.,raw).astype(np.float32)
    valid = raw < 1.
    pad = ((12+phase,12),(12+phase,12))
    before = native.demosaic(np.pad(mosaic,pad,mode='reflect'),path,
                             np.ones(4,np.float32),1.)[12+phase:-12,12+phase:-12]
    core = derive_preserve_mask(valid,cfa)
    weight = headroom_weight(mosaic,cfa,~valid,wb)
    bridge = load(R/'tests/results/rb-blend-support-v1/bridge/no-rb.dylib')
    stage = apply(bridge,before,.5,3)
    base,_ = retain_green(before,stage,masked_recovery(before,stage,weight),weight)
    current,_,_ = propagate(mosaic,cfa,valid,wb,before,base,weight,core,y_coeff=coeff)
    d = dict(base=base,before=before,valid=valid,cfa=cfa,y_coeff=coeff,core=core,
             weight=weight,mosaic=mosaic,wb=wb)
    mask = binary_dilation(~valid,iterations=8)&~core&(truth.min(-1)<1.)
    line = mask & (abs(line_dist)<=1.5)
    return d,current,truth,mask,line


def evaluate(*, witness=witnessed_reduction, recovery=None):
    if recovery is None:
        recovery = lambda d,current: recover(d,current,witness=witness)
    cases = {}
    for name in ('sun','flower_petals','flower_leaf','sky','room'):
        d, current = read(C/name/'inputs.npz'), read(C/name/'result.npz')['ratio']
        outputs, metrics = recovery(d,current)
        mask = d['roi'] & (d['weight']>0) & ~d['core']
        if name == 'sun':
            z = read(R/'tests/results/local-highlight-fill-v2/linear.npz')
            truth, mask = z['colour-y'], z['affected']
            metrics['solar_rgb'] = {k: float(abs(v[mask]-truth[mask]).mean()) for k,v in outputs.items()}
        metrics['hf_RMS'] = {}
        for k,v in outputs.items():
            y = v@d['y_coeff']
            metrics['hf_RMS'][k] = float(np.sqrt(np.mean((y-gaussian_filter(y,1.))[mask]**2)))
        cases[name] = metrics
    old = C.parent
    name = 'warm_to_neutral'
    d = read(old/(name+'-colour-pair-inputs.npz'))
    current = read(old/(name+'-colour-pair.npz'))['current']
    outputs, metrics = recovery(d,current)
    truth = read(R/'tests/results/no-rb-synthetic'/(name+'.npz'))['truth']
    mask = binary_dilation(~d['valid'],iterations=8)&(truth.min(-1)<1.)
    metrics['score'] = {k: score(v,truth,mask,mask,d['y_coeff']) for k,v in outputs.items()}
    cases['old_warm'] = metrics
    for kind in ('warm','reflection'):
        for sensor in ('bayer','xtrans'):
            for phase in (0,1):
                d,current,truth,mask,line = scene(sensor,phase,kind)
                outputs,metrics = recovery(d,current)
                metrics['score'] = {k: score(v,truth,mask,line,d['y_coeff']) for k,v in outputs.items()}
                cases[f'{kind}_{sensor}_{phase}'] = metrics
    return cases


if __name__ == '__main__':
    report = dict(code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  cases=evaluate())
    Path(sys.argv[1]).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')

