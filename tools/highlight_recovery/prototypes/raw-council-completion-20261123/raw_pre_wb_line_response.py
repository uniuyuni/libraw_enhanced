"""Measure the reproduced fine-line response with and without the same stripe."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

from appearance_core_majority import (
    RAW, native, derive_preserve_mask, headroom_weight, retain_green,
    masked_recovery, propagate,
)
from appearance_local_curvature import scene
from raw_pre_wb_green_factor import recover as factor
from raw_pre_wb_green_hull import recover as hull


def replay(truth,cfa,wb,path,coef,recovery=None):
    raw = np.take_along_axis(truth,cfa[...,None],axis=-1)[...,0]
    valid = raw < 1.
    mosaic = np.minimum(raw,1.).astype(np.float32)
    before = native.demosaic(np.pad(mosaic,12,mode='reflect'),path,
                            np.r_[wb,wb[1]],1.)[12:-12,12:-12]
    weight = headroom_weight(mosaic,cfa,~valid,np.ones(3))
    core = derive_preserve_mask(valid,cfa)
    stage = native.recover(before,.5,white_average=True)
    base,_ = retain_green(before,stage,masked_recovery(before,stage,weight),weight)
    current,_,_ = propagate(mosaic,cfa,valid,wb,before,base,weight,core,y_coeff=coef)
    d = dict(mosaic=mosaic,cfa=cfa,valid=valid,wb=wb,before=before,
             weight=weight,core=core,base=base,y_coeff=coef)
    if recovery is not None:
        return d,recovery(d,current)[0]
    a,_ = factor(d,current)
    b,_ = hull(d,current)
    outputs = {k:(a|b)[k] for k in ('fusion','green_on_fusion','green_hull','green_plane_hull')}
    return d,outputs


def evaluate(sensor,gains,*,recovery=None):
    d,_,stripe_truth,mask,_ = scene(sensor,0,'reflection')
    cfa,coeff = d['cfa'],d['y_coeff']
    yy,xx = np.indices(mask.shape)
    x,y = xx-119.5,yy-119.5
    u,v = .8*x+.6*y,-.6*x+.8*y
    distance = v+.23*u-43.
    diffuse = .18 + 5.4*np.exp(-((u/41.)**2+(v/34.)**2))
    line = .20*np.exp(-(distance/1.26)**2)
    smooth_truth = stripe_truth*(diffuse/(diffuse+line))[...,None]
    wb = np.array(gains,dtype=np.float32)
    header = RAW['_DSF4124' if sensor=='xtrans' else 'IMGP1858']
    on,present = replay(stripe_truth,cfa,wb,header,coeff,recovery)
    off,absent = replay(smooth_truth,cfa,wb,header,coeff,recovery)
    compare = mask & ~on['core'] & ~off['core']
    inside = compare & (abs(distance)<=1.5)
    fringe = compare & (abs(distance)>3.) & (abs(distance)<=6.)
    assert inside.any() and fringe.any()
    wanted = ((stripe_truth-smooth_truth)*wb)@coeff
    metrics = {}
    for name,rgb in present.items():
        contrast = (rgb-absent[name])@coeff
        deviation = contrast - wanted
        metrics[name] = dict(
            line_response_mae=float(abs(deviation[inside]).mean()),
            fringe_response_mae=float(abs(deviation[fringe]).mean()),
            mean_response=float(contrast[inside].mean()))
    return dict(line_sites=int(inside.sum()), fringe_sites=int(fringe.sum()),
                mean_actual_response=float(wanted[inside].mean()),metrics=metrics)


if __name__ == '__main__':
    cases = {}
    for sensor in ('bayer','xtrans'):
        for label,wb in [('unit',(1.,1.,1.)),('nonunit',(1.8,1.,1.65))]:
            cases[f'{sensor}_{label}'] = evaluate(sensor,wb)
    Path(sys.argv[1]).write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),cases=cases),
        indent=2,allow_nan=False)+'\n')

