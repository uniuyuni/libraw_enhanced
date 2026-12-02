"""Stress the luminance candidate with frozen clipping noise perturbations."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_dilation

from appearance_core_majority import (R, RAW, apply, derive_preserve_mask, headroom_weight,
                                     load, masked_recovery, native, propagate, retain_green, score)
from appearance_local_curvature import scene
from appearance_detail_fixed_y import retain_luma


def test(sensor, scene_kind):
    d, _, truth, _, _ = scene(sensor,0,scene_kind)
    cfa = d['cfa']
    # Arbitrary common perturbation model for stress testing, not a camera
    # calibration: white 1.0 with independent signal-dependent variance.
    expected = np.take_along_axis(truth,cfa[...,None],axis=-1)[...,0]
    rng = np.random.default_rng(420099 if sensor == 'bayer' else 420100)
    measured = expected + rng.standard_normal(expected.shape)*np.sqrt(expected/16000. + .001**2)
    mosaic = np.minimum(1.,measured).astype(np.float32)
    valid = measured < 1.
    path = RAW['_DSF4124' if sensor=='xtrans' else 'IMGP1858']
    before = native.demosaic(np.pad(mosaic,12,mode='reflect'),path,
                             np.ones(4,np.float32),1.)[12:-12,12:-12]
    core = derive_preserve_mask(valid,cfa)
    weight = headroom_weight(mosaic,cfa,~valid,d['wb'])
    lib = load(R/'tests/results/rb-blend-support-v1/bridge/no-rb.dylib')
    stage = apply(lib,before,.5,3)
    base,_ = retain_green(before,stage,masked_recovery(before,stage,weight),weight)
    current,_,_ = propagate(mosaic,cfa,valid,d['wb'],before,base,weight,core,y_coeff=d['y_coeff'])
    noisy = {**d, 'base':base,'before':before,'mosaic':mosaic,'core':core,'valid':valid,'weight':weight}
    images,stats = retain_luma(noisy,current)
    noncore = binary_dilation(~valid,iterations=8) & ~core & (truth.min(-1)<1.)
    yy,xx=np.indices(valid.shape)
    x,y=xx-119.5,yy-119.5
    line = noncore & (abs((-.6*x+.8*y)+.23*(.8*x+.6*y)-43.)<=1.5)
    return dict(support=stats['initial_appearance'], noise_std=float(np.std(measured-expected)),
                clipped=int((~valid).sum()),
                scores={k:score(im,truth,noncore,line,noisy['y_coeff']) for k,im in images.items()})


if __name__ == '__main__':
    cases = {f'{kind}_{sensor}':test(sensor,kind)
             for kind in ('warm','reflection') for sensor in ('bayer','xtrans')}
    Path(sys.argv[1]).write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), cases=cases),
        indent=2,allow_nan=False)+'\n')

