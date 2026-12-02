"""Hold out genuinely recorded, unclipped samples by lowering synthetic white."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
from skimage.color import deltaE_ciede2000, xyz2lab

from appearance_core_majority import (C, O, R, read, native, propagate, headroom_weight,
                                      derive_preserve_mask, masked_recovery, retain_green)
from raw_first_real import demosaicer
from dia_bayer_blocks import reconstruct


LINEAR_SRGB_TO_XYZ = np.array([[.4124564,.3575761,.1804375],
                              [.2126729,.7151522,.0721750],
                              [.0193339,.1191920,.9503041]])


def select(d):
    m,v=d['mosaic'],d['valid']
    windows=[]
    stride=12 if max(v.shape) < 512 else 48
    for y in range(0,len(v)-95,stride):
        for x in range(0,v.shape[1]-95,stride):
            sl=np.s_[y:y+96,x:x+96]
            if v[sl].all() and (m[sl]>=0).all():
                windows.append((float(np.quantile(m[sl],.97)),y,x))
    if not windows:
        raise ValueError('no fixed-size unsaturated trial window')
    return max(windows)


def scores(a,b,area,transform):
    matrix=LINEAR_SRGB_TO_XYZ@transform
    v,w=a[area]@matrix.T,b[area]@matrix.T
    # Same exposure and D65 reference for both. Exclude negative XYZ from
    # the colour score instead of gamut clipping them into false matches.
    valid=(v>=0).all(-1)&(w>=0).all(-1)
    de=deltaE_ciede2000(xyz2lab(v[valid]),xyz2lab(w[valid]))
    return dict(rgb_MAE=float(abs(a[area]-b[area]).mean()),
                deltaE00_median=float(np.median(de)) if de.size else None,
                deltaE00_p95=float(np.quantile(de,.95)) if de.size else None,
                deltaE00_count=int(de.size),total=int(area.sum()))


def evaluate(name):
    d=read(C/name/'inputs.npz')
    if name == 'flower_leaf':
        cache=R/'tests/results/highlight_recovery_v3/cache/flower_leaf.npz'
        with np.load(cache) as f:
            field=f['cfa']
            m=(f['mosaic'].astype(np.float32)-f['black_levels'][field])/float(f['maximum'])
            d={**d, 'cfa':field,'mosaic':m,'valid':~f['clipped']}
    _,y,x=select(d)
    area=np.s_[y:y+96,x:x+96]
    original,cfa=d['mosaic'][area].copy(),d['cfa'][area].copy()
    assert d['valid'][area].all()
    yy,xx=np.indices(cfa.shape)
    original_bright=original>=np.quantile(original,.75)
    threshold=np.float32(np.quantile(original[original_bright],.875))
    clipped=np.minimum(original,threshold).astype(np.float32)
    held=original>threshold
    true_clipped=clipped>=threshold
    assert .05 < held[original_bright].mean() < .2
    exposure=np.float32(1./threshold)
    clip_exposed=clipped*exposure
    norm_exposed=original*exposure
    coeff,wb=d['y_coeff'],d['wb']
    run,phase,_=demosaicer({**d,'cfa':cfa},name)
    reference=run(norm_exposed)/exposure
    before=run(clip_exposed)
    fixed=binary_dilation(held,iterations=2) & (yy>=12)&(xx>=12)&(yy<84)&(xx<84)
    assert fixed.any()
    cases={}
    for kind,invalid in (('exact',true_clipped),('dia_097',clipped>=np.float32(.97)*threshold)):
        w=headroom_weight(clip_exposed,cfa,invalid,np.ones(3),start=.9)
        core=derive_preserve_mask(~invalid,cfa)
        native_candidate=native.recover(before,.5,white_average=True)
        base,_=retain_green(before,native_candidate,masked_recovery(before,native_candidate,w),w)
        rgb,_,_=propagate(clip_exposed,cfa,~invalid,wb,before,base,w,core,y_coeff=coeff)
        own=np.take_along_axis(rgb,cfa[...,None],-1)[...,0]/wb[cfa]
        raw=clip_exposed.copy()
        update=invalid & ~core & (w>0)
        raw[update]=np.maximum(raw[update],own[update])
        assert np.array_equal(raw[~update].view(np.uint32),clip_exposed[~update].view(np.uint32))
        assert (raw>=clip_exposed).all() and np.isfinite(raw).all()
        restored=run(raw)/exposure
        rendered=restored.copy()
        # Demosaicing propagates changes; enforce the output-domain promise
        # explicitly in this control if it reaches beyond the prescribed area.
        near=binary_dilation(invalid,iterations=2)
        rendered[~near]=(before/exposure)[~near]
        assert np.array_equal(rendered[~near].view(np.uint32),
                              (before/exposure)[~near].view(np.uint32))
        false_edit=(~true_clipped)&(raw!=clip_exposed)
        cases[kind]=dict(flagged=int(invalid.sum()),held=int(held.sum()),
                         false_flags=int((invalid&~true_clipped).sum()),
                         false_sites_changed=int(false_edit.sum()),
                         raw_held_MAE=float(abs(raw[held]/exposure-original[held]).mean()),
                         raw_preserved=True,raw_floor=True,
                         demosaic_changed_beyond_2px=int((np.any(restored!=before/exposure,axis=-1)&~near).sum()),
                         scores={k:scores(a,reference,fixed,d['transform'])
                                 for k,a in dict(clipped=before/exposure,fusion=rgb/exposure,raw_first=rendered).items()})
        if name=='sky':
            cases[kind]['Bayer_blocks']={}
            for offset in (0,1):
                candidate,stats=reconstruct(dict(mosaic=clip_exposed,cfa=cfa,valid=~invalid,wb=wb),offset)
                im=run(candidate)/exposure
                cases[kind]['Bayer_blocks'][str(offset)]=dict(
                    fields_changed=int((candidate!=clip_exposed).sum()),
                    false_sites_changed=int(((~true_clipped)&(candidate!=clip_exposed)).sum()),
                    filled_samples=stats['filled_samples'],
                    raw_held_MAE=float(abs(candidate[held]/exposure-original[held]).mean()),
                    scores=scores(im,reference,fixed,d['transform']))
        if kind=='dia_097':
            Image.fromarray(np.uint8(np.where(true_clipped,255,np.where(invalid,110,0)))).save(O/f'dia-{name}-censor.png')
    return dict(roi=[y,x,96,96],threshold=float(threshold),cfa_phase=phase,
                held_in_bright=float(held[original_bright].mean()),cases=cases)


if __name__=='__main__':
    cases={k:evaluate(k) for k in ('sky','flower_leaf')}
    Path(sys.argv[1]).write_text(json.dumps(dict(code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                              cases=cases),indent=2,allow_nan=False)+'\n')

