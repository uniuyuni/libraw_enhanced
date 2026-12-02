"""Audit whether a common blend improves each fixed photographic reference."""
from pathlib import Path
import hashlib
import json
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, gaussian_filter

from appearance_core_majority import C, O, R, read, propagate, derive_preserve_mask, headroom_weight, implement_local_fill
from raw_first_real import encode, orient


ROOT=Path('/Users/uniuyuni/Documents/Codex/2026-11-11/raw/outputs/hydrangea-clipped-color')
TEST=R/'tests/results'
WEIGHTS=(0.,.25,.5,.75,1.)
Y=np.array([.2126,.7152,.0722])


def decode_srgb(x):
    return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)


def align(reference, expected):
    """Register only the fixed comparison image, independent of all options."""
    s=cv2.SIFT_create(nfeatures=1000)
    ka,da=s.detectAndCompute(np.asarray(reference.convert('L')),None)
    kb,db=s.detectAndCompute(np.asarray(expected.convert('L')),None)
    if da is None or db is None:
        raise ValueError('insufficient feature textures for target registration')
    pairs=[m for m,n in cv2.BFMatcher().knnMatch(da,db,k=2) if m.distance<.80*n.distance]
    if len(pairs)<10:
        raise ValueError(f'only {len(pairs)} matched image features')
    a=np.float32([ka[m.queryIdx].pt for m in pairs]);b=np.float32([kb[m.trainIdx].pt for m in pairs])
    transform,inliers=cv2.estimateAffinePartial2D(a,b,ransacReprojThreshold=2.)
    if transform is None or inliers.sum()<8:
        raise ValueError('no reliable image registration')
    use=inliers[:,0].astype(bool)
    error=float(np.linalg.norm(a[use]@transform[:,:2].T+transform[:,2]-b[use],axis=-1).mean())
    scale=np.linalg.norm(transform[:,:2],axis=0)
    assert error<1.5 and np.all(abs(scale-1.)<.07) and abs(transform[0,1])<.08
    array=np.asarray(reference.convert('RGB'))
    matched=cv2.warpAffine(array,transform,expected.size,flags=cv2.INTER_LINEAR)
    registered=cv2.warpAffine(np.ones(array.shape[:2],np.uint8),transform,expected.size,flags=cv2.INTER_NEAREST)>0
    return decode_srgb(matched/255.),registered,dict(inliers=int(use.sum()),mean_pixel_error=error,
        transform=transform.tolist())


def crop_data(name, coordinate):
    cached=TEST/'highlight_recovery_v3/cache'/f'{name}.npz'
    metadata=read(C/name/'inputs.npz')
    y,x,side=coordinate
    margin=48
    with np.load(cached) as z:
        py,px=np.array([y,x])-z['origin']-margin
        assert min(py,px)>=0
        box=np.s_[py:py+side+2*margin,px:px+side+2*margin]
        c=z['cfa'][box]
        before=z['rgb'][box]
        base=z['current'][box].copy()
        valid=~z['clipped'][box]
        m=(z['mosaic'][box].astype(np.float32)-z['black_levels'][c])/float(z['maximum'])
        white=(float(z['sensor_white'])-z['black_levels'])/float(z['maximum'])
        wb=z['wb']
    assert c.shape==(side+2*margin,side+2*margin)
    w=headroom_weight(m,c,~valid,white)
    core=derive_preserve_mask(valid,c)
    active=(w>0)&~core
    base[...,1][active]=np.maximum(base[...,1][active],before[...,1][active])
    coeff=metadata['y_coeff']
    regular,_,_=propagate(m,c,valid,wb,before,base,w,core,y_coeff=coeff)
    _,proposal,info,_=implement_local_fill(base,before,valid,c,coeff,preserve_mask=core)
    use=info['affected']&active
    harmonic=regular.astype(float).copy()
    filled=proposal[use]*np.maximum(1.,before[...,1][use]/proposal[...,1][use])[:,None]
    harmonic[use]=base[use]+w[use,None]*(filled-base[use])
    inner=np.s_[margin:margin+side,margin:margin+side]
    return metadata, before[inner],regular[inner], harmonic[inner],valid[inner],active[inner]


def petal(name,coord,target):
    d,before,regular,harmonic,valid,active=crop_data(name,coord)
    image=Image.open(ROOT/target)
    # The archive uses the orientation chosen for the CPU camera RGB. Photo
    # geometry alone selects the region, and registration uses no candidate.
    fixed=encode(before,d,-3)
    target_linear,covered,alignment=align(image,fixed)
    T=d['transform']
    def native_colour(frame):
        return orient(frame@T.T,int(d['flip']))
    y_reference=target_linear@Y
    raw_band=orient(binary_dilation(~valid,iterations=4),int(d['flip']))
    base=native_colour(regular)
    luma=base@Y
    halo=orient(binary_dilation(~valid|active,iterations=6),int(d['flip']))
    anchors=covered&~halo&(y_reference>.02)&(y_reference<.85)&(luma>0)&(base>=0).all(-1)
    assert anchors.sum()>=50
    gain=float(np.median(y_reference[anchors]/luma[anchors]))
    area=covered&raw_band&(y_reference>.01)&(y_reference<.95)
    assert area.any()
    masks={}
    measures={}
    for alpha in WEIGHTS:
        estimated=native_colour(regular.astype(float)+alpha*(harmonic-regular))
        l=estimated@Y
        both=area&(l>0)&(estimated>=0).all(-1)
        # Also publish score on all valid luminance locations, independently
        # of the admissible colour-domain intersection.
        abs_shape=abs((gain*l-gaussian_filter(gain*l,1.5)) -
                       (y_reference-gaussian_filter(y_reference,1.5)))
        masks[alpha]=both
        measures[alpha]=dict(
            shape=float(abs_shape[area].mean()),colour_count=int(both.sum()),
            nominal_luma=float(abs((gain*l-y_reference)[area]).mean()))
    fixed_colour_mask=np.logical_and.reduce(list(masks.values()))
    assert fixed_colour_mask.any()
    for alpha in WEIGHTS:
        estimated=native_colour(regular.astype(float)+alpha*(harmonic-regular))
        l=estimated@Y; k=fixed_colour_mask
        measures[alpha]['colour_direction']=float(abs(
            estimated[k]/l[k,None]-target_linear[k]/y_reference[k,None]).mean())
    return dict(accepted_colour_sites=int(fixed_colour_mask.sum()), evaluated=int(area.sum()),
                calibration_sites=int(anchors.sum()),fixed_gain=gain,registration=alignment,
                metrics=measures)


def solar():
    d=read(C/'sun'/'inputs.npz')
    current=read(C/'sun'/'result.npz')['ratio']
    from appearance_core_majority import render
    harmonic,_=render(d,current)
    ref=read(TEST/'local-highlight-fill-v2/linear.npz')
    roi=ref['affected']
    return {a:float(abs((current+a*(harmonic-current))[roi]-ref['colour-y'][roi]).mean()) for a in WEIGHTS}


if __name__=='__main__':
    cases={'petals':petal('flower_petals',(3168,6528,300),'0-1.png'),
           'leaf':petal('flower_leaf',(4300,1850,600),'1-0.png'),
           'solar':solar()}
    Path(sys.argv[1]).write_text(json.dumps(dict(
         code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         notes='External display references, without equality claim to sensor truth. Camera transform and one fixed unaffected-region Y gain; no tone-curve match.',
         cases=cases),indent=2,allow_nan=False)+'\n')

