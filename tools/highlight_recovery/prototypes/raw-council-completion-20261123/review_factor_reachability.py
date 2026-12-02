"""Freeze an independent Y/q ablation on the newly aligned photographic targets."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import gaussian_filter,binary_dilation

import review_common_blend as previous
from appearance_core_majority import C, O, read, render
from raw_first_real import encode, orient


def build(baseline,proposal,coef,before):
    floor=before[...,1]
    editable=np.any(proposal!=baseline,axis=-1)
    editable&=(baseline>0).all(-1)&(proposal>0).all(-1)
    a,b=baseline[editable].astype(float),proposal[editable].astype(float)
    ya,yb=a@coef,b@coef
    qa,qb=a/ya[:,None],b/yb[:,None]
    result=dict(fusion=baseline,harmonic=proposal)
    guards={}
    for label,y,q in (
        ('Y_only',yb,qa),('colour_only',ya,qb),
        ('half_colour',ya,(qa+qb)/2.),
    ):
        out=baseline.astype(float).copy()
        y_floor=floor[editable]/q[:,1]
        applied=np.maximum(y,y_floor)
        out[editable]=applied[:,None]*q
        out[...,1][editable]=np.maximum(out[...,1][editable],floor[editable])
        assert np.array_equal(out[~editable],baseline[~editable]) and np.isfinite(out).all()
        result[label]=out
        guards[label]=int((y_floor>y+1e-10).sum())
    return result,guards


def srgb_encode(z):
    z=np.clip(z,0.,1.)
    return np.round(np.where(z<=.0031308,12.92*z,1.055*z**(1/2.4)-.055)*255).astype(np.uint8)


def photo(name,coord,ref,out):
    d,before,base,appearance,valid,active=previous.crop_data(name,coord)
    target,covered,alignment=previous.align(Image.open(previous.ROOT/ref),encode(before,d,-3))
    photos,guards=build(base,appearance,d['y_coeff'],before)
    def converted(rgb):
        return orient(rgb@d['transform'].T,int(d['flip']))
    converted_images={k:converted(v) for k,v in photos.items()}
    y_ref=target@previous.Y
    y_base=converted_images['fusion']@previous.Y
    halo=orient(binary_dilation(~valid|active,iterations=6),int(d['flip']))
    anchors=covered&~halo&(y_ref>.02)&(y_ref<.85)&(y_base>0)&(converted_images['fusion']>=0).all(-1)
    gain=float(np.median(y_ref[anchors]/y_base[anchors]))
    region=covered&orient(binary_dilation(~valid,iterations=4),int(d['flip']))&(y_ref>.01)&(y_ref<.95)
    colour_mask=region.copy()
    for img in converted_images.values():
        colour_mask&=(img>=0).all(-1)&((img@previous.Y)>0)
    assert colour_mask.any() and np.isfinite(gain)
    metric={}
    for k,img in converted_images.items():
        yi=img@previous.Y
        y=gain*yi
        target_hf=y_ref-gaussian_filter(y_ref,1.5)
        own_hf=y-gaussian_filter(y,1.5)
        t=colour_mask
        metric[k]=dict(colour=float(abs(img[t]/yi[t,None]-target[t]/y_ref[t,None]).mean()),
                       luma=float(abs(y[region]-y_ref[region]).mean()),
                       structure=float(abs(own_hf[region]-target_hf[region]).mean()))
    panels=[('Target',srgb_encode(target))]+[(k,srgb_encode(converted_images[k]*gain))
        for k in ('fusion','Y_only','colour_only','half_colour','harmonic')]
    w=260
    panel=Image.new('RGB',(3*w,2*(w+24)),(24,24,24))
    draw=ImageDraw.Draw(panel)
    for i,(label,array) in enumerate(panels):
        xx=(i%3)*w; yy=(i//3)*(w+24)
        draw.text((xx+5,yy+5),label,fill='white')
        tile=Image.fromarray(array).resize((w,w),Image.Resampling.LANCZOS)
        panel.paste(tile,(xx,yy+24))
    panel.save(out)
    return dict(metrics=metric,floor=guards,registration=alignment,colour_sites=int(colour_mask.sum()))


def sun():
    d=read(C/'sun'/'inputs.npz')
    base=read(C/'sun'/'result.npz')['ratio']
    appearance,_=render(d,base)
    options,guards=build(base,appearance,d['y_coeff'],d['before'])
    t=read(previous.TEST/'local-highlight-fill-v2/linear.npz')
    use=t['affected'];target=t['colour-y']
    return dict(metrics={k:float(abs(a[use]-target[use]).mean()) for k,a in options.items()},floor=guards)


if __name__=='__main__':
    archive=Path(sys.argv[1])
    result={
        'sun':sun(),
        'petals':photo('flower_petals',(3168,6528,300),'0-1.png',archive.with_name('review-factor-petals.png')),
        'leaf':photo('flower_leaf',(4300,1850,600),'1-0.png',archive.with_name('review-factor-leaf.png')),
    }
    archive.write_text(json.dumps(dict(code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                       cases=result),indent=2,allow_nan=False)+'\n')

