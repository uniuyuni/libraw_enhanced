"""Refute small ranking differences by a fixed half-pixel registration perturbation."""
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, gaussian_filter

import review_common_blend as review
from raw_first_real import encode,orient


SHIFTS=((0.,0.),(-.5,0.),(.5,0.),(0.,-.5),(0.,.5))


def evaluate(name,coords,file):
    d,before,base,harmonic,valid,active=review.crop_data(name,coords)
    target,cover,_=review.align(Image.open(review.ROOT/file),encode(before,d,-3))
    frame={a:orient((base+a*(harmonic-base))@d['transform'].T,int(d['flip']))
           for a in review.WEIGHTS}
    y={a:v@review.Y for a,v in frame.items()}
    ty=target@review.Y
    halo=orient(binary_dilation(~valid|active,iterations=6),int(d['flip']))
    anchors=cover&~halo&(ty>.02)&(ty<.85)&(y[0.]>0)&(frame[0.]>=0).all(-1)
    gain=float(np.median(ty[anchors]/y[0.][anchors]))
    near=orient(binary_dilation(~valid,iterations=4),int(d['flip']))
    both=cover&near
    for a,v in frame.items():
        both &=(y[a]>0)&(v>=0).all(-1)
    candidate_refs={}
    for dx,dy in SHIFTS:
        affine=np.array([[1.,0.,dx],[0.,1.,dy]])
        item=cv2.warpAffine(target,affine,cover.shape[::-1],flags=cv2.INTER_LINEAR)
        mask=cv2.warpAffine(cover.astype('float32'),affine,cover.shape[::-1],flags=cv2.INTER_LINEAR)>=1.
        luma=item@review.Y
        both &= mask & (luma>.01) & (luma<.95)
        candidate_refs[f'{dx},{dy}']=(item,luma)
    colours={a:v[both]/y[a][both,None] for a,v in frame.items()}
    hf={a:gain*(v-gaussian_filter(v,1.5))[both] for a,v in y.items()}
    result={}
    for shift,(item,luma) in candidate_refs.items():
        q=item[both]/luma[both,None]
        structure=(luma-gaussian_filter(luma,1.5))[both]
        values={a:dict(colour=float(abs(colours[a]-q).mean()),
                       structure=float(abs(hf[a]-structure).mean()))
                for a in review.WEIGHTS}
        result[shift]={'best_colour':min(values,key=lambda a:values[a]['colour']),
                       'best_structure':min(values,key=lambda a:values[a]['structure']),
                       'scores':values}
    return dict(common_sites=int(both.sum()),fixed_gain=gain,shifts=result)


if __name__=='__main__':
    cases={
        'petals':evaluate('flower_petals',(3168,6528,300),'0-1.png'),
        'leaf':evaluate('flower_leaf',(4300,1850,600),'1-0.png'),
    }
    Path(sys.argv[1]).write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cases=cases),indent=2,allow_nan=False)+'\n')

