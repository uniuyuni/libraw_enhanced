"""Full-frame regression review of the 24px guided colour experiment."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from analyze_highlight_hydrangea import prepare
from evaluate_highlight_masked_rgb import headroom_weight,masked_recovery
from evaluate_hydrangea_methods import guided_colour
from evaluate_highlight_recovery import camera_to_srgb,display
from evaluate_highlight_simple import index,write_views
from export_highlight_recovery_gallery import inventory,regions_for,lightroom_reference,orient


def refine(accepted, weight, transform, tile_size=256, *, guide_scale=None):
    radius=24;halo=2*radius+2
    scale=max(float(np.quantile(accepted[::8,::8].sum(-1),.95)) if guide_scale is None else guide_scale,1e-6)
    coefficients=np.array([.2126,.7152,.0722],np.float32)@transform
    out=accepted.copy();h,w=weight.shape
    for y in range(0,h,tile_size):
        y1=min(h,y+tile_size);top=max(0,y-halo);bottom=min(h,y1+halo)
        for x in range(0,w,tile_size):
            x1=min(w,x+tile_size);left=max(0,x-halo);right=min(w,x1+halo)
            target=np.s_[y:y1,x:x1];local=np.s_[y-top:y1-top,x-left:x1-left]
            strength=weight[target]
            if not strength.any():continue
            source=accepted[top:bottom,left:right]
            colour=guided_colour(source,radius,guide_scale=scale)[local]
            colour/=np.maximum(colour.sum(-1,keepdims=True),1e-8)
            original=accepted[target]
            unit=original/np.maximum(original.sum(-1,keepdims=True),1e-8)
            result=unit+strength[...,None]*(colour-unit)
            before_y=original@coefficients;after_y=result@coefficients
            usable=(before_y>1e-6)&(after_y>1e-6)&(strength>0)
            tile=original.copy()
            tile[usable]=result[usable]*(before_y[usable]/after_y[usable])[...,None]
            out[target]=tile
    if not np.isfinite(out).all():raise ValueError('Nonfinite guided output')
    return out


def evaluate(entry,output):
    name=entry['name'];start=time.perf_counter();print(name,'decoding',flush=True)
    _,data,meta,cfa,clipped,raw,_,before,current=prepare(entry)
    weight=headroom_weight(raw,cfa,clipped,(meta['white']-data['black_levels'])/data['maximum'])
    del raw,cfa
    accepted=masked_recovery(before,current,weight);del current
    transform=camera_to_srgb(data['mat'])
    exposure=float(np.clip(.7/max(float(np.percentile(before[::8,::8]@transform[1],95)),1e-6),.05,8.));del before
    print(name,'guiding',flush=True)
    result=refine(accepted,weight,transform)
    coeff=np.array([.2126,.7152,.0722],np.float32)@transform
    error=0.;outside=0
    for y in range(0,len(weight),256):
        sl=np.s_[y:y+256];error=max(error,float(abs((result[sl]-accepted[sl])@coeff).max()))
        zero=weight[sl]==0;outside+=int(np.count_nonzero(result[sl][zero]!=accepted[sl][zero]))
    if outside or error>1e-4:raise ValueError(f'Invariants failed {outside}, {error}')
    regions=regions_for(entry,clipped)[:2]
    if name=='_DSF4124':
        regions=[dict(label='花びら',y=3168,x=6528,size=300),dict(label='葉の反射',y=4300,x=1850,size=600)]
    if name=='_DSF5366':regions=[dict(label='太陽と周辺',y=2124,x=4963,size=1440),dict(label='太陽中心',y=2754,x=5593,size=180)]
    if name=='X-T5 Room':regions=[dict(label='窓とカーテン',y=750,x=6150,size=600),dict(label='日なたの壁',y=3500,x=4500,size=500)]
    crops=[(r['label'],r['y'],r['x'],r['size']) for r in regions]
    directory=output/name;directory.mkdir(parents=True,exist_ok=True)
    for key,rgb in [('baseline',accepted),('trial',result)]:write_views(directory,key,rgb,transform,exposure,meta['flip'],crops)
    details=[]
    for i,(_,y,x,s) in enumerate(crops):
        roi=np.s_[y:y+s,x:x+s]
        np.savez_compressed(directory/f'crop{i}-linear.npz',baseline=accepted[roi],trial=result[roi],transform=transform,exposure=exposure)
        details.append({'mean_rgb_change':float(abs(accepted[roi]-result[roi]).mean())})
    lr=lightroom_reference(name,directory)
    record=dict(name=name,label=entry['camera'],crops=crops,flip=meta['flip'],exposure=exposure,
                max_luma_error=error,changed_outside_weight=outside,details=details,
                lightroom_reference=lr,seconds=time.perf_counter()-start)
    (directory/'result.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
    print(name,'completed',round(record['seconds'],1),'s',flush=True)
    return record


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(2)
    records=[]
    for entry in inventory():
        records.append(evaluate(entry,args.output))
        index(args.output,records,title='24px色平滑化・選択11枚',stages={'baseline':'前の80%試作','trial':'24px色平滑化・全画面版'})
