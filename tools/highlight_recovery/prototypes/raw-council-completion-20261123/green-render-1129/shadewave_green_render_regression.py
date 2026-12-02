"""Full-frame CPU comparison through shared PV2 display stages (LCA2 isolated)."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import sys

import libraw_enhanced as lre
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, gaussian_filter

p=Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path.insert(0,str(p))
import shadewave_green_fullframe_confined as stage
from cores import decode_profile as dp
from raw_first_real import encode, orient


def stage_gen(raw, rgb, hm):
    yield 'recovery',rgb
    rgb=dp.apply_highlight_stage(raw,rgb,hm)
    yield 'tone_microcontrast',rgb
    line=dp.sensor_saturation_level_after_highlight_stage(raw)
    a,d=dp.AXIAL_CA_STAGE,dp.DEFRINGE_STAGE
    rgb=raw.ca_axial_cleanup(rgb,radius=a.radius,epsilon=a.epsilon,
                           strength=a.strength,reference_level=line)
    yield 'axial',rgb
    rgb=raw.defringe(rgb,radius=d.radius,strength=d.strength,defringe_green=d.defringe_green,
                    edge_threshold=d.edge_threshold,chroma_threshold=d.chroma_threshold,
                    green_strength=d.green_strength,reference_level=line,edge_reference=d.edge_reference)
    yield 'defringe',rgb


def compare(board, ref, current, near):
    counters=dict(changed=0,outside_8=0,hdr_ref=0,hdr_current=0,
                  negative_changed=0,negative_zero_changed=0,new_nonfinite=0,max_abs=0.)
    for y in range(0,len(ref),96):
        sl=np.s_[y:y+96]
        a,b=ref[sl],current[sl]
        d=a.view(np.uint32)!=b.view(np.uint32)
        touched=d.any(-1)
        counters['changed']+=int(touched.sum())
        counters['outside_8']+=int((touched&~near[sl]).sum())
        counters['negative_changed']+=int((d&(a<0)).sum())
        counters['negative_zero_changed']+=int((d&(a==0)&np.signbit(a)).sum())
        counters['new_nonfinite']+=int((np.isfinite(a)&~np.isfinite(b)).sum())
        counters['hdr_ref']+=int((a>1.).sum())
        counters['hdr_current']+=int((b>1.).sum())
        counters['max_abs']=max(counters['max_abs'],float(abs(a-b).max()))
    return counters


def write_temp(path,image):
    f=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=image.shape)
    for y in range(0,len(image),96):
        f[y:y+96]=image[y:y+96]
    f.flush()


def render_metrics(array,data,mask,ev):
    picture=encode(array,data,ev)
    out=np.asarray(picture)
    clip=orient(mask,int(data['flip']))
    cam=array@data['transform'].T
    purple=(np.minimum(cam[...,0],cam[...,2])-cam[...,1])/np.maximum(cam.max(-1),.05)
    Y=cam@np.array([.2126,.7152,.0722])
    hf=Y-gaussian_filter(Y,1.5)
    return (picture,dict(white_250=int(((out.min(-1)>=250)&clip).sum()),
                         purple_direction=int(((purple>.10)&mask).sum()),
                         detail_y_rms=float(np.sqrt(np.mean(hf[mask]**2)))))


def run(name,output):
    path=stage.CASES[name]
    box=stage.rectangle(name)
    src,info,matrix=stage.native(path,0)
    caps,raw_clip,_=stage.setup_masks(path,info)
    threshold=float(info['saturation_threshold'])
    before=src.copy()
    stage.exact_stage(before,threshold,np.ones_like(caps))
    stage.exact_stage(src,threshold,caps)
    stage.confine(before,src,raw_clip)
    del caps
    near=binary_dilation(raw_clip,iterations=8)
    near_roi=binary_dilation(raw_clip[box],iterations=2)
    del raw_clip
    profile=dp.get_profile(dp.PV2)
    opts=dp.postprocess_kwargs(profile,lre)
    opts.update(lateral_ca_correction=False,use_gpu_acceleration=False)
    data=stage.display_data(name,matrix)
    summaries={}
    renders={}
    with lre.imread(str(path)) as raw, TemporaryDirectory(prefix='shade-green-stages-') as work:
        standard=raw.postprocess(**opts)
        observed=raw.highlight_mask
        assert raw.signal_metadata['saturation_threshold']==info['saturation_threshold']
        assert observed is not None and observed.shape==near.shape
        assert np.array_equal(standard[box],before[box])
        del standard
        if name=='sun':
            assert np.array_equal(before,src)
        tmp=Path(work)
        ev=-6 if name=='sun' else -4
        for key,im in stage_gen(raw,before,observed):
            print(name,'standard',key,flush=True)
            write_temp(tmp/f'{key}.npy',im)
            pic,m=render_metrics(im[box],data,near_roi,ev)
            summaries[key]={'standard':m}
            renders[key]=[pic]
        del before,im
        for key,im in stage_gen(raw,src,observed):
            print(name,'candidate',key,flush=True)
            ref=np.load(tmp/f'{key}.npy',mmap_mode='r')
            summaries[key]['whole_frame']=compare(key,ref,im,near)
            pic,m=render_metrics(im[box],data,near_roi,ev)
            summaries[key]['candidate']=m
            renders[key].append(pic)
            if key=='defringe':
                b=dp.apply_profile_stage(ref[box],matrix)
                a=dp.apply_profile_stage(im[box],matrix)
                summaries[key]['post_profile_prophoto_roi_negative']=dict(
                    standard=int((b<0).sum()),candidate=int((a<0).sum()))
            del ref
        del im,src
    panel=Image.new('RGB',(600,256*len(renders)),(24,24,24))
    pen=ImageDraw.Draw(panel)
    for row,(key,images) in enumerate(renders.items()):
        for col,image in enumerate(images):
            image.thumbnail((300,225))
            pen.text((col*300+5,row*256+5),key+(' standard' if col==0 else ' candidate'),fill='white')
            panel.paste(image,(col*300+(300-image.width)//2,row*256+23))
    panel.save(output/f'green-render-{name}.png')
    return summaries


if __name__=='__main__':
    dest=Path(sys.argv[1])
    for name in sys.argv[2:]:
        evidence=run(name,dest)
        (dest/f'green-render-{name}.json').write_text(json.dumps(
            {'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'stages':evidence},indent=2,allow_nan=False)+'\n')
