"""Replay the actual camera-RGB recovery with a full-frame RAW evidence gate."""
from pathlib import Path
import hashlib
import json
import sys

import cv2
import libraw_enhanced as lre
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, distance_transform_cdt

root=Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path.insert(0,str(root))
from review_green_gate import gate
from review_sensor_cpu import origin
from raw_first_real import RAW, C, R, D, encode
from raw_plateau_stream import stream
from raw_plateau_crop import classify_crop
from cores import decode_profile
from evaluate_highlight_recovery import camera_to_srgb
from shadewave_native_green_gate import library
from PIL import Image,ImageDraw

ROOM='X-T5 Room'
MAGENTA=Path('/Users/uniuyuni/PythonProjects/ShadeWave_proto/photos/X-T5/2026/2026-06-06 Shimomaruko/_DSF4164.RAF')
CASES={'sun':RAW['_DSF3426'], 'magenta':MAGENTA, 'sky':RAW['IMGP1858'], 'room':RAW[ROOM]}


def native(path,mode):
    args=decode_profile.postprocess_kwargs(decode_profile.get_profile(decode_profile.PV1),lre)
    args.update(output_color=lre.ColorSpace.Raw,highlight_mode=mode,
                defringe=False,defringe_green=False,axial_ca_correction=False,
                lateral_ca_correction=False,use_gpu_acceleration=False)
    with lre.imread(str(path)) as raw:
        image=raw.postprocess(**args)
        signal=raw.signal_metadata
        matrix=np.asarray(raw.color_matrix_prophoto).copy()
    return image,signal,matrix


def sensor(path):
    metadata=lre.read_sensor_metadata(str(path))
    geo=metadata['geometry']
    full=(0,0,geo['raw_height'],geo['raw_width'])
    z=lre.read_sensor_observation(str(path),region=full)
    dn=z['raw_dn']
    pattern=np.array([0,1,2,1],np.uint8)[np.asarray(geo['raw_origin_pattern'])]
    y=np.arange(dn.shape[0])%pattern.shape[0]
    x=np.arange(dn.shape[1])%pattern.shape[1]
    cfa=pattern[y[:,None],x[None,:]]
    white=float(metadata['sensor']['maximum'])
    black=float(metadata['sensor']['black_base']+min(metadata['sensor']['black_cblack_full'][:4]))
    return dn,cfa,geo,black,white


def rectangle(name):
    boxes=json.loads((root/'review-20261123/review-refinement.json').read_text())
    if name=='room':
        y0,x0,y1,x1=boxes['room']['active_box']
    elif name=='magenta':
        y,x,h,w=boxes['magenta']['crop']
        with np.load(R/'tests/results/highlight_recovery_v3/cache/magenta.npz') as z:
            yy,xx=z['origin']
        y0,x0=int(yy)+y,int(xx)+x
        y1,x1=y0+h,x0+w
    else:
        y0,x0=origin(name)
        with np.load(C/name/'inputs.npz') as z:
            h,w=z['cfa'].shape
        y1,x1=y0+h,x0+w
    return np.s_[y0:y1,x0:x1]


def setup_masks(path,info):
    dn,cfa,g,black,white=sensor(path)
    top,left=g['top_margin'],g['left_margin']
    h,w=g['active_height'],g['active_width']
    levels=np.asarray(info['black_levels'][:3],np.float32)
    wb=np.asarray(info['white_balance'][:3],np.float32)
    maximum=float(info['normalization_maximum'])
    assert not info['spatial_black_levels']
    peaks,tile_levels,_=stream(dn,cfa,black,white)
    gates=np.empty((h,w),np.float32)
    clipped=np.empty((h,w),bool)
    stripe,halo=160,32
    for y in range(0,h,stripe):
        top1,bot1=max(0,y-halo),min(h,y+stripe+halo)
        active=np.s_[top+top1:top+bot1,left:left+w]
        local_dn,local_cf=dn[active],cfa[active]
        clip=classify_crop(local_dn,local_cf,(top+top1,left),peaks,tile_levels,128)
        raw=(local_dn.astype(np.float32)-levels[local_cf])/maximum
        start,stop=y-top1,min(y+stripe,h)-top1
        gates[y:y+stripe]=gate(raw,~clip,local_cf,wb,extend=True,censored=True)[start:stop]
        clipped[y:y+stripe]=clip[start:stop]
    return gates,clipped,peaks


def exact_stage(image,threshold,weight):
    assert image.dtype==np.float32 and image.flags.c_contiguous
    assert weight.shape==image.shape[:2] and weight.dtype==np.float32 and weight.flags.c_contiguous
    assert library().trial_green_gate(image,*weight.shape,threshold,weight)==0


def stats(base,changed,before,mask,cap):
    counters=dict(changed_px=0,changed_without_explicit_gate=0,
                  changed_outside_clipped_8px=0,raw_clip_count=0,
                  negative_original_samples_changed=0,zero_original_samples_changed=0,
                  new_nonfinite_count=0,hdr_gt_one_before=0,hdr_gt_one_after=0,max_abs=0.)
    total=0.
    for y in range(0,len(base),128):
        v=np.s_[y:y+128]
        absolute=abs(base[v]-changed[v])
        pixel=(absolute!=0).any(-1)
        counters['changed_px']+=int(pixel.sum())
        counters['changed_without_explicit_gate']+=int((pixel&(cap[v]==1.)).sum())
        lo,hi=max(0,y-8),min(len(base),y+136)
        near=binary_dilation(mask[lo:hi],iterations=8)[y-lo:min(y+128,len(base))-lo]
        counters['changed_outside_clipped_8px']+=int((pixel&~near).sum())
        counters['raw_clip_count']+=int(mask[v].sum())
        neg=np.signbit(before[v])
        diff=base[v].view(np.uint32)!=changed[v].view(np.uint32)
        counters['negative_original_samples_changed']+=int((neg&diff&(before[v]<0.)).sum())
        counters['zero_original_samples_changed']+=int((neg&diff&(before[v]==0.)).sum())
        counters['new_nonfinite_count']+=int((np.isfinite(base[v])&~np.isfinite(changed[v])).sum())
        counters['hdr_gt_one_before']+=int((base[v]>1.).sum())
        counters['hdr_gt_one_after']+=int((changed[v]>1.).sum())
        counters['max_abs']=max(counters['max_abs'],float(absolute.max()))
        total+=float(absolute.sum(dtype=np.float64))
    counters['mean_abs']=total/base.size
    return counters


def confine(full0,full1,mask):
    """Blend the trial delta only inside an eight-pixel RAW neighbourhood."""
    for y in range(0,len(mask),128):
        v=np.s_[y:y+128]
        lo,hi=max(0,y-8),min(len(mask),y+136)
        support=mask[lo:hi]
        if not support.any():
            full1[v]=full0[v]
            continue
        distance=distance_transform_cdt(~support,metric="taxicab")[y-lo:min(y+128,len(mask))-lo]
        t=np.clip((8.-distance)/6.,0.,1.).astype(np.float32)
        weight=t*t*(3.-2.*t)
        # This inherits the city-block support used in the regression count.
        # Multiply the smooth ramp only where the same declared support allows it.
        allowed=binary_dilation(support,iterations=8)[y-lo:min(y+128,len(mask))-lo]
        weight[~allowed]=0.
        same=weight==0.
        blend=(weight>0.)&(weight<1.)&np.any(full1[v]!=full0[v],axis=-1)
        original=full0[v]
        trial=full1[v]
        trial[same]=original[same]
        trial[blend]=original[blend]+weight[blend,None]*(trial[blend]-original[blend])
        assert np.array_equal(trial[~allowed].view(np.uint32),original[~allowed].view(np.uint32))


def display_data(name,matrix):
    if name in ('sun','sky'):
        with np.load(C/name/'inputs.npz') as z:
            return {k:z[k] for k in ('transform','flip','exposure')}
    if name=='magenta':
        table=json.loads((R/'tests/results/local-fill-gallery-v1/results.json').read_text())
        return {**table['cases']['magenta'],'transform':camera_to_srgb(matrix)}
    data=json.loads((D.parent.parent/'2026-11-13/raw/outputs/highlight-green-fullframe'/ROOM/'source.json').read_text())
    data['transform']=np.asarray(data['transform'])
    return data


def run(name,out):
    path=CASES[name]
    roi=rectangle(name)
    src,info,matrix=native(path,0)
    assert src.flags.c_contiguous and src.dtype==np.float32
    threshold=float(info['saturation_threshold'])
    assert np.isfinite(threshold) and threshold>0
    caps,mask,peaks=setup_masks(path,info)
    assert caps.shape==src.shape[:2]
    full0=np.array(src,copy=True)
    full1=np.array(src,copy=True)
    exact_stage(full0,threshold,np.ones_like(caps))
    exact_stage(full1,threshold,caps)
    # Look for sequential changes propagating beyond the explicit gate.
    rows=stats(full0,full1,src,mask,caps)
    inside=dict(before=src[roi].copy(),standard=full0[roi].copy(),candidate=full1[roi].copy())
    data=display_data(name,matrix)
    if name in ('magenta','sky','room'):
        width=1100
        shape=(width,round(src.shape[0]*width/src.shape[1]))
        overall={'before':cv2.resize(src,shape,interpolation=cv2.INTER_AREA),
                 'standard':cv2.resize(full0,shape,interpolation=cv2.INTER_AREA),
                 'trial':cv2.resize(full1,shape,interpolation=cv2.INTER_AREA)}
    confine(full0,full1,mask)
    rows['confined']=stats(full0,full1,src,mask,caps)
    assert rows['confined']['changed_outside_clipped_8px']==0
    inside['confined']=full1[roi].copy()
    if name in ('magenta','sky','room'):
        overall['confined']=cv2.resize(full1,shape,interpolation=cv2.INTER_AREA)
        views=[(k,encode(v,data,-4 if name=='magenta' else 0)) for k,v in overall.items()]
        w=max(v.width for _,v in views); h=max(v.height for _,v in views)+24
        canvas=Image.new('RGB',(w*2,h*2),(25,25,25))
        draw=ImageDraw.Draw(canvas)
        for i,(k,v) in enumerate(views):
            left,top=(i%2)*w,(i//2)*h
            draw.text((left+6,top+6),k,fill='white')
            canvas.paste(v,(left,top+24))
        canvas.save(out/f'review-green-fullframe-{name}-overview.png')
    np.savez_compressed(out/f'review-green-fullframe-{name}-roi.npz',**inside)

    del full0,full1,src
    ctrl,control_info,_=native(path,3)
    assert control_info['saturation_threshold']==info['saturation_threshold']
    control_crop=ctrl[roi]
    rows['mode3_recovery_replay_exact_roi']=bool(np.array_equal(control_crop.view(np.uint32),inside['standard'].view(np.uint32)))
    rows['mode3_roi_replay_max']=float(abs(inside['standard']-control_crop).max())
    del ctrl,control_crop
    data=display_data(name,matrix)
    coef=np.array([.2126,.7152,.0722])@data['transform']
    rgb_metrics={}
    panels=[]
    active=binary_dilation(mask[roi],iterations=2)
    fixed_luma=inside['before']@coef
    fixed_hf=fixed_luma-gaussian_filter(fixed_luma,1.5)
    if name=='sun':
        with np.load(R/'tests/results/local-highlight-fill-v2/linear.npz') as z:
            sun3,score=z['colour-y'],z['affected']
    for key,array in inside.items():
        show=encode(array,data,-6 if name=='sun' else -4)
        rgb=np.asarray(show)
        inside_mask=encode_mask(active,int(data['flip']))
        luma=array@coef
        hf=luma-gaussian_filter(luma,1.5)
        rgb_metrics[key]={'near_white':int(((rgb.min(-1)>=250)&inside_mask).sum()),
                          'hf_change_from_before':float(abs(hf[active]-fixed_hf[active]).mean())}
        if name=='sun':
            rgb_metrics[key]['sun3_rgb_mae_at_recovery_stage']=float(abs(array[score]-sun3[score]).mean())
        show.thumbnail((330,300))
        panels.append((key,show))
    view=Image.new('RGB',(330*len(panels),330),(25,25,25))
    pen=ImageDraw.Draw(view)
    for i,(key,show) in enumerate(panels):
        pen.text((330*i+6,6),key,fill='white')
        view.paste(show,(330*i+(330-show.width)//2,24))
    view.save(out/f'review-green-fullframe-{name}.png')
    rows['shape']=list(caps.shape)
    rows['threshold']=threshold
    rows['white_balance']=list(info['white_balance'])
    rows['peak_codes']={str(c):[int(x) for x in v] for c,v in peaks.items()}
    rows['roi']=rgb_metrics
    return rows


def encode_mask(mask,flip):
    from raw_first_real import orient
    return orient(mask,flip)


if __name__=='__main__':
    output=Path(sys.argv[1])
    results={}
    for name in sys.argv[2:] or CASES:
        results[name]=run(name,output)
        (output/f'review-green-fullframe-{name}.json').write_text(json.dumps(
            {'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'data':results[name]},indent=2,allow_nan=False)+'\n')
        print(name,results[name],flush=True)
