from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, uniform_filter, gaussian_filter, maximum_filter

root=Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path.insert(0,str(root))
from review_local_holdout_1128 import (
    read_case, decoder, recover, headroom_weight, masked_recovery, retain_green,
    derive_preserve_mask, implement_local_fill, propagate, RAW, R,
)
from raw_plateau_fullframe_control import load_sensor
from raw_plateau_crop import classify_crop
from raw_plateau_stream import stream
from raw_first_real import encode, orient, EXE, subprocess
import shadewave_native_green_gate as native_gate
from shadewave_native_green_gate import apply

fixtures=Path('/Users/uniuyuni/Prototype/highlight-loca-forward-20261117')


def context_triplets(mosaic,valid,cfa,wb,window,*,censored=False):
    rgb=mosaic*wb[cfa]
    values=[]
    for channel in range(3):
        use=(cfa==channel)&(rgb>0)
        if not censored:
            use &= valid
        amount=uniform_filter(use.astype(float),window)
        total=uniform_filter(np.where(use,rgb,0.).astype(float),window)
        values.append((np.divide(total,amount,out=np.zeros_like(total),where=amount>0),
                       amount*window**2))
    return np.stack([v[0] for v in values],axis=-1),np.min([v[1] for v in values],axis=0)


def gate(mosaic,valid,cfa,wb,*,extend=False,censored=False):
    votes=[]
    for window in (9,17):
        value,samples=context_triplets(mosaic,valid,cfa,wb,window,censored=censored)
        green=value[...,1]
        # A broad two-sided R/B excess supported by valid samples differs
        # from a narrow colour edge in the fixed PSF contrast. No class is
        # asserted when a colour is missing.
        margin=np.minimum(value[...,0],value[...,2])-1.10*green
        confidence=np.clip(margin/np.maximum(.15*green,1e-8),0,1)
        confidence*=np.clip((samples-3.)/6.,0,1)
        if censored:
            # R/B censored values are lower bounds. G must be observed
            # throughout this neighbourhood; clipped G has no upper bound.
            green_censored=maximum_filter((~valid)&(cfa==1),size=window)
            confidence[green_censored]=0.
        votes.append(confidence)
    evidence=np.minimum(*votes)
    if extend:
        # Test bounded reuse of measured context through a clipped patch.
        # This does not classify the missing colour at the destination.
        evidence=gaussian_filter(maximum_filter(evidence,size=25),2.)
    return np.clip(1.-evidence,0.,1.)


def stages(before,mosaic,valid,cfa,wb,policy):
    if policy=='on':
        return recover(before,.5)
    if policy=='off':
        return recover(before,.5,green_compensation=False)
    return apply(before,.5,gate(mosaic,valid,cfa,wb,extend=policy in ('extended','censored'),censored=policy=='censored'))


def room():
    box=json.loads((root/'review-20261123/review-refinement.json').read_text())['room']['active_box']
    y0,x0,y1,x1=box
    pad=36
    y0,x0,y1,x1=y0-pad,x0-pad,y1+pad,x1+pad
    raw,cfa,geo,black,white=load_sensor('X-T5 Room')
    dy,dx=geo['top_margin']+y0,geo['left_margin']+x0
    sl=np.s_[dy:dy+y1-y0,dx:dx+x1-x0]
    dn,pattern=raw[sl].copy(),cfa[sl].copy()
    peaks,limits,_=stream(raw,cfa,black,white)
    valid=~classify_crop(dn,pattern,(dy,dx),peaks,limits,128)
    with np.load(R/'tests/results/highlight_recovery_v3/cache/room.npz') as f:
        maximum,levels,wb=float(f['maximum']),f['black_levels'],f['wb']
    source=Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/highlight-green-fullframe/X-T5 Room/source.json')
    settings=json.loads(source.read_text())
    tr=np.asarray(settings['transform'])
    roi=np.zeros(dn.shape,bool)
    roi[pad:-pad,pad:-pad]=True
    return dict(mosaic=(dn.astype(np.float32)-levels[pattern])/maximum,
                valid=valid,cfa=pattern,maximum=maximum,wb=wb,roi=roi,
                y_coeff=np.array([.2126,.7152,.0722])@tr,
                transform=tr,flip=settings['flip'],exposure=settings['exposure']),RAW['X-T5 Room']


def actual(name,outdir):
    d,path=room() if name=='room' else read_case(name)
    m,valid,cfa,wb,Y,roi=(d[k] for k in ('mosaic','valid','cfa','wb','y_coeff','roi'))
    before=decoder(d,path)(np.rint(m*d['maximum']).astype(np.float32))
    w=headroom_weight(m,cfa,~valid,np.ones(3))
    core=derive_preserve_mask(valid,cfa)
    area=roi&binary_dilation(~valid,iterations=2)
    gates={k:gate(m,valid,cfa,wb,extend=k!='gated',censored=k=='censored') for k in ('gated','extended','censored')}
    on,off=recover(before,.5),recover(before,.5,green_compensation=False)
    assert np.array_equal(apply(before,.5,np.ones(m.shape)),on)
    assert np.array_equal(apply(before,.5,np.zeros(m.shape)),off)
    images={'before':before}
    for policy in ('on','off','gated','extended','censored'):
        stage=stages(before,m,valid,cfa,wb,policy)
        base,_=retain_green(before,stage,masked_recovery(before,stage,w),w)
        final,_,_=propagate(m,cfa,valid,wb,before,base,w,core,y_coeff=Y)
        images['stage_'+policy]=base
        images['fusion_'+policy]=final
        if name=='sun':
            _,ref,info,_=implement_local_fill(base,before,valid,cfa,Y,preserve_mask=core)
            use=info['affected']&(w>0)&~core
            harmonic=final.astype(np.float64).copy()
            fill=ref[use]*np.maximum(1.,before[use,1]/ref[use,1])[:,None]
            harmonic[use]=base[use]+w[use,None]*(fill-base[use])
            images['harmonic_'+policy]=harmonic
        assert np.array_equal(base[w==0],before[w==0])
    yy,xx=np.where(orient(roi,int(d['flip'])))
    box=(xx.min(),yy.min(),xx.max()+1,yy.max()+1)
    ev=-6 if name=='sun' else -4
    l0=before@Y
    base_hp=l0-gaussian_filter(l0,1.5)
    metrics={}
    band=orient(area,int(d['flip']))[box[1]:box[3],box[0]:box[2]]
    on_sites=area&np.any(on!=off,axis=-1)
    for label,matrix in images.items():
        image=encode(matrix,d,ev).crop(box)
        disp=np.asarray(image)
        y=matrix@Y
        hp=y-gaussian_filter(y,1.5)
        predicted=np.take_along_axis(matrix,cfa[...,None],axis=-1)[...,0]
        resid=abs(predicted-m*wb[cfa])
        metrics[label]=dict(
            white_near_highlight=int((band&(disp.min(axis=-1)>=250)).sum()),
            purple_near_highlight=int((band&(matrix_for_colour(d,matrix,box)>0.10)).sum()),
            hf_luma_change_from_before=float(abs(hp[area]-base_hp[area]).mean()),
            raw_cfa_mae=[float(resid[area&valid&(cfa==k)].mean()) if (area&valid&(cfa==k)).any() else None
                         for k in range(3)])
        if name=='sun':
            z=d['target_area']
            metrics[label]['sun3_rgb_mae']=float(abs(matrix[z]-d['target'][z]).mean())
    picks=['before','stage_on','stage_off','stage_gated','stage_extended','stage_censored','fusion_on','fusion_extended','fusion_censored']
    if name=='sun':
        picks+=['harmonic_on','harmonic_extended']
    tiles=Image.new('RGB',(220*len(picks),245),(28,28,28))
    pen=ImageDraw.Draw(tiles)
    for i,key in enumerate(picks):
        pic=encode(images[key],d,ev).crop(box)
        pic.thumbnail((220,220),Image.Resampling.NEAREST)
        tiles.paste(pic,(220*i+(220-pic.width)//2,25))
        pen.text((220*i+4,5),key,fill='white')
    tiles.save(outdir/f'review-green-gate-{name}.png')
    return dict(active_steps=int(on_sites.sum()),metrics=metrics,
                gate_telemetry={key:dict(
                  suppression_mean_over_active=float((1.-stat[on_sites]).mean()) if on_sites.any() else None,
                  suppression_over_half=int((on_sites&(stat<.5)).sum())) for key,stat in gates.items()})


def matrix_for_colour(d,matrix,box):
    # Relative magenta direction in the display colour space before clipping.
    rgb=orient(matrix@d['transform'].T,int(d['flip']))[box[1]:box[3],box[0]:box[2]]
    return (np.minimum(rgb[...,0],rgb[...,2])-rgb[...,1])/np.maximum(rgb.max(-1),.05)


def synthetic(name):
    with np.load(fixtures/(name+'.npz')) as f:
        keys=('before','mosaic','valid','cfa','evaluation_mask','ideal','sensor')
        before,m,valid,cfa,area,ideal,sensor=(f[k] for k in keys)
    return synthetic_scores(before,m,valid,cfa,area,ideal,sensor,np.ones(3))


def synthetic_scores(before,m,valid,cfa,area,ideal,sensor,wb):
    Y=np.array([.2126,.7152,.0722])
    w=headroom_weight(m,cfa,~valid,wb)
    scores={}
    for policy in ('on','off','gated','extended','censored'):
        stage=stages(before,m,valid,cfa,wb,policy)
        out,_=retain_green(before,stage,masked_recovery(before,stage,w),w)
        scores[policy]={}
        ry=out@Y
        for label,truth in [('ideal',ideal),('sensor',sensor)]:
            ty=truth@Y
            q=out[area]/ry[area,None]
            q0=truth[area]/ty[area,None]
            scores[policy][label]=dict(direction_mae=float(abs(q-q0).mean()),
                y_mae=float(abs(ry[area]-ty[area]).mean()),G_mae=float(abs(out[area,1]-truth[area,1]).mean()))
    return scores


def heldout_synthetic(sensor_type, chromatic):
    # A diagonal thin reflected stripe under non-unit WB, independently of
    # the original vertical step registered before testing the green gate.
    path=RAW['_DSF4124' if sensor_type=='xtrans' else 'IMGP1858']
    y,x=np.indices((132,132))
    pattern=np.array([int(v) for v in subprocess.check_output([str(EXE),str(path)],text=True).split()]).reshape(6,6)
    cfa=pattern[y%6,x%6]
    wb=np.array([1.8,1.,1.65])
    coord=x-0.30*y-48.
    stripe=(abs(coord)<9) & (y>10) & (y<122)
    rgb=np.full((*y.shape,3),.25)
    rgb[stripe]=[1.7,1.7,1.7] if not chromatic else [2.25,.74,2.25]
    ideal=np.stack([gaussian_filter(rgb[...,k],1.) for k in range(3)],axis=-1)
    optical=np.stack([gaussian_filter(rgb[...,k],sigma) for k,sigma in enumerate((2.,1.,2.))],axis=-1)
    original=np.take_along_axis(optical/wb,cfa[...,None],axis=-1)[...,0]
    valid=original<1.
    maximum=16319.
    dn=np.rint(np.minimum(original,1.)*maximum).astype(np.float32)
    before=decoder(dict(cfa=cfa,wb=wb,maximum=maximum),path)(dn)
    area=(y>=23)&(y<109)&(abs(coord)<18)
    return synthetic_scores(before,dn/maximum,valid,cfa,area,ideal,optical,wb)


def no_op():
    fixture=np.zeros((9,9,3),np.float32)
    fixture[3,3]=[-.2,-0.,0.]
    fixture[4,4]=[4.,3.,2.]
    result=apply(fixture,.5,np.zeros(fixture.shape[:2]))
    off=recover(fixture,.5,green_compensation=False)
    assert np.array_equal(result.view(np.uint32),off.view(np.uint32))
    return True


if __name__=='__main__':
    out=Path(sys.argv[1])
    result={k:actual(k,out) for k in ('magenta','sun','room','sky')}
    synth={k:synthetic(k) for k in ('neutral_common','neutral_chromatic','magenta_common','magenta_chromatic')}
    held={f'{typ}_{label}':heldout_synthetic(typ,label=='magenta')
          for typ in ('bayer','xtrans') for label in ('neutral','magenta')}
    (out/'review-green-gate.json').write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        native_gate_sha256=hashlib.sha256(Path(native_gate.__file__).read_bytes()).hexdigest(),
        off_endpoint_negative_hdr_fixture=no_op(),real=result,synthetic=synth,synthetic_new=held),
        indent=2,allow_nan=False)+'\n')
