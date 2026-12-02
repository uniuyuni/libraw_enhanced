"""Fit a smooth three-channel correction within the measured-CFA residual bound."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter

root = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path.insert(0,str(root))
from review_local_holdout_1128 import read_case, decoder, candidates, headroom_weight, masked_recovery, retain_green, recover
from review_support_transition import distance, seam_metrics
from review_support_gate_1128 import Image, ImageDraw, encode, orient


def field_bounds(base, proposal, editable, valid, cfa, raw, floor=None):
    finite = np.isfinite(base).all(-1) & np.isfinite(proposal).all(-1)
    editable = editable & finite & ~np.signbit(base).any(-1) & ~np.signbit(proposal).any(-1)
    lower = np.where(editable[...,None],-base,0.)
    upper = np.broadcast_to(np.where(editable[...,None],np.inf,0.),base.shape).copy()
    if floor is not None:
        # Never weaken an already satisfied floor, and preserve the feasible
        # interval around zero correction if the baseline is below it.
        lower[...,1] = np.maximum(lower[...,1],np.minimum(floor-base[...,1],0.))
    y,x = np.where(editable & valid)
    colour = cfa[y,x]
    k = (y,x,colour)
    gap = 2.*(raw[y,x]-base[k])
    lower[k] = np.maximum(lower[k],np.minimum(0.,gap))
    upper[k] = np.minimum(upper[k],np.maximum(0.,gap))
    return editable, lower, upper


def fit_field(desired, editable, lower, upper, coefficient):
    """Box-constrained quadratic with smooth correction differences."""
    if not editable.any():
        return np.zeros_like(desired), 0.
    y,x = np.where(editable)
    crop=np.s_[max(0,y.min()-1):y.max()+2,max(0,x.min()-1):x.max()+2]
    prior, low, high = desired[crop], lower[crop], upper[crop]
    if coefficient == 0:
        out = np.zeros_like(desired)
        out[crop] = np.clip(prior,low,high)
        return out,0.

    def gradient(field):
        grad=field-prior
        y_edge=field[1:]-field[:-1]
        x_edge=field[:,1:]-field[:,:-1]
        grad[1:]+=coefficient*y_edge
        grad[:-1]-=coefficient*y_edge
        grad[:,1:]+=coefficient*x_edge
        grad[:,:-1]-=coefficient*x_edge
        return grad

    state = np.clip(prior,low,high)
    extrapolated = state
    t, step = 1., 1./(1.+8.*coefficient)
    for _ in range(120):
        next_state=np.clip(extrapolated-step*gradient(extrapolated),low,high)
        next_t=(1+np.sqrt(1+4*t*t))/2
        extrapolated=next_state+(t-1)/next_t*(next_state-state)
        state,t=next_state,next_t
    stationarity = np.max(abs(state-np.clip(state-gradient(state),low,high)))
    assert stationarity < 1e-5*max(1.,float(abs(prior).max())), stationarity
    out = np.zeros_like(desired)
    out[crop] = state
    return out,float(stationarity)


def proposals(base, target, use, raw, valid, cfa, before):
    base = np.asarray(base,dtype=np.float64)
    # Targets are calculated with RAW data and the existing harmonic fill.
    # The approved comparison image is supplied only to the scoring block.
    modes = {'fusion':base,'harmonic':target}
    checks = {}
    for name,smooth,floor in (('pointwise',0.,None),('smooth',2.,None),
                              ('smooth_green_floor',2.,before[...,1])):
        edit, lower, upper=field_bounds(base,target,use,valid,cfa,raw,floor)
        desired = np.where(edit[...,None],target-base,0.)
        correction, residual = fit_field(desired,edit,lower,upper,smooth)
        image=base.copy()
        image[edit]+=correction[edit]
        assert np.array_equal(image[~edit].view(np.uint64),base[~edit].view(np.uint64))
        assert np.isfinite(image[edit]).all() and (image[edit]>=0).all()
        if floor is not None:
            assert (image[...,1][edit]>=np.minimum(base[...,1],floor)[edit]-1e-11).all()
        own0=np.take_along_axis(base,cfa[...,None],axis=-1)[...,0]
        own=np.take_along_axis(image,cfa[...,None],axis=-1)[...,0]
        assert (abs(own[valid]-raw[valid])<=abs(own0[valid]-raw[valid])+1e-11).all()
        modes[name]=image
        checks[name]={'stationarity':residual}
    return modes,checks


def cfa_phase_delta(field,cfa,area, coeff):
    """Report phase-locked part of high frequency, in fixed support."""
    if not area.any():
        return []
    y = field@coeff
    signal = y-gaussian_filter(y,1.)
    return [float(signal[area&(cfa==k)].mean()) if (area&(cfa==k)).any() else None
            for k in range(3)]


def evaluate(name,outdir):
    d, path = read_case(name)
    maximum,Y,cfa,roi = (d[k] for k in ('maximum','y_coeff','cfa','roi'))
    original = np.rint(d['mosaic']*maximum).astype(np.float32)
    valid0 = d['valid']
    decode = decoder(d,path)
    truth = decode(original).astype(np.float64)
    known = roi & ~binary_dilation(~valid0,iterations=4)
    result = {}
    for setting in ('native',.90,.97):
        dn=original.copy()
        valid=valid0
        if setting=='native':
            white=maximum
            area=roi&binary_dilation(~valid,iterations=2)
        else:
            white=int(np.floor(np.quantile(original[known],setting)))
            lost=valid0&(original>white)
            dn[lost]=white
            valid=valid0&~lost
            area=known&binary_dilation(known&lost,iterations=2)
        raw=dn.astype(np.float64)/maximum*d['wb'][cfa]
        out,use = candidates(d,dn,valid,decode,white)
        images,checks = proposals(out['fusion'],out['harmonic'],use,raw,valid,cfa,out['clip'])
        values={}
        for key,img in images.items():
            colour=np.take_along_axis(img,cfa[...,None],axis=-1)[...,0]-raw
            modes={
                'edited_roi':int((roi&np.any(img!=out['fusion'],axis=-1)).sum()),
                'cfa_mae': [float(abs(colour[valid&area&(cfa==k)]).mean())
                            if (valid&area&(cfa==k)).any() else None for k in range(3)],
                'phase_mean_highpass_in_delta_y':cfa_phase_delta(img-out['fusion'],cfa,area,Y),
                **checks.get(key,{}),
            }
            if setting!='native':
                modes.update(seam_metrics(img,truth,Y,area,distance(valid,cfa)<=2))
                modes['phase_mean_highpass_error_y']=cfa_phase_delta(img-truth,cfa,area,Y)
                my=img@Y
                ty=truth@Y
                qi=area&(my>0)&(ty>0)&(img>=0).all(-1)&(truth>=0).all(-1)
                modes['colour_direction_mae']=float(abs(img[qi]/my[qi,None]-truth[qi]/ty[qi,None]).mean())
            elif 'target' in d:
                modes['sun3_rgb_mae']=float(abs(img[d['target_area']]-d['target'][d['target_area']]).mean())
            values[key]=modes
        result[str(setting)]=values
        if setting=='native':
            picks={'before':out['clip'],**({'approved 3':d['target']} if name=='sun' else {}),**images}
            yy,xx=np.where(orient(roi,int(d['flip'])))
            box=(xx.min(),yy.min(),xx.max()+1,yy.max()+1)
            panel=Image.new('RGB',(240*len(picks),265),(25,25,25))
            label=ImageDraw.Draw(panel)
            ev={'sun':-6,'magenta':-4,'sky':-2}[name]
            for i,(key,array) in enumerate(picks.items()):
                view=encode(array,d,ev).crop(box).resize((240,240),Image.Resampling.NEAREST)
                panel.paste(view,(i*240,25))
                label.text((i*240+4,6),key,fill='white')
            panel.save(outdir/f'review-constrained-rgb-{name}.png')
    return result


def magenta_stages(outdir):
    d,path=read_case('magenta')
    dn=np.rint(d['mosaic']*d['maximum']).astype(np.float32)
    decode=decoder(d,path)
    cfa,valid,roi=[d[k] for k in ('cfa','valid','roi')]
    own=dn.astype(np.float64)/d['maximum']*d['wb'][cfa]
    masks=roi&binary_dilation(~valid,iterations=2)
    outputs,_=candidates(d,dn,valid,decode,d['maximum'])
    no_average,_=candidates(d,dn,valid,decode,d['maximum'],average=False)
    stages={
        'before':outputs['clip'],
        'masked native ON':outputs['masked_native'],
        'masked native OFF':no_average['masked_native'],
        'fusion ON':outputs['fusion'],
        'fusion OFF':no_average['fusion'],
    }
    before=outputs['clip']
    weight=headroom_weight(dn/d['maximum'],cfa,~valid,np.ones(3))
    for label,average in [('native no LoCA, ON',True),('native no LoCA, OFF',False)]:
        without_loca=recover(before,.5,white_average=average,green_compensation=False)
        masked,_=retain_green(before,without_loca,masked_recovery(before,without_loca,weight),weight)
        stages[label]=masked
    measured_magenta = masks & (outputs['clip'][...,0] > 1.15*outputs['clip'][...,1])
    measured_magenta &= outputs['clip'][...,2] > 1.15*outputs['clip'][...,1]
    yy,xx=np.where(orient(roi,int(d['flip'])))
    box=(xx.min(),yy.min(),xx.max()+1,yy.max()+1)
    panel=Image.new('RGB',(240*len(stages),265),(25,25,25))
    label=ImageDraw.Draw(panel)
    results={}
    for i,(key,array) in enumerate(stages.items()):
        view=encode(array,d,-4).crop(box)
        display=np.asarray(view)
        band=orient(masks,int(d['flip']))[box[1]:box[3],box[0]:box[2]]
        view=view.resize((240,240),Image.Resampling.NEAREST)
        panel.paste(view,(i*240,25))
        label.text((240*i+4,6),key,fill='white')
        obs=np.take_along_axis(array,cfa[...,None],axis=-1)[...,0]
        q=np.log(np.maximum(array[...,[0,2]],1e-6)/np.maximum(array[...,1:2],1e-6))
        results[key]={
            'rendered_white_pixels':int((band&(display.min(axis=-1)>=250)).sum()),
            'median_log_R_G_and_B_G':np.median(q[measured_magenta],axis=0).tolist(),
            'observed_mae_by_colour':[float(abs(obs-own)[masks&valid&(cfa==k)].mean()) for k in range(3)],
        }
    panel.save(outdir/'review-constrained-rgb-magenta-stages.png')
    return results


def invariants():
    base=np.full((19,19,3),2.)
    base[3,3]=[-.01,-0.,2.]
    base[4,4]=[-0.,2.,2.]
    desired=2.*base
    yy,xx=np.indices(base.shape[:2])
    cfa=(yy+xx)%3
    use=(yy>=5)&(yy<=13)&(xx>=5)&(xx<=13)
    valid=~use
    use[3,3]=use[4,4]=True
    outputs,_=proposals(base,desired,use,np.full(valid.shape,2.),valid,cfa,base)
    scaled,_=proposals(base*4,desired*4,use,np.full(valid.shape,8.),valid,cfa,base*4)
    untouched=~use|np.any(np.signbit(base),axis=-1)
    for name in ('pointwise','smooth','smooth_green_floor'):
        out=outputs[name]
        assert np.array_equal(out[untouched].view(np.uint64),base[untouched].view(np.uint64))
        assert out.max()>3.0
        np.testing.assert_array_equal(scaled[name],4*out)
    assert outputs['pointwise'].max()==4.
    return dict(untouched_bitwise=True,signed_zero_preserved=True,negative_preserved=True,hdr_above_one=True,hdr_scale_equivariance=True)


if __name__=='__main__':
    out=Path(sys.argv[1])
    checks=invariants()
    contents={k:evaluate(k,out) for k in ('sun','magenta','sky')}
    (out/'review-constrained-rgb.json').write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        invariants=checks,cases=contents,magenta_stages=magenta_stages(out)),indent=2,allow_nan=False)+'\n')
