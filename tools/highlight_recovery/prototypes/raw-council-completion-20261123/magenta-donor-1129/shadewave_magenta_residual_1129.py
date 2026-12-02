"""Compare transferring measured-blue detail with transferring camera-RGB luma detail."""
from pathlib import Path
import hashlib,json,sys

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, distance_transform_cdt
from PIL import Image,ImageDraw

p=Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path.insert(0,str(p))
from review_local_holdout_1128 import (
    read_case, decoder, headroom_weight, derive_preserve_mask, masked_recovery,
    retain_green, propagate, recover, RAW,
)
from review_green_gate import gate, apply
from raw_first_real import encode, EXE, subprocess


def sstep(x):
    x=np.clip(x,0.,1.)
    return x*x*(3-2*x)


def high(a):
    return a-gaussian_filter(a,1.5)


def reconstruction(m,valid,cfa,wb,Y,decode,white,maximum):
    before=decode(m)
    threshold=.5*white/maximum
    weights=headroom_weight(m/maximum,cfa,~valid,np.full(3,white/maximum))
    core=derive_preserve_mask(valid,cfa)
    on=recover(before,threshold)
    off=recover(before,threshold,green_compensation=False)
    protect=gate(m/maximum,valid,cfa,wb,extend=True,censored=True)
    gated=apply(before,threshold,protect)
    images={'clip':before}
    for tag,r in [('standard',on),('gate',gated),('off',off)]:
        base,_=retain_green(before,r,masked_recovery(before,r,weights),weights)
        fused,_,_=propagate(m/maximum,cfa,valid,wb,before,base,weights,core,y_coeff=Y)
        images[tag]=fused
    return images


def mix_detail(base,original,raw,valid,cfa,wb,Y):
    base=base.astype(np.float64)
    original=original.astype(np.float64)
    if not (~valid).any():
        return {},{},None
    distance = distance_transform_cdt(valid,metric='taxicab')
    weight=sstep((8.-distance)/6.)
    before_y=original@Y
    target_y=base@Y
    area=(weight>0)&~np.signbit(base).any(-1)&~np.signbit(original).any(-1)
    area &= (before_y>.03)&(target_y>.03)
    old_log=np.log(np.maximum(before_y,.03))
    base_log=np.log(np.maximum(target_y,.03))
    old_detail,base_detail=high(old_log),high(base_log)
    ring=(distance>=4)&(distance<=12)&(before_y>.10)&~np.signbit(original).any(-1)
    results={}
    diagnostics={}

    def add(key,detail,support):
        take=area&support
        f=base.copy()
        # Update log Y with no hue rotation and a fixed +/- one-stop bound
        # on the differential detail correction.
        f[take]*=np.exp(weight[take]*np.clip(detail[take]-base_detail[take],-.69,.69))[:,None]
        assert np.array_equal(f[~take].view(np.uint64),base[~take].view(np.uint64))
        assert np.isfinite(f[take]).all()
        results[key]=f

    add('gate_with_native_detail',old_detail,area)
    # Fit the change in log camera Y explained by each measured RAW plane,
    # using a clean outside ring rather than the missing values themselves.
    for k,key in [(1,'G'),(2,'B')]:
        obs=valid&(cfa==k)&(raw>0.)
        count=gaussian_filter(obs.astype(float),1.)
        signal=gaussian_filter(np.where(obs,raw*wb[k],0.).astype(float),1.)
        mean=np.divide(signal,count,out=np.zeros_like(signal),where=count>1e-8)
        guide=high(np.log(np.maximum(mean,.01)))
        support=(count>=.06)&(mean>.03)
        train=ring&support
        y,x=np.indices(train.shape)
        blocked=((y//8+x//8)%2)==0
        fit=train&blocked
        check=train&~blocked
        if fit.sum()<64 or check.sum()<64:
            diagnostics[key]=dict(fit=int(fit.sum()),validation=int(check.sum()))
            continue
        denominator=float(np.sum(guide[fit]**2))
        slope=float(np.clip(np.sum(guide[fit]*old_detail[fit])/max(denominator,1e-12),0.,2.))
        null=float(abs(old_detail[check]).mean())
        error=float(abs(old_detail[check]-slope*guide[check]).mean())
        diagnostics[key]=dict(slope=slope,heldout_mae=error,zero_detail_mae=null,
                              fit=int(fit.sum()),validation=int(check.sum()),
                              applied_pixels=int((area&support).sum()))
        add('gate_with_'+key+'_detail',slope*guide,support)
    return results,diagnostics,weight


def missing_with_blue(before, dn, maximum, valid, cfa, decode, *, fitted_detail=False):
    # B is a guide, and never gets re-written. Only positive observed R/B or
    # G/B ratios learned in this crop contribute to each missing component.
    raw=dn/maximum
    blue=valid&(cfa==2)&(raw>0)
    count=gaussian_filter(blue.astype(float),1.2)
    values=gaussian_filter(np.where(blue,raw,0.).astype(float),1.2)
    b=np.divide(values,count,out=np.zeros_like(values),where=count>1e-8)
    supporting=(count>.07)&(b>.02)
    log_b=np.log(np.maximum(b,.02))
    blue_detail=high(log_b)
    slow=log_b-blue_detail if fitted_detail else log_b
    candidate=dn.copy()
    slopes={}
    for k in (0,1):
        same=valid&(cfa==k)&(raw>0)&supporting
        ratio=np.zeros(raw.shape)
        ratio[same]=np.log(raw[same])-slow[same]
        support=gaussian_filter(same.astype(float),3.)
        field=gaussian_filter(ratio,3.)
        q=np.divide(field,support,out=np.zeros_like(field),where=support>.02)
        use=(~valid)&(cfa==k)&supporting&(support>.04)&(dn>=0)
        slope=0.
        if fitted_detail and same.any():
            # Compare *within the surviving plane* instead of copying all
            # of B detail. Remove low frequency before estimating the gain.
            fill=gaussian_filter(np.where(same,np.log(np.maximum(raw,1e-8)),0.),1.2)
            local_count=gaussian_filter(same.astype(float),1.2)
            own_log=np.divide(fill,local_count,out=slow.copy(),where=local_count>.08)
            own_detail=high(own_log)
            fit=same&(local_count>.12)&(support>.04)
            energy=float(np.sum(blue_detail[fit]**2))
            if energy>1e-8:
                slope=float(np.clip(np.sum(own_detail[fit]*blue_detail[fit])/energy,0.,1.))
        slopes[str(k)]=slope if fitted_detail else 1.
        candidate[use]=np.maximum(dn[use],maximum*np.exp(slow[use]+q[use]+slope*blue_detail[use]))
    changed=candidate>dn
    assert np.array_equal(candidate[(cfa==2)|valid].view(np.uint32),dn[(cfa==2)|valid].view(np.uint32))
    edited=decode(candidate)
    out=before.copy()
    within=binary_dilation(changed,iterations=2)&~np.signbit(before).any(-1)
    out[within]=edited[within]
    assert np.array_equal(out[~within].view(np.uint32),before[~within].view(np.uint32))
    return out,dict(changed_raw_RGB=np.bincount(cfa[changed],minlength=3).tolist(),
                    peak_raw_ratio=float(candidate.max()/maximum),detail_slope=slopes)


def metrics(img,truth,Y,domain,raw,valid,cfa,wb,transform):
    Y0,Y1=truth@Y,img@Y
    q=domain&(Y0>.03)&(Y1>.03)
    display=img@transform.T
    own=np.take_along_axis(img,cfa[...,None],axis=-1)[...,0]
    known=valid&domain
    residues=abs(own-raw*wb[cfa])
    return dict(rgb_mae=float(abs(img[domain]-truth[domain]).mean()),
                colour_direction=float(abs(img[q]/Y1[q,None]-truth[q]/Y0[q,None]).mean()),
                detail_y_mae=float(abs(high(Y1-Y0)[domain]).mean()),
                detail_y_rms=float(np.sqrt(np.mean(high(Y1)[domain]**2))),
                valid_cfa_mae=[float(residues[known&(cfa==k)].mean()) if (known&(cfa==k)).any() else None for k in range(3)],
                white_direction_count=int((domain&(display.min(-1)>.85)&
                    ((display.max(-1)-display.min(-1))<.15)).sum()))


def evaluate(d,path,mode,out):
    maximum,Y,wb,cfa,roi=(d[k] for k in ('maximum','y_coeff','wb','cfa','roi'))
    raw=np.rint(d['mosaic']*maximum).astype(np.float32)
    valid0=d['valid']
    decode=decoder(d,path)
    ideal=decode(raw)
    valid=valid0.copy()
    dn=raw.copy()
    if mode=='native':
        white=maximum
        area=roi&binary_dilation(~valid,iterations=2)
    else:
        known=roi&~binary_dilation(~valid,iterations=4)
        white=int(np.floor(np.quantile(raw[known],mode)))
        h=valid&(raw>white)
        dn[h]=white
        valid[h]=False
        area=known&binary_dilation(h&known,iterations=2)
    options=reconstruction(dn,valid,cfa,wb,Y,decode,white,maximum)
    extra,strength,_=mix_detail(options['gate'],options['clip'],dn/maximum,valid,cfa,wb,Y)
    options.update(extra)
    options['raw_blue'],raw_blue=missing_with_blue(options['clip'],dn,maximum,valid,cfa,decode)
    options['raw_blue_fitted'],raw_blue_fitted=missing_with_blue(options['clip'],dn,maximum,valid,cfa,decode,fitted_detail=True)
    result={k:metrics(v,ideal,Y,area,dn/maximum,valid,cfa,wb,d['transform']) for k,v in options.items()}
    if mode=='native' and out is not None:
        picks=['clip','standard','gate','gate_with_native_detail','gate_with_G_detail','gate_with_B_detail','raw_blue','raw_blue_fitted']
        picks=[k for k in picks if k in options]
        yy,xx=np.where(roi)
        sl=np.s_[yy.min():yy.max()+1,xx.min():xx.max()+1]
        panel=Image.new('RGB',(240*len(picks),265),(25,25,25))
        pen=ImageDraw.Draw(panel)
        for i,k in enumerate(picks):
            view=encode(options[k][sl],d,-4).resize((240,240),Image.Resampling.NEAREST)
            pen.text((240*i+5,6),k,fill='white')
            panel.paste(view,(240*i,25))
        panel.save(out/'review-magenta-donor.png')
    return dict(rgb=result,donor_fit=strength,raw_blue=raw_blue,raw_blue_fitted=raw_blue_fitted,score_count=int(area.sum()),native_reference_is_diagnostic=mode=='native')


def synth(kind,sensor):
    path=RAW['_DSF4124' if sensor=='xtrans' else 'IMGP1858']
    y,x=np.indices((174,174))
    pattern=np.array([int(v) for v in subprocess.check_output([str(EXE),str(path)],text=True).split()]).reshape(6,6)
    cfa=pattern[y%6,x%6]
    xx=x-.3*y
    field=.45+.96*np.exp(-((xx-65.)/18)**2)
    structure=.055*np.cos(y*.76+x*.92)
    rgb=field[...,None]*np.array([1.18,.81,.71])
    if kind=='shared':
        rgb+=structure[...,None]*np.array([1.18,.81,.71])
    else:
        rgb[...,2]+=structure*2.
    maxdn=16319.
    wb=np.array([1.8,1.,1.65])
    raw=np.take_along_axis(rgb,cfa[...,None],axis=-1)[...,0]*maxdn
    valid=raw<maxdn
    clipped=np.minimum(raw,maxdn).astype(np.float32)
    roi=(y>25)&(y<149)&(x>25)&(x<149)
    Y=np.array([.2126,.7152,.0722])
    d=dict(cfa=cfa,wb=wb,maximum=maxdn)
    decode=decoder(d,path)
    ground=decode(raw.astype(np.float32))
    options=reconstruction(clipped,valid,cfa,wb,Y,decode,maxdn,maxdn)
    extra,fit,_=mix_detail(options['gate'],options['clip'],clipped/maxdn,valid,cfa,wb,Y)
    options.update(extra)
    options['raw_blue'],raw_blue=missing_with_blue(options['clip'],clipped,maxdn,valid,cfa,decode)
    options['raw_blue_fitted'],raw_blue_fitted=missing_with_blue(options['clip'],clipped,maxdn,valid,cfa,decode,fitted_detail=True)
    domain=roi&binary_dilation(~valid,iterations=2)
    return dict(rgb={k:metrics(v,ground,Y,domain,clipped/maxdn,valid,cfa,wb,np.eye(3))
        for k,v in options.items()},donor_fit=fit,raw_blue=raw_blue,raw_blue_fitted=raw_blue_fitted,score_count=int(domain.sum()))


if __name__=='__main__':
    out=Path(sys.argv[1])
    d,path=read_case('magenta')
    result={str(k):evaluate(d,path,k,out) for k in ('native',.90,.97)}
    synths={f'{s}_{k}':synth(k,s) for s in ('bayer','xtrans') for k in ('shared','blue_only')}
    (out/'review-magenta-donor.json').write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),real=result,synthetic=synths),
        indent=2,allow_nan=False)+'\n')
