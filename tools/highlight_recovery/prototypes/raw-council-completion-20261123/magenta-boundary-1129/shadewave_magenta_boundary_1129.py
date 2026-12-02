"""Compare transferring measured-blue detail with transferring camera-RGB luma detail."""
from pathlib import Path
import hashlib,json,sys

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, distance_transform_cdt
from PIL import Image,ImageDraw

p=Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path.insert(0,str(p))
from review_local_holdout_1128 import (
    read_case, decoder, RAW,
)
from raw_first_real import encode, EXE, subprocess


def sstep(x):
    x=np.clip(x,0.,1.)
    return x*x*(3-2*x)


def high(a):
    return a-gaussian_filter(a,1.5)


def missing_with_blue(before, dn, maximum, valid, cfa, decode, *, fitted_detail=False, raw_taper=False, rgb_taper=False):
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
        proposed=maximum*np.exp(slow[use]+q[use]+slope*blue_detail[use])
        if raw_taper:
            raw_weight=(sstep((count[use]-.07)/.07)*
                        sstep((support[use]-.04)/.06)*
                        sstep((b[use]-.02)/.02))
        else:
            raw_weight=1.
        candidate[use]=dn[use]+raw_weight*np.maximum(proposed-dn[use],0.)
    changed=candidate>dn
    assert np.array_equal(candidate[(cfa==2)|valid].view(np.uint32),dn[(cfa==2)|valid].view(np.uint32))
    edited=decode(candidate)
    out=before.copy()
    within=binary_dilation(changed,iterations=2)&~np.signbit(before).any(-1)
    if rgb_taper and changed.any():
        dist=distance_transform_cdt(~changed,metric='taxicab')
        weight=sstep((3.-dist[within])/2.)[:,None]
        out[within]=before[within]+weight*(edited[within]-before[within])
    else:
        out[within]=edited[within]
    assert np.array_equal(out[~within].view(np.uint32),before[~within].view(np.uint32))
    return out,dict(changed_raw_RGB=np.bincount(cfa[changed],minlength=3).tolist(),
                    peak_raw_ratio=float(candidate.max()/maximum),detail_slope=slopes),within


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


def edge_measure(img,reference,pairs,Y,transform,area):
    d=img-reference
    y=d@Y
    c0=reference@transform.T
    c1=img@transform.T
    chroma=(c1/np.maximum((img@Y)[...,None],.03)
            -c0/np.maximum((reference@Y)[...,None],.03))
    e, hue=[],[]
    for axis,lo,hi in [(0,np.s_[:-1,:],np.s_[1:,:]),(1,np.s_[:,:-1],np.s_[:,1:])]:
        use=(pairs[lo]!=pairs[hi]) & (area[lo]|area[hi])
        e.extend(abs(np.diff(y,axis=axis)[use]))
        hue.extend(abs(np.diff(chroma,axis=axis)[use]).mean(-1))
    return dict(count=len(e),y_p95=float(np.quantile(e,.95)) if e else None,
                colour_p95=float(np.quantile(hue,.95)) if hue else None)


def variants(clip,dn,maximum,valid,cfa,decode):
    parts={}
    meta={}
    seam=None
    for label,k,t in [('hard',False,False),('raw_taper',True,False),
                       ('rgb_taper',False,True),('both_tapers',True,True)]:
        im,record,within=missing_with_blue(clip,dn,maximum,valid,cfa,decode,
                                      fitted_detail=True,raw_taper=k,rgb_taper=t)
        parts[label]=im
        meta[label]=record
        if label=='hard':
            seam=within
    # The unchanged B photosites can still lead to a changed *interpolated*
    # B plane after native demosaic. A separate ablation diagnoses its role.
    b=parts['both_tapers']
    keep=b.copy()
    keep[...,2]=clip[...,2]
    parts['both_keep_blue']=keep
    # Reduce high frequencies in the correction field only. The input itself
    # is not blurred, and the original support is held bit-identical.
    delta=b-clip
    active=np.any(delta!=0.,axis=-1)&~np.signbit(clip).any(-1)
    filtered=gaussian_filter(delta,(.9,.9,0.))
    restrained=clip.copy()
    dist=distance_transform_cdt(active,metric='taxicab') if active.any() else np.zeros(active.shape)
    weight=sstep(dist[active]/2.)
    restrained[active]=np.maximum(0.,clip[active]+weight[:,None]*filtered[active])
    assert np.array_equal(restrained[~active].view(np.uint32),clip[~active].view(np.uint32))
    parts['both_smooth_delta']=restrained
    return parts,meta,seam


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
    clip=decode(dn)
    options,raw_results,seam=variants(clip,dn,maximum,valid,cfa,decode)
    options={'clip':clip,**options}
    result={k:{**metrics(v,ideal,Y,area,dn/maximum,valid,cfa,wb,d['transform']),
               'fixed_boundary':edge_measure(v,ideal,seam,Y,d['transform'],area)}
            for k,v in options.items()}
    if mode=='native' and out is not None:
        picks=['clip','hard','raw_taper','rgb_taper','both_tapers','both_keep_blue','both_smooth_delta']
        picks=[k for k in picks if k in options]
        yy,xx=np.where(roi)
        sl=np.s_[yy.min():yy.max()+1,xx.min():xx.max()+1]
        panel=Image.new('RGB',(240*len(picks),265),(25,25,25))
        pen=ImageDraw.Draw(panel)
        for i,k in enumerate(picks):
            view=encode(options[k][sl],d,-4).resize((240,240),Image.Resampling.NEAREST)
            pen.text((240*i+5,6),k,fill='white')
            panel.paste(view,(240*i,25))
        panel.save(out/'review-magenta-boundary.png')
    return dict(rgb=result,raw=raw_results,score_count=int(area.sum()),native_reference_is_diagnostic=mode=='native')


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
    base=decode(clipped)
    options,raw_results,seam=variants(base,clipped,maxdn,valid,cfa,decode)
    domain=roi&binary_dilation(~valid,iterations=2)
    return dict(rgb={k:{**metrics(v,ground,Y,domain,clipped/maxdn,valid,cfa,wb,np.eye(3)),
                        'fixed_boundary':edge_measure(v,ground,seam,Y,np.eye(3),domain)}
        for k,v in {'clip':base,**options}.items()},raw=raw_results,score_count=int(domain.sum()))


if __name__=='__main__':
    out=Path(sys.argv[1])
    d,path=read_case('magenta')
    result={str(k):evaluate(d,path,k,out) for k in ('native',.90,.97)}
    synths={f'{s}_{k}':synth(k,s) for s in ('bayer','xtrans') for k in ('shared','blue_only')}
    (out/'review-magenta-boundary.json').write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),real=result,synthetic=synths),
        indent=2,allow_nan=False)+'\n')
