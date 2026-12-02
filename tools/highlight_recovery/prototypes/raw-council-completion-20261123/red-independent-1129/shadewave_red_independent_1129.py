"""Independent roof and synthetic tests of the fixed IMGP1299 red recipe."""
from pathlib import Path
import sys,json,hashlib

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_cdt, gaussian_filter, label, maximum_filter

root=Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path.insert(0,str(root))
import shadewave_red_first as red
from review_local_holdout_1128 import decoder, read_case, recover
from raw_first_real import EXE, RAW, R, subprocess

header=RAW['IMGP1858']


def roof():
    d,_=read_case('sky')
    with np.load(R/'tests/results/highlight_recovery_v3/cache/sky.npz') as z:
        y,x=np.array([1824,3744])-z['origin']
        pad=36
        sl=np.s_[y-pad:y+300+pad,x-pad:x+300+pad]
        cfa=z['cfa'][sl]
        raw=z['mosaic'][sl].astype(np.float32)-z['black_levels'][cfa]
        valid=~z['clipped'][sl]
    roi=np.zeros(valid.shape,bool)
    roi[pad:-pad,pad:-pad]=True
    assert roi.sum()==90000
    settings={**d,'Y':d['y_coeff'],'threshold':.47249844670295715}
    return dict(dn=raw,cfa=cfa,roi=roi,valid=valid),settings


def rgb_metrics(img,truth,area,Y):
    de=img-truth
    y=img@Y; ty=truth@Y
    q=area&(y>0)&(ty>0)&(img>=0).all(-1)&(truth>=0).all(-1)
    difference=de@Y
    return dict(rgb_mae=float(abs(de[area]).mean()),
                q_mae=float(abs(img[q]/y[q,None]-truth[q]/ty[q,None]).mean()),
                detail_y_mae=float(abs((difference-gaussian_filter(difference,1.5))[area]).mean()))


def route_rgb(base,legacy,restored,isolated,valid,cfa,transform,*,require_red_tint):
    groups,count=label(maximum_filter(~valid,size=5))
    other=np.bincount(groups[(~valid)&(cfa!=0)],minlength=count+1)
    clipped=np.bincount(groups[~valid],minlength=count+1)
    seeds=isolated&(20*other[groups]<=clipped[groups])
    dist=distance_transform_cdt(~seeds,metric='taxicab') if seeds.any() else np.full(valid.shape,8)
    z=np.clip((8.-dist)/6.,0.,1.)
    display=base@transform.T
    redness=display[...,0]/np.maximum(np.maximum(display[...,1],display[...,2]),.05)
    q=np.clip((redness-1.20)/.60,0.,1.)
    shape=z*z*(3.-2.*z)
    if require_red_tint:
        shape*=q*q*(3.-2.*q)
    mask=shape.astype(np.float32)
    mask[np.signbit(base).any(-1)|np.signbit(legacy).any(-1)]=0.
    switch=mask>0
    render=legacy.copy()
    render[switch]=legacy[switch]+mask[switch,None]*(restored[switch]-legacy[switch])
    assert np.array_equal(render[~switch].view(np.uint32),legacy[~switch].view(np.uint32))
    return render,switch


def roof_tint_ablation(item,settings):
    dn,valid,cfa,roi=(item[k] for k in ('dn','valid','cfa','roi'))
    decode=decoder({**settings,'cfa':cfa},header)
    truth=decode(dn)
    allowed=roi & ~binary_dilation(~valid,iterations=4)
    known=allowed & valid & (cfa==0) & (dn>0)
    res={}
    for cutoff in (.90,.97):
        artificial=valid&(cfa==0)&(dn>int(np.floor(np.quantile(dn[known],cutoff))))
        clipped=dn.copy()
        clipped[artificial]=int(np.floor(np.quantile(dn[known],cutoff)))
        good=valid&~artificial
        area=allowed&binary_dilation(artificial&known,iterations=2)
        base=decode(clipped)
        legacy=recover(base,settings['threshold'])
        choices,isolated=red.repair(clipped,good,cfa,settings['wb'])
        restored=decode(choices['four_origin'])
        outputs={key:route_rgb(base,legacy,restored,isolated,good,cfa,settings['transform'],require_red_tint=value)
                 for key,value in [('with_red_tint',True),('without_red_tint',False)]}
        res[str(cutoff)]={k:{**rgb_metrics(img,truth,area,settings['Y']),
                            'routed_in_score':int((zone&area).sum()),
                            'changed_in_roi':int((roi&np.any(img!=legacy,axis=-1)).sum())}
                          for k,(img,zone) in outputs.items()}
    return res


def synthetic(name,phase,transform):
    y,x=np.indices((146,146))
    pattern=np.array([int(v) for v in subprocess.check_output([str(EXE),str(header)],text=True).split()]).reshape(6,6)
    cfa=pattern[(y+phase)%6,(x+phase)%6]
    xx=x-.32*y
    ridge=1.+.50*np.exp(-((xx-48)/11.)**2)
    ridge+=.06*np.cos((x+2*y)/2.8)
    rgb=np.array([.85,.32,.24])[None,None,:]*ridge[...,None]
    if name=='colour_boundary':
        # Across a diagonal edge, both donors continue unchanged while the red
        # reflectance has a second level. Shared G/B texture cannot explain it.
        rgb[...,0]*=np.where(xx>49.,1.45,1.)
    maximum=16319.
    wb=np.array([2.109375,1.,1.70703125])
    if name=='neutral_reflection':
        rgb=(1.65/wb)[None,None,:]*ridge[...,None]
    true=np.take_along_axis(rgb,cfa[...,None],axis=-1)[...,0]*maximum
    raw=np.minimum(true,maximum).astype(np.float32)
    valid=true<maximum
    area=(y>=23)&(y<123)&(x>=23)&(x<123)
    hits=(~valid)&(cfa==0)&area
    truth_mask=area&binary_dilation(~valid,iterations=2)
    decode=decoder(dict(cfa=cfa,wb=wb,maximum=maximum),header)
    truth=decode(true.astype(np.float32))
    base=decode(raw)
    legacy=recover(base,.47249844670295715)
    choices,isolated=red.repair(raw,valid,cfa,wb)
    restored=decode(choices['four_origin'])
    Y=np.array([.2126,.7152,.0722])@transform
    render,switch=route_rgb(base,legacy,restored,isolated,valid,cfa,transform,require_red_tint=True)
    assert np.array_equal(choices['four_origin'][valid].view(np.uint32),raw[valid].view(np.uint32))
    return dict(clips=np.bincount(cfa[area&~valid],minlength=3).tolist(),
                repaired_red=int((hits&(choices['four_origin']>raw)).sum()),
                routed_pixels=int((area&switch).sum()),
                held_red_before_dn=float(abs(true[hits]-raw[hits]).mean()),
                held_red_repaired_dn=float(abs(true[hits]-choices['four_origin'][hits]).mean()),
                metrics={k:rgb_metrics(v,truth,truth_mask,Y) for k,v in
                 [('clip',base),('legacy',legacy),('raw_first',restored),('fixed_gate',render)]})


if __name__=='__main__':
    out=Path(sys.argv[1])
    item,settings=roof()
    red.path=header
    roof_report=red.run('red',item,settings,out)
    scenes=('shared_red','colour_boundary','neutral_reflection')
    new={f'{name}_{phase}':synthetic(name,phase,settings['transform']) for name in scenes for phase in (0,1)}
    (out/'red-independent-1129.json').write_text(json.dumps(dict(
        source_red_sha256=hashlib.sha256(Path(red.__file__).read_bytes()).hexdigest(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        real=roof_report,synthetic=new,roof_tint_ablation=roof_tint_ablation(item,settings)),indent=2,allow_nan=False)+'\n')
