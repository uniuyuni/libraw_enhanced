"""Two stages: preserve measured RAW with a common gain, then render smooth chromatic gains."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter,binary_dilation
O=Path(__file__).resolve().parent
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave');sys.path.insert(0,str(R/'scripts'))
from local_highlight_fill import implement_local_fill

RADIUS=3

def reconstruct(d,current):
    base,before,v,c,w,core = (d[k] for k in ('base','before','valid','cfa','weight','core'))
    raw=(d['mosaic']*d['wb'][c]).astype(float)
    cur=current.astype(float).copy()
    edit=(w>0)&~core&(base>=0).all(-1)&(cur>0).all(-1)
    own=np.take_along_axis(cur,c[...,None],axis=-1)[...,0]
    hard = edit & v & (raw>0)
    logg=np.zeros_like(raw)
    logg[hard]=np.log(raw[hard]/own[hard]); support=gaussian_filter(hard.astype(float),RADIUS,mode='constant')
    field=np.divide(gaussian_filter(logg,RADIUS,mode='constant'),support,out=np.zeros_like(support),where=support>1e-12)
    field[hard]=logg[hard]
    recovered=cur.copy()
    recovered[edit]*=np.exp(field[edit,None])
    # Exact write for the measured component to remove last-bit rounding.
    y,x=np.where(hard); recovered[y,x,c[hard]]=raw[hard]
    own=np.take_along_axis(recovered,c[...,None],axis=-1)[...,0]
    assert np.array_equal(own[hard],raw[hard])
    conflict=hard&(recovered[...,1]<before[...,1].astype(float)-1e-10)
    below_clipped=edit&~v&(own<raw-1e-10)
    return recovered,hard,edit,dict(pinned=int(hard.sum()),green_conflict=int(conflict.sum()),clipped_proxy_below=int(below_clipped.sum()))


def render(d,current):
    base,before,v,c,Y,w,core=(d[k] for k in ('base','before','valid','cfa','y_coeff','weight','core'))
    recovered,hard,editable,diagnostic=reconstruct(d,current)
    _,filled,meta,_=implement_local_fill(base,before,v,c,Y,preserve_mask=core)
    active=meta['affected']&editable&(recovered>0).all(-1)&(filled>0).all(-1)
    prior=base.astype(float).copy()
    prop=filled[active]*np.maximum(1.,before[...,1][active]/filled[...,1][active])[:,None]
    prior[active]+=w[active,None]*(prop-prior[active]);
    # Gaussian mean of log chromatic ratios only. Same scale and masks for all channels.
    ratio=np.zeros_like(prior)
    ratios=np.log(prior[active]/recovered[active]); ratio[active]=ratios-ratios[:,1,None]
    den=gaussian_filter(active.astype(float),RADIUS,mode='constant')
    gains=np.zeros_like(ratio)
    for k in (0,2):
        np.divide(gaussian_filter(ratio[...,k],RADIUS,mode='constant'),den,out=gains[...,k],where=den>1e-12)
    out=recovered.copy(); proposed=recovered[active]*np.exp(w[active,None]*gains[active])
    yr=recovered[active]@Y;yp=proposed@Y
    ok=np.isfinite(yp)&(yp>0)&(yr>0)&np.isfinite(proposed).all(-1)
    idx=np.flatnonzero(active)[ok]
    # Rendered Y is maintained unless the renderer needs the pre-recovery G floor.
    rgb=proposed[ok]; low=before[...,1].ravel()[idx]/rgb[:,1]
    out.reshape(-1,3)[idx]=rgb*np.maximum(yr[ok]/yp[ok],low)[:,None]
    keep=(w==0)|core
    for im in (out,recovered,prior):assert np.array_equal(im[keep],base[keep]) and np.isfinite(im).all()
    assert np.all(out[...,1].ravel()[idx]>=before[...,1].ravel()[idx].astype(float)-1e-10)
    # Physical state and rendered state are separately returned; render leaves the pins untouched in the physical state.
    own=np.take_along_axis(recovered,c[...,None],axis=-1)[...,0]
    assert np.array_equal(own[hard],(d['mosaic']*d['wb'][c]).astype(float)[hard])
    diagnostic['render_active']=len(idx)
    return prior,recovered,out,active,diagnostic

def score(images,mask,Y,truth=None,d=None):
    metrics={}
    for name,a in images.items():
        values=a[mask].astype(float)
        if not values.size:continue
        lum=a@Y
        row=dict(peak=float(values.max()),hf=float(np.sqrt(np.mean((lum-gaussian_filter(lum,1))[mask]**2))))
        if truth is not None:
            t=truth[mask];row['rgb_MAE']=float(abs(values-t).mean()); y=values@Y;ty=t@Y
            pos=(y>0)&(ty>0);row['q_MAE']=float(abs(values[pos]/y[pos,None]-t[pos]/ty[pos,None]).mean())
            if d is not None:
                yy,xx=np.indices(mask.shape); y0,x0=np.argwhere(d['roi']).min(axis=0); line=abs((yy-y0)-(.32*(xx-x0)+38))<=2
                selection=mask[:-1]&mask[1:]&(line[:-1]|line[1:]);s=np.diff(lum-truth@Y,axis=0)[selection]
                if s.size:row['line_Ystep_p95']=float(np.quantile(abs(s),.95))
        metrics[name]=row
    return metrics


def main():
    real=O.parent/'raw-council-20261121'/'replay'; P=O.parent/'raw-council-20261121'
    sources=[]
    for name in ('sun','flower_petals','flower_leaf','sky','room'):
        sources.append((name,real/name/'inputs.npz',real/name/'result.npz','ratio',None))
    for name in ('warm_to_neutral','true_magenta','colour_boundary','no_op'):
        sources.append((name,P/(name+'-colour-pair-inputs.npz'),P/(name+'-colour-pair.npz'),'current',R/'tests/results/no-rb-synthetic'/(name+'.npz')))
    for path in sorted((O/'holdout-padded').glob('*-inputs.npz')):
        name=path.name.removesuffix('-inputs.npz');sources.append((name,path,path.with_name(name+'-current.npz'),'current',path.with_name(name+'-truth.npz')))
    report={}
    for name,inp,ref,ref_key,t in sources:
        with np.load(inp) as z:d=dict(z)
        with np.load(ref) as z:current=z[ref_key]
        prior,physical,out,active,checks=render(d,current);Y=d['y_coeff'];v=d['valid'];truth=None
        if name=='sun':
            with np.load(R/'tests/results/local-highlight-fill-v2/linear.npz') as z:truth=z['colour-y'];mask=z['affected']
        elif t:
            with np.load(t) as z:truth=z['truth'];mask=z['score'] if 'score' in z.files else binary_dilation(~v,iterations=8)&(truth.min(-1)<1)&((truth@Y)>1e-8)
        else:mask=d['roi']&(d['weight']>0)&~d['core']
        if name=='no_op':assert np.array_equal(out,d['base'])
        m=score(dict(fusion=current,prior=prior,physical=physical,render=out),mask,Y,truth,d if 'line' in name else None)
        report[name]=dict(active=int(active.sum()),scored=int(mask.sum()),checks=checks,metrics=m,input_sha256=hashlib.sha256(inp.read_bytes()).hexdigest())
        print(name,report[name]['active'],{k:round(v.get('q_MAE',v['hf']),6) for k,v in m.items()},flush=True)
    (O/'two-stage-spectrum.json').write_text(json.dumps(dict(cases=report,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
