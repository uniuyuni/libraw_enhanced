"""Two stages: preserve measured RAW with a common gain, then render smooth chromatic gains."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter,binary_dilation
O=Path(__file__).resolve().parent
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave');sys.path.insert(0,str(R/'scripts'))
from local_highlight_fill import implement_local_fill

RADIUS=3

def lowpass(source,mask):
    den=gaussian_filter(mask.astype(float),RADIUS,mode='constant')
    return np.stack([np.divide(gaussian_filter(np.where(mask,source[...,k],0.),RADIUS,mode='constant'),den,
                        out=np.zeros_like(den),where=den>1e-12) for k in range(source.shape[-1])],-1)


def render(d,current):
    base,before,v,c,Y,w,core=(d[k] for k in ('base','before','valid','cfa','y_coeff','weight','core'))
    raw=(d['mosaic']*d['wb'][c]).astype(float)
    old=current.astype(float).copy()
    edit=(w>0)&~core&(base>=0).all(-1)&(old>=0).all(-1)
    possible=edit&v&np.isfinite(raw)&(raw>=0)
    conflict=possible&(c==1)&(raw<before[...,1])
    hard=possible&~conflict
    recovered=old.copy(); yy,xx=np.where(hard); recovered[yy,xx,c[hard]]=raw[hard]
    assert np.array_equal(recovered[yy,xx,c[hard]], raw[hard])
    # Exact same-color observation plus minimal adjustment to preserve original Y.
    # The remaining two RGB values lie on a line. Clamp its least-squares solution to the feasible interval.
    constrained=recovered.copy(); feasible_count=0; y_index=[]; x_index=[]
    for k in range(3):
        a,b=[i for i in range(3) if i!=k]
        selected=hard&(c==k); r=old[selected]; rr=recovered[selected];
        weights=np.array([Y[a],Y[b]]); norm=float(weights@weights)
        if not norm:continue
        original=r[:,[a,b]]; target=(r@Y)-Y[k]*raw[selected]
        corrected=original+((target-original@weights)/norm)[:,None]*weights
        along=np.array([-weights[1],weights[0]])/np.sqrt(norm)
        mins=np.zeros_like(corrected)
        if a==1:mins[:,0]=before[...,1][selected]
        if b==1:mins[:,1]=before[...,1][selected]
        lo=np.full(len(target),-np.inf);hi=np.full(len(target),np.inf);ok=np.ones(len(target),bool)
        for u in (0,1):
            if along[u]>0:lo=np.maximum(lo,(mins[:,u]-corrected[:,u])/along[u])
            elif along[u]<0:hi=np.minimum(hi,(mins[:,u]-corrected[:,u])/along[u])
            else:ok &= corrected[:,u]>=mins[:,u]
        ok &= lo<=hi
        parameter=np.clip(0,lo[ok],hi[ok]); rr[np.ix_(ok,[a,b])]=corrected[ok]+parameter[:,None]*along
        y,x=np.where(selected);constrained[y[ok],x[ok]]=rr[ok]
        y_index.extend(y[ok]);x_index.extend(x[ok]);feasible_count+=int(ok.sum())
    np.testing.assert_allclose(constrained[y_index,x_index]@Y,old[y_index,x_index]@Y,rtol=1e-12,atol=1e-12)
    assert np.all(constrained[y_index,x_index,1] >= before[y_index,x_index,1].astype(float)-1e-10)
    assert np.array_equal(constrained[yy,xx,c[hard]],raw[hard])
    carrier=constrained
    _,fill,meta,_=implement_local_fill(base,before,v,c,Y,preserve_mask=core)
    active=meta['affected']&edit&(carrier>0).all(-1)&(fill>0).all(-1)
    prior=base.astype(float).copy()
    f=fill[active]*np.maximum(1.,before[...,1][active]/fill[...,1][active])[:,None]
    prior[active]+=w[active,None]*(f-prior[active]);
    # Smooth log RGB gain with observed support as a continuous constraint on the amplitude.
    log_gain=np.zeros_like(carrier)
    log_gain[active]=np.log(prior[active]/carrier[active]); gain=lowpass(log_gain,active)
    from scipy.ndimage import uniform_filter
    def mean(mask):return uniform_filter(mask.astype(float),7,mode='constant')
    cfa_support=[]
    for k in range(3):
        den=mean(c==k);cfa_support.append(np.divide(mean(v&(c==k)),den,out=np.zeros_like(den),where=den>1e-12))
    lack=np.clip(1-np.maximum.reduce(cfa_support),0,1)
    out=carrier.copy(); proposal=carrier[active]*np.exp((w[active]*lack[active])[:,None]*gain[active]);
    proposal*=np.maximum(1.,before[...,1][active]/proposal[:,1])[:,None]
    out[active]=proposal
    keep=(w==0)|core|(base<0).any(-1)
    for im in (out,recovered,carrier,prior):assert np.array_equal(im[keep],base[keep]) and np.isfinite(im).all()
    assert np.all(out[...,1][active]>=before[...,1][active].astype(float)-1e-10)
    assert np.array_equal(recovered[yy,xx,c[hard]],raw[hard])
    return prior,recovered,carrier,out,active,dict(pinned=int(hard.sum()),green_conflict=int(conflict.sum()),rendering_lack_nonzero=int((active&(lack>1e-12)).sum()),equal_y_feasible=feasible_count)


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
        prior,physical,carrier,out,active,checks=render(d,current);Y=d['y_coeff'];v=d['valid'];truth=None
        if name=='sun':
            with np.load(R/'tests/results/local-highlight-fill-v2/linear.npz') as z:truth=z['colour-y'];mask=z['affected']
        elif t:
            with np.load(t) as z:truth=z['truth'];mask=z['score'] if 'score' in z.files else binary_dilation(~v,iterations=8)&(truth.min(-1)<1)&((truth@Y)>1e-8)
        else:mask=d['roi']&(d['weight']>0)&~d['core']
        if name=='no_op':assert np.array_equal(out,d['base'])
        m=score(dict(fusion=current,prior=prior,physical=physical,carrier=carrier,render=out),mask,Y,truth,d if 'line' in name else None)
        report[name]=dict(active=int(active.sum()),scored=int(mask.sum()),checks=checks,metrics=m,input_sha256=hashlib.sha256(inp.read_bytes()).hexdigest())
        print(name,report[name]['active'],{k:round(v.get('q_MAE',v['hf']),6) for k,v in m.items()},flush=True)
    (O/'two-stage-feasible-luma.json').write_text(json.dumps(dict(cases=report,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
