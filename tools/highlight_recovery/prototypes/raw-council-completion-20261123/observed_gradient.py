"""Constrain appearance fill with differences between surviving same-color RAW samples."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

O=Path(__file__).resolve().parent
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave')
sys.path.insert(0,str(R/'scripts'))
from local_highlight_fill import implement_local_fill

RADIUS=3

def edge_indices(shape, dy, dx):
    h,w=shape
    return (np.s_[max(0,-dy):min(h,h-dy),max(0,-dx):min(w,w-dx)],
            np.s_[max(0,dy):min(h,h+dy),max(0,dx):min(w,w+dx)])


def edges(active, observed):
    """Grid for smooth correction, plus shortest same-color observed pairs in four directions."""
    y,x=np.indices(active.shape); flat=y*active.shape[1]+x
    for dy,dx in ((0,1),(1,0)):
        a,b=edge_indices(active.shape,dy,dx); use=active[a]|active[b]
        yield flat[a][use],flat[b][use],1.,False
    for dy,dx in ((0,1),(1,0),(1,1),(1,-1)):
        has=np.zeros(active.shape,bool)
        for step in range(1,RADIUS+1):
            a,b=edge_indices(active.shape,dy*step,dx*step)
            seen=observed[a]&observed[b]&~has[a]
            has[a] |= seen
            use=seen&(active[a]|active[b])
            yield flat[a][use],flat[b][use],1./(step*step*(dx*dx+dy*dy)),True


def recover(d):
    b,before,valid,cfa,Y,w,core=(d[k] for k in ('base','before','valid','cfa','y_coeff','weight','core'))
    _,filled,meta,_=implement_local_fill(b,before,valid,cfa,Y,preserve_mask=core)
    active=meta['affected']&(w>0)&~core&(b>=0).all(-1)
    raw=(d['mosaic']*d['wb'][cfa]).ravel().astype(float)
    prior=b.astype(float).copy()
    f=filled[active]*np.maximum(1.,before[...,1][active]/filled[...,1][active])[:,None]
    prior[active]+=w[active,None]*(f-prior[active]);out=prior.copy()
    n=int(active.sum()); ids=np.full(active.size,-1); ids[active.ravel()]=np.arange(n)
    checks=[]
    for k in range(3):
        if not n:break
        point=prior[...,k].ravel(); aa=[];bb=[]; vv=[]; rhs=np.zeros(n); degree=np.full(n,1./RADIUS**2); nobs=0
        for p,q,weight,is_meas in edges(active,valid&(cfa==k)&np.isfinite(raw.reshape(valid.shape))):
            ip,iq=ids[p],ids[q]; u=ip>=0; v=iq>=0; both=u&v
            np.add.at(degree,ip[u],weight); np.add.at(degree,iq[v],weight)
            aa.extend((ip[both],iq[both]));bb.extend((iq[both],ip[both]));vv.extend((np.full(both.sum(),-weight),np.full(both.sum(),-weight)))
            if is_meas:
                residual=(raw[q]-raw[p])-(point[q]-point[p]);nobs+=len(p)
                np.add.at(rhs,ip[u],-weight*residual[u]);np.add.at(rhs,iq[v],weight*residual[v])
        matrix=coo_matrix((np.concatenate(vv),(np.concatenate(aa),np.concatenate(bb))),shape=(n,n)).tocsc()+diags(degree,format='csc')
        correction=spsolve(matrix,rhs)
        np.testing.assert_allclose(matrix@correction,rhs,atol=1e-9,rtol=1e-8)
        target=point[active.ravel()] + correction*w[active]
        lower=before[...,1][active] if k==1 else 0.
        out[...,k][active]=np.maximum(target,lower)
        checks.append(dict(measured_edges=nobs, lower_projected=int(np.count_nonzero(target<lower))))
    keep=(w==0)|core|(b<0).any(-1)
    assert np.isfinite(out).all() and np.array_equal(out[keep],b[keep]);assert np.all(out[...,1][active]>=before[...,1][active])
    return prior,out,active,checks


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
        prior,out,active,checks=recover(d);Y=d['y_coeff'];v=d['valid'];truth=None
        if name=='sun':
            with np.load(R/'tests/results/local-highlight-fill-v2/linear.npz') as z:truth=z['colour-y'];mask=z['affected']
        elif t:
            with np.load(t) as z:truth=z['truth'];mask=z['score'] if 'score' in z.files else binary_dilation(~v,iterations=8)&(truth.min(-1)<1)&((truth@Y)>1e-8)
        else:mask=d['roi']&(d['weight']>0)&~d['core']
        if name=='no_op':assert np.array_equal(out,d['base'])
        m=score(dict(fusion=current,prior=prior,gradient=out),mask,Y,truth,d if 'line' in name else None)
        report[name]=dict(active=int(active.sum()),scored=int(mask.sum()),checks=checks,metrics=m,input_sha256=hashlib.sha256(inp.read_bytes()).hexdigest())
        print(name,report[name]['active'],{k:round(v.get('q_MAE',v['hf']),6) for k,v in m.items()},flush=True)
    (O/'observed-gradient.json').write_text(json.dumps(dict(cases=report,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
