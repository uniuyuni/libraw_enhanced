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
PRESERVE = "--preserve" in sys.argv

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
    return prior,active


def composite(d,fusion):
    prior,active=recover(d)
    base=d['base']; shape=active.shape; valid=d['valid'];cfa=d['cfa'];w=d['weight'];core=d['core']
    active &= (fusion>=0).all(-1) & (fusion[...,1]>=d['before'][...,1])
    old=fusion.astype(float); delta=(prior-old)
    n=int(active.sum()); gate=np.zeros(shape,float)
    if not n:return (prior,old,old,gate,dict(measured_edges=0))
    ids=np.full(active.size,-1);ids[active.ravel()]=np.arange(n)
    raw=(d['mosaic']*d['wb'][cfa]).ravel().astype(float)
    from scipy.ndimage import uniform_filter
    from scipy.optimize import minimize
    def count(mask):return uniform_filter(mask.astype(float),7,mode='constant')
    coverage=[]
    for k in range(3):
        sites=cfa==k;nsite=count(sites)
        coverage.append(np.divide(count(valid&sites),nsite,out=np.zeros_like(nsite),where=nsite>1e-12))
    initial=np.clip(1-np.maximum.reduce(coverage)[active],0,1)
    # Only differences directly measured at two sites of the same color guide the mixture.
    ii=[];jj=[];value=[];rhs=[];offset=0
    for k in range(3):
        obs=valid&(cfa==k)&np.isfinite(raw.reshape(shape));uv=delta[...,k].ravel();ov=old[...,k].ravel()
        for p,q,wgt,measured in edges(active,obs):
            if not measured or not p.size:continue
            ip,iq=ids[p],ids[q];pok=ip>=0;qok=iq>=0;ix=np.arange(len(p))+offset;mult=np.sqrt(wgt)
            ii.extend((ix[pok],ix[qok]));jj.extend((ip[pok],iq[qok]));value.extend((-mult*uv[p[pok]],mult*uv[q[qok]]))
            rhs.append(mult*((raw[q]-raw[p])-(ov[q]-ov[p])));offset+=len(p)
    if not offset:
        gate[active]=initial;out=old+gate[...,None]*delta;return prior,out,out,gate,dict(measured_edges=0)
    matrix=coo_matrix((np.concatenate(value),(np.concatenate(ii),np.concatenate(jj))),shape=(offset,n)).tocsr()
    target=np.zeros(offset) if PRESERVE else np.concatenate(rhs)
    # The local RGB proposal size sets the units of the prior on blend weights.
    magnitude=np.maximum(np.sum(delta[active]**2,axis=-1),1e-10)
    regularizer=magnitude/RADIUS**2
    left=[];right=[];weights=[]
    for p,q,_,_ in edges(active,np.zeros(shape,bool)):
        ip,iq=ids[p],ids[q];both=(ip>=0)&(iq>=0);ip=ip[both];iq=iq[both]
        left.append(ip);right.append(iq);weights.append((magnitude[ip]+magnitude[iq])*.5)
    left=np.concatenate(left);right=np.concatenate(right);weights=np.concatenate(weights)
    def loss(a):
        e=matrix@a-target;d=a-initial;step=a[right]-a[left];weighted=weights*step
        g=matrix.T@e+regularizer*d
        g+=np.bincount(right,weighted,minlength=n)-np.bincount(left,weighted,minlength=n)
        return .5*(e@e+np.sum(regularizer*d*d)+step@weighted),g
    diag=np.asarray(matrix.power(2).sum(axis=0)).ravel()+regularizer
    diag+=np.bincount(left,weights,minlength=n)+np.bincount(right,weights,minlength=n)
    scale=np.sqrt(diag)
    def scaled_loss(x):
        value,derivative=loss(x/scale)
        return value,derivative/scale
    solved=minimize(scaled_loss,initial*scale,jac=True,bounds=list(zip(np.zeros_like(scale),scale)),method='L-BFGS-B',options={'maxiter':2000,'ftol':1e-13,'gtol':1e-7})
    revised=solved.x/scale
    assert np.isfinite(revised).all() and loss(revised)[0]<=loss(initial)[0]+1e-12
    gate[active]=revised; initial_gate=np.zeros(shape,float);initial_gate[active]=initial
    nominal=old+initial_gate[...,None]*delta;out=old+gate[...,None]*delta
    keep=core|(w==0);assert np.array_equal(out[keep],base[keep]) and np.isfinite(out).all()
    assert np.all(out[...,1][active]>=d['before'][...,1][active].astype(float)-1e-12)
    return prior,nominal,out,gate,dict(measured_edges=offset,converged=bool(solved.success),message=str(solved.message),iterations=int(solved.nit),energy=[float(loss(initial)[0]),float(loss(revised)[0])])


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
        prior,nominal,out,gate,checks=composite(d,current);active=gate>0;Y=d['y_coeff'];v=d['valid'];truth=None
        if name=='sun':
            with np.load(R/'tests/results/local-highlight-fill-v2/linear.npz') as z:truth=z['colour-y'];mask=z['affected']
        elif t:
            with np.load(t) as z:truth=z['truth'];mask=z['score'] if 'score' in z.files else binary_dilation(~v,iterations=8)&(truth.min(-1)<1)&((truth@Y)>1e-8)
        else:mask=d['roi']&(d['weight']>0)&~d['core']
        if name=='no_op':assert np.array_equal(out,d['base'])
        m=score(dict(fusion=current,prior=prior,nominal=nominal,constrained=out),mask,Y,truth,d if 'line' in name else None)
        report[name]=dict(active=int(active.sum()),scored=int(mask.sum()),checks=checks,metrics=m,input_sha256=hashlib.sha256(inp.read_bytes()).hexdigest())
        print(name,report[name]['active'],{k:round(v.get('q_MAE',v['hf']),6) for k,v in m.items()},flush=True)
    (O/('constrained-mix-preserve.json' if PRESERVE else 'constrained-mix-scaled.json')).write_text(json.dumps(dict(cases=report,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
