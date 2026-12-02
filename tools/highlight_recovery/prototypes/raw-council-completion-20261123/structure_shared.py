"""Fixed structural counterfactual for applying the existing appearance fill."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, find_objects, label
O=Path(__file__).resolve().parent
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave')
sys.path.insert(0,str(R/'scripts'))
from local_highlight_fill import implement_local_fill

RING_OUTER = 12
MAX_ABS_LOG_P95 = .025

def support(mosaic, valid, cfa):
    # Use the same saturation expansion as the appearance prior. Fit no demosaiced samples.
    expanded=binary_dilation(~valid,structure=np.ones((7,7),bool))
    components,count=label(expanded,structure=np.ones((3,3),bool))
    verdict=np.zeros(count+1,bool); rows=[]
    for idx,box in enumerate(find_objects(components),1):
        y,x=box
        if any(v.start==0 or v.stop==n for v,n in zip(box,valid.shape)):
            rows.append(dict(sites=int(np.prod([y.stop-y.start,x.stop-x.start])),state='patch_edge')); continue
        y=slice(max(0,y.start-RING_OUTER),min(valid.shape[0],y.stop+RING_OUTER))
        x=slice(max(0,x.start-RING_OUTER),min(valid.shape[1],x.stop+RING_OUTER))
        own=components[y,x]==idx
        dist=distance_transform_edt(~own)
        ring=(dist>=1)&(dist<=RING_OUTER)&valid[y,x]&(components[y,x]==0)
        v=mosaic[y,x].astype(float); ring &= np.isfinite(v)&(v>0)
        yy,xx=np.indices(own.shape); cy,cx=np.mean(np.argwhere(own),axis=0)
        dy=yy-cy; dx=xx-cx
        angle=np.floor((np.arctan2(dy,dx)+np.pi)*(8/(2*np.pi))).astype(int)%8
        sx=dx/max(1.,abs(dx).max()); sy=dy/max(1.,abs(dy).max())
        design=np.stack((np.ones_like(sx),sx,sy,sx*sx,sx*sy,sy*sy),-1)
        # Surface shape shared by RGB, with an independent log offset per filter.
        c=cfa[y,x]
        channels=np.eye(3)[c]
        design=np.concatenate((channels,design[...,1:]),axis=-1)
        counts=[int((ring&(c==k)).sum()) for k in range(3)]
        constancy_errors=[]
        predictions=[]
        for split in (0,1):
            train=ring&(angle%2==split); test=ring&~train
            if any((m&(c==k)).sum()<12 for m in (train,test) for k in range(3)):continue
            fit,_,rank,sv=np.linalg.lstsq(design[train],np.log(v[train]),rcond=None)
            if rank<8 or sv[-1]<1e-3*sv[0]:continue
            for k in range(3):
                sel=test&(c==k)
                constancy_errors.append(float(np.quantile(abs(design[sel]@fit-np.log(v[sel])),.95)))
            predictions.append(fit[:3].tolist())
        errors=constancy_errors
        metrics=dict(samples=counts, p95=errors, log_channel_offsets=predictions)
        status='weak_support' if len(errors)!=6 else ('smooth' if max(errors)<=MAX_ABS_LOG_P95 else 'model_mismatch')
        verdict[idx]=status=='smooth'
        rows.append(dict(sites=int(own.sum()), state=status, channels=metrics))
    return verdict[components],rows


def predict(d):
    b,before,v,c,k,w,core=(d[n] for n in ('base','before','valid','cfa','y_coeff','weight','core'))
    allowed,rows=support(d['mosaic'],v,c)
    _, fill,info,_=implement_local_fill(b,before,v,c,k,preserve_mask=core)
    m=info['affected'] & (w>0) & ~core & (b>=0).all(-1)
    prior=b.astype(float).copy()
    f=fill[m]*np.maximum(1.,before[...,1][m]/fill[...,1][m])[:,None]
    prior[m]+=w[m,None]*(f-prior[m])
    return m&allowed,prior,rows


def main():
    report={}
    for name in ('sun','flower_petals','flower_leaf','sky','room'):
        p=O.parent/'raw-council-20261121'/'replay'/name
        with np.load(p/'inputs.npz') as z:d=dict(z)
        with np.load(p/'result.npz') as z:old=z['ratio']
        mask,prior,rows=predict(d); out=old.copy(); out[mask]=prior[mask]
        b=d['base']; k=d['y_coeff']; roi=d['roi']; core=d['core']; w=d['weight']
        assert np.array_equal(out[core|(w==0)],b[core|(w==0)]) and np.isfinite(out).all()
        view=roi&(w>0)&~core
        stats=dict(accepted_pixels=int((mask&view).sum()),active_pixels=int(view.sum()),components=rows,
                   active_peak=[float(a[view].max()) for a in (old,out)])
        if name=='sun':
            with np.load(R/'tests/results/local-highlight-fill-v2/linear.npz') as z:t=z['colour-y'];s=z['affected']
            stats['rgb_MAE']=[float(abs(a[s]-t[s]).mean()) for a in (old,out)]
        report[name]=stats
        print(name,stats['accepted_pixels'],stats['active_pixels'],stats.get('rgb_MAE'),[(r['sites'],r['state']) for r in rows if r['sites']>=50])
    (O/'structure-shared-real.json').write_text(json.dumps(dict(cases=report, code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
