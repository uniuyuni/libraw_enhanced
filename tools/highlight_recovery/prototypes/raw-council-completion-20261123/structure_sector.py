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
    allowed=np.zeros(valid.shape,float); rows=[]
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
        angle=(np.arctan2(dy,dx)+2*np.pi)%(2*np.pi)
        sx=dx/max(1.,abs(dx).max()); sy=dy/max(1.,abs(dy).max())
        design=np.stack((np.ones_like(sx),sx,sy,sx*sx,sx*sy,sy*sy),-1)
        step=2*np.pi/12
        period=2 if np.array_equal(cfa[:,2:],cfa[:,:-2]) and np.array_equal(cfa[2:],cfa[:-2]) else 6
        split_map=(((yy+y.start)//period)+((xx+x.start)//period))%2
        sectors=[]
        for center in np.arange(12)*step:
            distance=abs((angle-center+np.pi)%(2*np.pi)-np.pi)
            local_ring=ring&(distance<=step*1.5)
            stats=[]
            for chan in (0,1,2):
                use=local_ring&(cfa[y,x]==chan)
                for split in (0,1):
                    train=use&(split_map==split); test=use&~train
                    if train.sum()<12 or test.sum()<12:continue
                    fit,_,rank,sv=np.linalg.lstsq(design[train],np.log(v[train]),rcond=None)
                    if rank<6 or sv[-1]<1e-3*sv[0]:continue
                    stats.append(float(np.quantile(abs(design[test]@fit-np.log(v[test])),.95)))
            sectors.append(max(stats) if len(stats)==6 else None)
        accepted=np.array([r is not None and r<=MAX_ABS_LOG_P95 for r in sectors],float)
        along=angle/step; left=np.floor(along).astype(int)%12; ratio=along-np.floor(along)
        gate=(1-ratio)*accepted[left]+ratio*accepted[(left+1)%12]
        sub=allowed[y,x]; sub[own]=gate[own]
        rows.append(dict(sites=int(own.sum()),state='sector',sectors=sectors,sector_pass=int(accepted.sum())))
    return allowed,rows


def predict(d):
    b,before,v,c,k,w,core=(d[n] for n in ('base','before','valid','cfa','y_coeff','weight','core'))
    allowed,rows=support(d['mosaic'],v,c)
    _, fill,info,_=implement_local_fill(b,before,v,c,k,preserve_mask=core)
    m=info['affected'] & (w>0) & ~core & (b>=0).all(-1)
    prior=b.astype(float).copy()
    f=fill[m]*np.maximum(1.,before[...,1][m]/fill[...,1][m])[:,None]
    prior[m]+=w[m,None]*(f-prior[m])
    return np.where(m,allowed,0.),prior,rows


def main():
    report={}
    for name in ('sun','flower_petals','flower_leaf','sky','room'):
        p=O.parent/'raw-council-20261121'/'replay'/name
        with np.load(p/'inputs.npz') as z:d=dict(z)
        with np.load(p/'result.npz') as z:old=z['ratio']
        gate,prior,rows=predict(d); mask=gate>0; out=old.copy(); out[mask]=old[mask]+gate[mask,None]*(prior[mask]-old[mask])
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
    (O/'structure-sector-real.json').write_text(json.dumps(dict(cases=report, code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
