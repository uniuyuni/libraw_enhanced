"""CFA-only local test for normal rolloff and unexplained tangential structure."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, maximum_filter

O=Path(__file__).resolve().parent
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave')
sys.path.insert(0,str(R/'scripts'))
from local_highlight_fill import implement_local_fill

RADIUS=8
SOFT_ERROR=.025
MIN_SIDE_SAMPLES=6
SIGMA=2.0


def fits(coord, tangential, value, use):
    """Normal quadratic, held-out on each opposite tangent half."""
    errors=[]
    for half in (tangential<0,tangential>0):
        train=use&half
        test=use&~half
        if train.sum()<MIN_SIDE_SAMPLES or test.sum()<MIN_SIDE_SAMPLES:
            return None
        x=coord[train]
        X=np.stack([np.ones_like(x),x,x*x],axis=1)
        coefficients,_,rank,sv=np.linalg.lstsq(X,value[train],rcond=None)
        if rank<3 or sv[-1]<sv[0]*.001:
            return None
        x=coord[test]
        delta=value[test]-(coefficients[0]+coefficients[1]*x+coefficients[2]*x*x)
        errors.append(float(np.quantile(abs(delta),.95)))
    return max(errors)


def support(mosaic,valid,cfa):
    h,w=valid.shape
    expanded=maximum_filter(~valid,size=7,mode='constant')>0
    fields=[]; applicable=[]; rows=[]
    yy,xx=np.mgrid[-RADIUS:RADIUS+1,-RADIUS:RADIUS+1]
    disk=(xx*xx+yy*yy)<=RADIUS**2
    obs=valid&(mosaic>0)&np.isfinite(mosaic)
    logv=np.zeros(valid.shape,dtype=float)
    np.log(mosaic,out=logv,where=obs)
    for k in range(3):
        sites=cfa==k
        clipped=sites&~valid
        if not clipped.any():continue
        density=gaussian_filter(sites.astype(float),SIGMA,mode='constant')
        saturation=gaussian_filter(clipped.astype(float),SIGMA,mode='constant')/np.maximum(density,1e-12)
        # A dense boundary comes from CFA-normalized occupancy, not interpolated RGB.
        interior=saturation>=.5
        signed=distance_transform_edt(~interior)-distance_transform_edt(interior)
        smoothed=gaussian_filter(signed,1.0,mode='nearest')
        gy,gx=np.gradient(smoothed)
        near=expanded&(maximum_filter(clipped,size=7,mode='constant')>0)
        evaluate=near&(abs(signed)<=4)&interior.any()
        evaluate[:RADIUS]=False; evaluate[-RADIUS:]=False; evaluate[:,:RADIUS]=False; evaluate[:,-RADIUS:]=False
        field=np.full(valid.shape,np.nan)
        for y,x in np.argwhere(evaluate):
            normal=np.hypot(gx[y,x],gy[y,x])
            if normal<1e-8:continue
            t=(gx[y,x]*yy-gy[y,x]*xx)/normal
            sl=np.s_[y-RADIUS:y+RADIUS+1,x-RADIUS:x+RADIUS+1]
            use=(obs&sites)[sl]&disk&(abs(t)>=1)
            if not use.any():continue
            # Using the signed distance lets the local predictor follow a curved boundary.
            coordinate=(smoothed[sl]-smoothed[y,x])/RADIUS
            score=fits(coordinate,t,logv[sl],use)
            if score is not None:
                field[y,x]=score
        measured=np.isfinite(field)
        rows.append(dict(color=k, near=int(near.sum()), tested=int(evaluate.sum()), fitted=int(measured.sum()),
                         below_threshold=int((measured&(field<SOFT_ERROR)).sum()),
                         score_quantiles=np.quantile(field[measured],[.1,.5,.9]).tolist() if measured.any() else []))
        fields.append(field)
        applicable.append(near)
    gate=np.zeros(valid.shape,float)
    pooled=np.full(valid.shape,np.nan)
    if fields:
        evidence=np.stack(fields); relevant=np.stack(applicable); supported=np.isfinite(evidence)
        # Each color with a nearby clipped sample must itself have measured support.
        good=relevant.any(0)&np.all(~relevant|supported,axis=0)
        worst=np.max(np.where(supported&relevant,evidence,-np.inf),axis=0)
        pooled[good]=worst[good]
        gate[good]=np.clip(1-worst[good]/SOFT_ERROR,0,1)
    return gate,pooled,rows


def main():
    results={}
    for name in ('sun','flower_petals','flower_leaf','sky','room'):
        p=O.parent/'raw-council-20261121'/'replay'/name
        with np.load(p/'inputs.npz') as z:d=dict(z)
        with np.load(p/'result.npz') as z:old=z['ratio']
        b,before,v,c,k,w,core=(d[n] for n in ('base','before','valid','cfa','y_coeff','weight','core'))
        gate,pooled,rows=support(d['mosaic'],v,c)
        _,fill,info,_=implement_local_fill(b,before,v,c,k,preserve_mask=core)
        editable=info['affected']&(w>0)&~core&(b>=0).all(-1)&(fill[...,1]>0)&(gate>0)
        scaled=fill[editable]*np.maximum(1.,before[...,1][editable]/fill[...,1][editable])[:,None]
        prior=b[editable].astype(float)+w[editable,None]*(scaled-b[editable])
        out=old.copy()
        out[editable]=old[editable]+gate[editable,None]*(prior-old[editable])
        keep=(w==0)|core
        assert np.isfinite(out).all() and np.array_equal(out[keep],b[keep])
        roi=d['roi']&(w>0)&~core
        result=dict(edited_full_patch=int(editable.sum()),scored=int((roi&np.isfinite(pooled)).sum()), edited=int((roi&editable).sum()), active=int(roi.sum()),
                    channels=rows, peak=[float(self[roi].max()) for self in (old,out)])
        if name=='sun':
            with np.load(R/'tests/results/local-highlight-fill-v2/linear.npz') as z:t=z['colour-y'];m=z['affected']
            result['RGB_MAE']=[float(abs(self[m]-t[m]).mean()) for self in (old,out)]
        results[name]=result
        print(name,result,flush=True)
    (O/'contour-smooth-real.json').write_text(json.dumps(dict(cases=results,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
