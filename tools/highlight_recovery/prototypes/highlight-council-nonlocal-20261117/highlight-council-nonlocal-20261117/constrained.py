import hashlib, json
from pathlib import Path
import numpy as np
import run
P=Path(__file__).resolve().parent

def search(obs,mask,donors):
    a=donors[:,mask]; b=obs[mask]; ls=(a@b)/(a*a).sum(axis=1)
    lo=np.max(1/donors[:,~mask],axis=1); s=np.maximum(ls,lo)
    mse=((a*s[:,None]-b)**2).mean(axis=1); old=((a*ls[:,None]-b)**2).mean(axis=1)
    idx=np.argsort(mse,kind='stable')[:3]
    return idx,ls[idx],s[idx],old[idx],mse[idx],donors[idx]*s[idx,None,None]

def main():
    src=json.loads((P/'ledger.json').read_text()); old=np.load(P/'results.npz'); out=[]; arrays={}
    for roi in ('petals','leaves'):
        with np.load(run.ROOT/roi/'linear.npz') as z: m=z['mosaic'].astype(float); c=z['cfa']; v=z['valid']
        coords=[(y,x) for y in range(0,m.shape[0]-11,12) for x in range(0,m.shape[1]-11,12) if v[y:y+12,x:x+12].all() and np.all(m[y:y+12,x:x+12]>0)]
        patches=np.array([m[y:y+12,x:x+12] for y,x in coords]); tiles=[t for t in src['tiles'] if t['roi']==roi]
        for i,t in enumerate(tiles):
            y,x=t['target']; key=f'{roi}_{i}'; cf=old[key+'_cfa']; mask=old[key+'_observed_mask']; obs=old[key+'_observed']; truth=old[key+'_truth']; missing=~mask
            ids=[j for j,(dy,dx) in enumerate(coords) if (abs(dy-y)>=24 or abs(dx-x)>=24) and np.array_equal(c[dy:dy+12,dx:dx+12],cf)]
            assert len(ids)==t['candidate_count']; ds=patches[ids]
            idx,ls,s,orig,fit,pred=search(obs,mask,ds); changed=obs.copy(); changed[missing]=-10000
            assert all(np.array_equal(a,b) for a,b in zip((idx,ls,s,orig,fit,pred),search(changed,mask,ds)))
            base=run.predict(obs,mask,ds); changed_base=run.predict(changed,mask,ds)
            assert all(np.array_equal(a,b) for a,b in zip(base,changed_base))
            met=run.metrics(pred[0],truth,missing); met['below_one_beyond_1e-12']=int((pred[0][missing]<1-1e-12).sum())
            out.append({'roi':roi,'target':t['target'],'candidate_count':len(ids),'constrained':met,'unconstrained':t['donor'],'clipped':t['clipped'],'plane':t['plane'],'ranked':[{'coord':list(coords[ids[j]]),'ls_scale':float(a),'scale':float(b),'ls_mse':float(d),'constrained_mse':float(e),'fit_degradation':float(e-d)} for j,a,b,d,e in zip(idx,ls,s,orig,fit)]})
            arrays[key+'_top_predictions']=pred
    np.savez_compressed(P/'constrained-results.npz',**arrays)
    (P/'constrained-ledger.json').write_text(json.dumps({'fixtures':{'original_and_constrained_masked_obs_invariance':True},'tiles':out},indent=2)+'\n')
if __name__=='__main__': main()
