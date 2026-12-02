import hashlib, json
from pathlib import Path
import numpy as np

ROOT=Path('/Users/uniuyuni/PythonProjects/ShadeWave/tests/results/no-rb-real-control')
OUT=Path(__file__).resolve().parent
N=12

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def predict(obs, mask, donors):
    # No truth argument: mask=True denotes observed, unsaturated entries.
    a=donors[:,mask].astype(np.float64); b=obs[mask].astype(np.float64)
    den=(a*a).sum(1); scale=(a@b)/den
    scores=((a*scale[:,None]-b)**2).mean(1)
    order=np.argsort(scores,kind='stable')[:3]
    return order,scale[order],scores[order],donors[order]*scale[order,None,None]

def plane(obs,mask,cfa):
    yy,xx=np.indices(obs.shape); X=np.stack([np.ones_like(xx),xx,yy],axis=-1)
    out=np.full(obs.shape,np.nan)
    for c in np.unique(cfa):
        m=mask&(cfa==c); A=X[m]; b=obs[m]
        if len(b)>=3 and np.linalg.matrix_rank(A)==3:
            out[cfa==c]=X[cfa==c]@np.linalg.lstsq(A,b,rcond=None)[0]
    return out

def metrics(pred,truth,missing):
    m=missing & np.isfinite(pred); d=pred[m]-truth[m]
    return {'coverage':float(m.sum()/missing.sum()),'mae':float(np.abs(d).mean()) if d.size else None,'rmse':float(np.sqrt(np.mean(d*d))) if d.size else None,'count':int(d.size),'below_one':int((pred[m]<1).sum())}

def fixtures():
    yy,xx=np.indices((12,12)); d=0.2+0.002*xx+0.003*yy; mask=xx<6; obs=2*d
    order,s,_,pred=predict(obs,mask,np.stack([d])); assert np.allclose(pred[0],obs)
    truth=obs.copy(); truth[~mask]=1000; a=predict(obs,mask,np.stack([d])); truth[~mask]=-500; b=predict(obs,mask,np.stack([d])); assert all(np.array_equal(x,y) for x,y in zip(a,b))
    c=(xx%3); g=c==1; d1=np.full((12,12),.3); d2=d1.copy(); d2[c!=1]=.7
    _,_,score,pred=predict(np.full((12,12),.6),g,np.stack([d1,d2])); assert np.allclose(score,0) and np.max(np.abs(pred[0]-pred[1]))>.1
    return {'known_scale_exact':True,'hidden_truth_invariance':True,'same_G_different_RB_equal_score_different_prediction':True}

def main():
    before={str(ROOT/r/'linear.npz'):sha(ROOT/r/'linear.npz') for r in ('petals','leaves')}
    ledger=[]; arrays={}; tests=fixtures()
    for roi in ('petals','leaves'):
        with np.load(ROOT/roi/'linear.npz') as z: m=z['mosaic'].astype(np.float64); c=z['cfa']; valid=z['valid']
        coords=[(y,x) for y in range(0,m.shape[0]-11,12) for x in range(0,m.shape[1]-11,12) if valid[y:y+12,x:x+12].all() and np.all(m[y:y+12,x:x+12]>0)]
        patches=np.array([m[y:y+12,x:x+12] for y,x in coords]); targets=[]
        for y,x in coords:
            tile=m[y:y+12,x:x+12]; cf=c[y:y+12,x:x+12]; mask=tile<.5
            if (~mask).any() and all(np.sum(mask&(cf==k))>=2 for k in np.unique(c)):
                targets.append((y,x))
                if len(targets)==8: break
        for i,(y,x) in enumerate(targets):
            tile=m[y:y+12,x:x+12]; cf=c[y:y+12,x:x+12]; truth=2*tile; mask=tile<.5; obs=np.minimum(truth,1); missing=~mask
            # Distance between half-open boxes along either axis >=12 pixels.
            ids=[j for j,(dy,dx) in enumerate(coords) if (abs(dy-y)>=24 or abs(dx-x)>=24) and np.array_equal(c[dy:dy+12,dx:dx+12],cf)]
            key=f'{roi}_{i}'; rec={'roi':roi,'target':[y,x],'candidate_count':len(ids),'missing_count':int(missing.sum())}
            if ids:
                order,scale,scores,pred=predict(obs,mask,patches[ids]); top=[ids[j] for j in order]
                chosen=pred[0]; width=pred.max(0)-pred.min(0)
                rec.update({'ranked':[{'coord':list(coords[j]),'scale':float(s),'mse':float(q)} for j,s,q in zip(top,scale,scores)],'donor':metrics(chosen,truth,missing),'width_mean':float(width[missing].mean()),'width_max':float(width[missing].max())})
            else:
                pred=np.empty((0,12,12)); width=np.full((12,12),np.nan); chosen=width.copy(); rec.update({'ranked':[],'donor':metrics(chosen,truth,missing),'width_mean':None,'width_max':None})
            base=np.ones((12,12)); pl=plane(obs,mask,cf)
            rec.update({'clipped':metrics(base,truth,missing),'plane':metrics(pl,truth,missing)})
            ledger.append(rec)
            arrays.update({key+'_truth':truth,key+'_observed':obs,key+'_observed_mask':mask,key+'_cfa':cf,key+'_top_predictions':pred,key+'_width':width,key+'_plane':pl})
    assert before=={p:sha(Path(p)) for p in before}
    np.savez_compressed(OUT/'results.npz',**arrays)
    (OUT/'ledger.json').write_text(json.dumps({'inputs_sha256':before,'fixtures':tests,'tiles':ledger},indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(ledger,ensure_ascii=False))
if __name__=='__main__': main()
