"""Single counterfactual adding appearance where each CFA color loses observations."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import correlate, uniform_filter
O=Path(__file__).resolve().parent
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave')
P=O.parent/'raw-council-20261123'
sys.path.insert(0,str(R/'scripts'))
from local_highlight_fill import implement_local_fill


def construct(d, hull, fusion, shared):
    base, before, cfa, valid, w, core, coeff=(d[k] for k in ('base','before','cfa','valid','weight','core','y_coeff'))
    _, filled, maps, _ = implement_local_fill(base,before,valid,cfa,coeff,preserve_mask=core)
    active = maps['affected'] & (w>0) & ~core
    prior = base.astype(float).copy()
    proposal = filled[active] * np.maximum(1.,before[...,1][active]/filled[...,1][active])[:,None]
    prior[active] += w[active,None]*(proposal-prior[active]);
    def count(x): return uniform_filter(x.astype(float),7,mode='constant')
    coverage=[]
    for k in range(3):
        den = count(cfa==k)
        coverage.append(np.divide(count(valid&(cfa==k)),den,out=np.zeros_like(den),where=den>1e-10))
    contrast=np.clip(coverage[1]-np.maximum(coverage[0],coverage[2]),-1,1)
    a=np.where(shared,np.maximum(contrast,0),0)
    b=np.where(active,np.maximum(-contrast,0),0)
    fusion=fusion.astype(float)
    old=fusion+a[...,None]*(hull-fusion)+b[...,None]*(prior-fusion)
    # Shared loss of observation increases the weight of appearance in all colors.
    lack=1-np.maximum.reduce(coverage)
    more=np.where(active,np.maximum(lack,0),0)
    boosted=old+more[...,None]*(prior-old)
    keep=(w==0)|core
    assert np.isfinite(boosted).all() and np.array_equal(boosted[keep],base[keep])
    assert np.all(boosted[...,1][active]>=before[...,1][active].astype(float)-1e-10)
    return dict(coverage=old, shared_loss=boosted, fusion=fusion, base=base),more>1e-12


def score(images, mask, coeff, truth):
    scores={}
    for label, im in images.items():
        v=im[mask].astype(float); entry={'peak':float(v.max())}
        if truth is not None:
            t=truth[mask]; vy=v@coeff; ty=t@coeff
            assert (vy>0).all() and (ty>0).all()
            entry.update(rgb_MAE=float(abs(v-t).mean()), q_MAE=float(abs(v/vy[:,None]-t/ty[:,None]).mean()))
        scores[label]=entry
    return scores


def run():
    results={}
    for name,row in json.loads((P/'results.json').read_text())['cases'].items():
        with np.load(row['input']) as f: d=dict(f)
        with np.load(P/(name+'.npz')) as f: z=dict(f)
        images,protected=construct(d,z['hull_direct'],z['evidence_linear'],z['common'])
        truth=None
        if name!='flower_leaf':
            path=R/('tests/results/local-highlight-fill-v2/linear.npz' if name=='sun' else 'tests/results/no-rb-synthetic/'+name+'.npz')
            with np.load(path) as f: truth=f['colour-y' if name=='sun' else 'truth']
        count=int((protected&z['score']).sum()); scores=score(images,z['score'],d['y_coeff'],truth)
        results[name]=dict(protected=count,evaluated=int(z['score'].sum()),scores=scores)
    (O/'shared-loss.json').write_text(json.dumps({'cases':results,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2)+'\n')
    print(json.dumps(results))

if __name__=='__main__': run()
