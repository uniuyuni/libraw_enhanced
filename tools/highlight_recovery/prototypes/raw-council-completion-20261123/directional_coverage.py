"""Fixed signed coverage contrast, diagnostic only."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave'); O=Path(__file__).resolve().parent
P=O.parent/'raw-council-20261123'; sys.path.insert(0,str(R/'scripts'))
from local_highlight_fill import implement_local_fill
J=json.loads((P/'results.json').read_text()); results={}
for name,row in J['cases'].items():
    with np.load(row['input']) as f: d=dict(f)
    with np.load(P/(name+'.npz')) as f: z=dict(f)
    base, before, cfa, valid, w, core, coeff=(d[k] for k in ('base','before','cfa','valid','weight','core','y_coeff'))
    _, filled, maps, _ = implement_local_fill(base,before,valid,cfa,coeff,preserve_mask=core)
    m = maps['affected'] & (w>0) & ~core
    proposal = filled[m] * np.maximum(1.,before[...,1][m]/filled[...,1][m])[:,None]
    prior = base.astype(float).copy(); prior[m] += w[m,None]*(proposal-prior[m]);
    def count(a): return uniform_filter(a.astype(float), 7, mode='constant')
    c = []
    for k in (0,1,2):
        den=count(cfa==k); c.append(np.divide(count(valid&(cfa==k)),den,out=np.zeros_like(den),where=den>1e-9))
    contrast = np.clip(c[1]-np.maximum(c[0],c[2]),-1,1)
    # G dominant points toward the hull color. The opposite imbalance points toward structure-free fill.
    # Missing support leaves the shared fallback, and no thresholds are fitted to the targets.
    a=np.where(z['common'],np.maximum(contrast,0),0)
    b=np.where(m,np.maximum(-contrast,0),0)
    ref=z['evidence_linear'].astype(float)
    out=ref+a[...,None]*(z['hull_direct']-ref)+b[...,None]*(prior-ref)
    assert np.isfinite(out).all() and np.array_equal(out[core|(w==0)],base[core|(w==0)])
    assert (out[...,1][z['eligible']]>=before[...,1][z['eligible']].astype(float)-1e-10).all()
    s=z['score']; out_stats={'peak':float(out[s].max()),'hull_affected':int((s&(a>1e-12)).sum()),'prior_affected':int((s&(b>1e-12)).sum())}
    if name!='flower_leaf':
        path=R/('tests/results/local-highlight-fill-v2/linear.npz' if name=='sun' else 'tests/results/no-rb-synthetic/'+name+'.npz')
        with np.load(path) as f: t=f['colour-y' if name=='sun' else 'truth'][s]
        out_stats['RGB_MAE']=float(abs(out[s]-t).mean());u=out[s]
        out_stats['q_MAE']=float(abs(u/(u@coeff)[:,None]-t/(t@coeff)[:,None]).mean())
    results[name]=out_stats
(O/'directional-coverage.json').write_text(json.dumps(results,indent=2)+'\n'); print(results)
