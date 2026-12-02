"""Directional CFA support diagnostic with separate G regressions per half-window."""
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
    # Every pair uses disjoint RAW observations. Nearness to base must agree on both sides.
    yy,xx=np.mgrid[-3:4,-3:4]
    sides=[xx<0,xx>0,yy<0,yy>0]
    raw=(d['mosaic']*d['wb'][cfa]).astype(float)
    usable = valid & (raw > 0) & np.isfinite(raw)
    logs = np.zeros_like(raw)
    np.log(raw, out=logs, where=usable)
    green = usable & (cfa==1)
    design = (np.ones_like(xx), xx/3, yy/3)
    brighter=np.zeros_like(raw,dtype=bool); contradicted=brighter.copy()
    any_pair=brighter.copy()
    # Four independent fits to measured G, with no interpolated G in the evidence.
    def tally(values, side, basis):
        return correlate(values, side*basis, mode='constant')
    models=[]
    field=green.astype(float)
    for side in sides:
        mats=np.empty(raw.shape+(3,3),dtype=float)
        rhs=np.empty(raw.shape+(3,),dtype=float)
        for i, xi in enumerate(design):
            rhs[...,i]=tally(np.where(green,logs,0.),side,xi)
            for j in range(i+1):
                mats[...,i,j]=mats[...,j,i]=tally(field,side,xi*design[j])
        eig=np.linalg.eigvalsh(mats)
        ok=(mats[...,0,0]>=4)&(eig[...,0]>eig[...,2]*1e-6)
        fit=np.zeros_like(rhs)
        fit[ok]=np.linalg.solve(mats[ok],rhs[ok,:,None])[...,0]
        # Interpolation guard: centroid inside the measured G coordinate bounds.
        bounds=[]
        for axis in (xx,yy):
            lo=np.full(raw.shape,4); hi=np.full(raw.shape,-4)
            for level in np.unique(axis[side]):
                seen=tally(field,side&(axis==level),design[0])>.5
                lo=np.where(seen,np.minimum(lo,level),lo)
                hi=np.where(seen,np.maximum(hi,level),hi)
            bounds.append((lo/3,hi/3))
        models.append((fit,ok,bounds))
    correction=np.zeros_like(old)
    for k in (0,2):
        use=usable & (cfa==k)
        positive_models=(base[...,1]>0)&(base[...,k]>0)&(old[...,1]>0)&(old[...,k]>0)
        base_ratio=np.zeros_like(raw); old_ratio=np.zeros_like(raw)
        base_ratio[positive_models]=np.log(base[...,k][positive_models].astype(float))-np.log(base[...,1][positive_models].astype(float))
        old_ratio[positive_models]=np.log(old[...,k][positive_models])-np.log(old[...,1][positive_models])
        estimates=[]; supports=[]; ratios=[]
        for side,(fit,ok,bounds) in zip(sides,models):
            n=tally(use.astype(float),side,design[0])
            denom=np.maximum(n,1)
            average=[tally(use.astype(float),side,xy)/denom for xy in design[1:]]
            mean=tally(np.where(use,logs,0.),side,design[0])/denom - (fit[...,0]+fit[...,1]*average[0]+fit[...,2]*average[1])
            contained=np.logical_and.reduce([(x>=lo-1e-10)&(x<=hi+1e-10) for x,(lo,hi) in zip(average,bounds)])
            ratios.append(mean)
            estimates.append(np.abs(mean-old_ratio)-np.abs(mean-base_ratio))
            supports.append((n>=2)&positive_models&ok&contained)
        low=np.full_like(raw,np.inf); high=np.full_like(raw,-np.inf)
        for l,r in ((0,1),(2,3)):
            pair=supports[l]&supports[r]; m1,m2=estimates[l],estimates[r]
            any_pair |= pair
            brighter |= pair & (m1>1e-10) & (m2>1e-10)
            contradicted |= pair & ((m1<-1e-10)|(m2<-1e-10))
            low[pair] = np.minimum(low[pair], np.minimum(ratios[l][pair],ratios[r][pair]))
            high[pair] = np.maximum(high[pair], np.maximum(ratios[l][pair],ratios[r][pair]))
        known = np.isfinite(low) & np.isfinite(high)
        correction[...,k][known] = np.clip(old_ratio[known],low[known],high[known])-old_ratio[known]
    correct = (w>0)&~core&(b>1e-12)&(old>0).all(-1)&np.any(abs(correction)>1e-10,axis=-1)
    adjusted=old.copy()
    rgb=old[correct]*np.exp(w[correct,None]*correction[correct])
    new_y=rgb@coeff
    ok=np.isfinite(rgb).all(-1)&(new_y>0)&((old[correct]@coeff)>0)
    rgb=rgb[ok]; idx=np.flatnonzero(correct)[ok]
    flat_old=old.reshape(-1,3); flat_g=before[...,1].ravel()[idx]
    old_pixels=flat_old[idx]
    same_y=rgb*((old_pixels@coeff)/new_y[ok])[:,None]
    delta=same_y-old_pixels
    # Restrict the constant-Y color step to the feasible segment for the G floor.
    step=np.ones(idx.size)
    falling=delta[:,1]<0
    step[falling]=np.clip((old_pixels[falling,1]-flat_g[falling])/(-delta[falling,1]),0,1)
    adjusted.reshape(-1,3)[idx]=old_pixels+step[:,None]*delta
    np.testing.assert_allclose(adjusted.reshape(-1,3)[idx]@coeff,old_pixels@coeff,atol=1e-12,rtol=1e-12)
    assert np.isfinite(adjusted).all()
    assert (adjusted.reshape(-1,3)[idx,1]>=flat_g.astype(float)-1e-12).all()
    assert np.array_equal(adjusted[core|(w==0)],base[core|(w==0)])
    protect=brighter & ~contradicted & (w>0) & ~core & (b>1e-12)
    # Keep the coverage branch structure; replace the supported branch with its original source.
    out=old.copy(); out[protect]=base[protect]
    fixed=(w==0)|core
    assert np.isfinite(out).all() and np.array_equal(out[fixed],base[fixed])
    assert (out[...,1][protect] >= before[...,1][protect]).all()
    return dict(coverage=old, paired=out, supported_ratio=adjusted, fusion=fusion, base=base),protect,any_pair & (b>1e-12)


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
        images,protected,support=construct(d,z['hull_direct'],z['evidence_linear'],z['common'])
        truth=None
        if name!='flower_leaf':
            path=R/('tests/results/local-highlight-fill-v2/linear.npz' if name=='sun' else 'tests/results/no-rb-synthetic/'+name+'.npz')
            with np.load(path) as f: truth=f['colour-y' if name=='sun' else 'truth']
        count=int((protected&z['score']).sum()); scores=score(images,z['score'],d['y_coeff'],truth)
        results[name]=dict(protected=count,supported=int((support&z['score']).sum()),evaluated=int(z['score'].sum()),scores=scores)
    (O/'feasible-ratio.json').write_text(json.dumps({'cases':results,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2)+'\n')
    print(json.dumps(results))

if __name__=='__main__': run()
