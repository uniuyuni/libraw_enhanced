"""Measure how far independent regeneration of the appearance prior can go."""
from pathlib import Path
import json, sys
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter
R = Path('/Users/uniuyuni/PythonProjects/ShadeWave')
O = Path(__file__).resolve().parent
P = O.parent / 'raw-council-20261121' / 'replay'
sys.path.insert(0,str(R/'scripts'))
from local_highlight_fill import implement_local_fill

results = {}
for name in ('sun','flower_petals','flower_leaf','sky','room'):
    with np.load(P/name/'inputs.npz') as z:
        d = dict(z)
    with np.load(P/name/'result.npz') as z:
        curr = z['ratio']
    b, before, valid, cfa, coef, core, weight, roi = (d[k] for k in ('base','before','valid','cfa','y_coeff','core','weight','roi'))
    _, filled, maps, _ = implement_local_fill(b,before,valid,cfa,coef,preserve_mask=core)
    m = maps['affected'] & (weight>0) & ~core
    # Keep the existing G floor with a color-preserving scalar on the proposal.
    proposal = filled[m] * np.maximum(1.,before[...,1][m]/filled[...,1][m])[:,None]
    out = b.astype(float).copy()
    out[m] += weight[m,None]*(proposal-out[m])
    assert np.isfinite(out).all() and np.array_equal(out[~m], b[~m])
    assert (out[...,1][m] >= before[...,1][m].astype(float)-1e-12).all()
    area = roi & (weight>0) & ~core
    score = {}
    for label, a in [('base',b),('fusion',curr),('prior',out)]:
        lum = a @ coef
        hf = lum-gaussian_filter(lum,1)
        score[label] = {'HF_RMS':float(np.sqrt(np.mean(hf[area]**2))), 'peak':float(a[area].max())}
    if name=='sun':
        with np.load(R/'tests/results/local-highlight-fill-v2/linear.npz') as z:
            target = z['colour-y']; fixed = z['affected']
        for label, a in [('base',b),('fusion',curr),('prior',out),('prior_no_projection',filled)]:
            score.setdefault(label,{})['target_rgb_mae'] = float(abs(a[fixed]-target[fixed]).mean())
    results[name]=dict(changed=int((m&roi).sum()), active=int(area.sum()), scores=score)
S = O.parent/'raw-council-20261121'
for name in ('warm_to_neutral','true_magenta','colour_boundary','no_op'):
    with np.load(S/(name+'-colour-pair-inputs.npz')) as z:
        d = dict(z)
    b, before, valid, cfa, coef, core, weight = (d[k] for k in ('base','before','valid','cfa','y_coeff','core','weight'))
    _, filled, maps, _ = implement_local_fill(b,before,valid,cfa,coef,preserve_mask=core)
    m = maps['affected'] & (weight>0) & ~core
    proposal = filled[m] * np.maximum(1.,before[...,1][m]/filled[...,1][m])[:,None]
    out = b.astype(float).copy()
    out[m] += weight[m,None]*(proposal-out[m])
    assert np.isfinite(out).all() and np.array_equal(out[~m], b[~m])
    assert (out[...,1][m]>=before[...,1][m].astype(float)-1e-12).all()
    with np.load(R/'tests/results/no-rb-synthetic'/(name+'.npz')) as z:
        truth = z['truth']
    with np.load(S/(name+'-colour-pair.npz')) as z:
        curr = z['current']
    ty = truth@coef
    fixed = binary_dilation(~valid, iterations=8) & (truth.min(-1)<1) & (ty>1e-8)
    score = {}
    for label, a in [('base',b),('fusion',curr),('prior',out)]:
        y = a@coef
        assert (y[fixed]>1e-8).all()
        score[label] = (dict(RGB_MAE=float(abs(a[fixed]-truth[fixed]).mean()),
            q_MAE=float(abs(a[fixed]/y[fixed,None]-truth[fixed]/ty[fixed,None]).mean())) if fixed.any() else None)
    results[name] = dict(changed=int(np.any(out!=b,axis=-1).sum()), evaluated=int(fixed.sum()),scores=score)
    if name == 'no_op':
        assert np.array_equal(out,b)
(O/'projected-appearance.json').write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps(results))
