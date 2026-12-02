import sys,json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter,binary_dilation
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave');O=Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123');P=Path('/Users/uniuyuni/Prototype/raw-ratio-propagation-20261117');C=Path('/Users/uniuyuni/Prototype/raw-council-20261121');sys.path.insert(0,str(R/'scripts'))
from local_highlight_fill import implement_local_fill

def derive(d,current):
 base,before,valid,cfa,w,core,coef=(d[k] for k in ('base','before','valid','cfa','weight','core','y_coeff'));edit=(w>0)&~core;obs=d['mosaic']*d['wb'][cfa];rest=current.copy();validsite=edit&valid&np.isfinite(obs)&(obs>=0)&(current>=0).all(-1);infeasible=validsite&(cfa==1)&(obs<before[...,1]);accept=validsite&~infeasible;yy,xx=np.where(accept);rest[yy,xx,cfa[accept]]=obs[accept];assert np.array_equal(rest[yy,xx,cfa[accept]],obs[accept]);assert np.array_equal(rest[~edit],base[~edit]);
 _,filled,maps,_=implement_local_fill(base,before,valid,cfa,coef,preserve_mask=core);active=maps['affected']&edit;prior=base.astype(float).copy();proposal=filled[active]*np.maximum(1.,before[...,1][active]/filled[...,1][active])[:,None];prior[active]+=w[active,None]*(proposal-prior[active]);ry=rest@coef;py=prior@coef;good=active&(rest>=0).all(-1)&(ry>0)&(py>0)&np.isfinite(ry)&np.isfinite(py);logratio=np.zeros(w.shape);logratio[good]=np.log(py[good]/ry[good]);den=gaussian_filter(good.astype(float),3,mode='constant');num=gaussian_filter(logratio,3,mode='constant');gain=np.ones(w.shape);mask=good&(den>1e-12);gain[mask]=np.exp(num[mask]/den[mask]);validgreen=mask&(rest[...,1]>0);gain[validgreen]=np.maximum(gain[validgreen],np.nextafter(before[...,1][validgreen]/rest[...,1][validgreen],np.inf));draw=rest.copy();draw[mask]=(rest[mask]*gain[mask,None]).astype(rest.dtype);roundbad=mask&(draw[...,1]<before[...,1]);draw[roundbad]=rest[roundbad];assert np.array_equal(draw[~edit],base[~edit]);assert np.array_equal(rest[rest<0],current[rest<0]);return rest,draw,accept,infeasible,mask,roundbad
results={}
for name in ('sun','flower_petals','magenta_warm_line_bayer_p0','magenta_warm_line_bayer_p1','magenta_warm_line_xtrans_p0','magenta_warm_line_xtrans_p1','warm_to_neutral','true_magenta'):
 synth=name in ('warm_to_neutral','true_magenta');real=name in ('sun','flower_petals');p=C/(name+'-colour-pair-inputs.npz') if synth else C/'replay'/name/'inputs.npz' if real else O/'holdout-padded'/(name+'-inputs.npz');d=dict(np.load(p));q=P.parent/'raw-council-20261123'/(name+'.npz') if synth else C/'replay'/name/'result.npz' if real else O/'holdout-padded'/(name+'-current.npz');z=dict(np.load(q));current=z['evidence_linear' if synth else 'ratio' if real else 'current'];rest,draw,accept,infeasible,mask,bad=derive(d,current);truth=None
 if name=='sun':
  with np.load(R/'tests/results/local-highlight-fill-v2/linear.npz') as f:truth=f['colour-y'].copy();score=f['affected'].copy()
 elif synth:
  with np.load(R/'tests/results/no-rb-synthetic'/(name+'.npz')) as f:truth=f['truth'].copy()
  score=binary_dilation(~d['valid'],iterations=8)&(truth.min(-1)<1)&((truth@d['y_coeff'])>1e-8)
 elif real:score=d['roi']&(d['weight']>0)&~d['core']
 else:
  with np.load(O/'holdout-padded'/(name+'-truth.npz')) as f:truth=f['truth'].copy();score=f['score'].copy()
 metrics={};obs=d['mosaic']*d['wb'][d['cfa']];coeff=d['y_coeff']
 for k,im in [('current',current),('restoration',rest),('rendered',draw)]:
  y=im@coeff;pred=np.take_along_axis(im,d['cfa'][...,None],-1)[...,0];m=d['valid']&score;v={'peak':float(im[score].max()),'negative_count':int((im<0).sum()),'valid_CFA_MAE':float(abs(pred[m]-obs[m]).mean()) if m.any() else None,'edit_CFA_MAE':float(abs(pred[accept]-obs[accept]).mean()) if accept.any() else None}
  if truth is not None:
   ty=truth@coeff;pos=score&(y>0)&(ty>0);v.update(RGB_MAE=float(abs(im[score]-truth[score]).mean()),Y_MAE=float(abs(y[score]-ty[score]).mean()),q_MAE=float(abs(im[pos]/y[pos,None]-truth[pos]/ty[pos,None]).mean()))
  metrics[k]=v
 results[name]={'fixed_CFA':int(accept.sum()),'infeasible_G':int(infeasible.sum()),'rendered':int(mask.sum()),'rounding_fallback':int(bad.sum()),'metrics':metrics};print(name,flush=True)
Path(sys.argv[1]).write_text(json.dumps({'method':'Restoration hard-overwrites editable, valid, nonnegative own CFA observations; infeasible G points retain current. Rendering: sigma 3 normalized Gaussian of log(priorY/restorationY), scalar RGB gain, G floor, with exact fallback for float rounding. No truth for candidate generation.','cases':results},indent=2,allow_nan=False)+'\n')
