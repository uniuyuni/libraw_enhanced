import sys,json
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave');I=Path('/Users/uniuyuni/Prototype/raw-council-20261121');F=Path('/Users/uniuyuni/Prototype/raw-council-20261123');P=Path('/Users/uniuyuni/Prototype/raw-ratio-propagation-20261117');O=Path(sys.argv[1]);O.mkdir(parents=True,exist_ok=True)
report={'method':'7x7 per CFA colour/class same-sample residual means, strict Pareto improvement in at least one available clipped class, no deterioration of any available valid or clipped class beyond roundoff. Require at least one valid and clipped class, restricted to common support. Same observations used for candidate fitting; diagnostic only, not holdout or probability.','cases':{}}
for name in ('warm_to_neutral','true_magenta','sun','flower_leaf'):
 path=I/(name+'-colour-pair-inputs.npz') if name in ('warm_to_neutral','true_magenta') else I/'replay'/name/'inputs.npz'
 with np.load(path) as f:z={k:f[k].copy() for k in f.files}
 with np.load(F/(name+'.npz')) as f:d={k:f[k].copy() for k in f.files}
 base=z['base'];valid=z['valid'];cfa=z['cfa'];obs=z['mosaic']*z['wb'][cfa];common=d['common'];a=d['hull_direct'];b=d['evidence_linear'];pa=np.take_along_axis(a,cfa[...,None],-1)[...,0];pb=np.take_along_axis(b,cfa[...,None],-1)[...,0];good=np.ones(common.shape,bool);strict=np.zeros(common.shape,bool);hasv=np.zeros(common.shape,bool);hasc=np.zeros(common.shape,bool);count=lambda x:uniform_filter(x.astype(float),size=7,mode='constant')*49
 for k in range(3):
  for label,mask in [('valid',valid&(cfa==k)),('clipped',~valid&(cfa==k))]:
   n=count(mask);present=n>0.5;ra=abs(pa-obs) if label=='valid' else np.maximum(obs-pa,0);rb=abs(pb-obs) if label=='valid' else np.maximum(obs-pb,0);ma=np.divide(count(np.where(mask,ra,0)),n,out=np.zeros_like(n),where=present);mb=np.divide(count(np.where(mask,rb,0)),n,out=np.zeros_like(n),where=present);tol=32*np.finfo(float).eps*np.maximum(1,np.maximum(abs(ma),abs(mb)));good &= ~present|(ma<=mb+tol)
   if label=='clipped':hasc |= present;strict |= present&(ma<mb-tol)
   else:hasv |= present
 select=common&good&strict&hasv&hasc;out=b.copy();out[select]=a[select];assert np.isfinite(out).all() and np.array_equal(out[z['core']],base[z['core']]) and np.array_equal(out[z['weight']==0],base[z['weight']==0]);truth=None
 if name in ('warm_to_neutral','true_magenta'):
  with np.load(R/'tests/results/no-rb-synthetic'/(name+'.npz')) as f:truth=f['truth'].copy()
 elif name=='sun':
  with np.load(P/'quality-targets/approved-sun-linear.npz') as f:truth=f['colour-y'].copy()
 score=d['score'];coef=z['y_coeff'];metrics={}
 for key,im in [('hull_direct',a),('current',b),('selected',out)]:
  y=im@coef;entry={'peak_fixed':float(im[score].max()) if score.any() else None,'peak_image':float(im.max()),'negative_count':int((im<0).sum())}
  if truth is not None:
   ty=truth@coef;pos=score&(y>0)&(ty>0);entry.update(RGB_MAE=float(abs(im[score]-truth[score]).mean()),Y_MAE=float(abs(y[score]-ty[score]).mean()),q_MAE=float(abs(im[pos]/y[pos,None]-truth[pos]/ty[pos,None]).mean()))
  metrics[key]=entry
 report['cases'][name]={'selected':int(select.sum()),'common':int(common.sum()),'rate_common':float(select.sum()/common.sum()) if common.any() else None,'selected_fixed':int((select&score).sum()),'fixed':int(score.sum()),'rate_fixed':float((select&score).sum()/score.sum()) if score.any() else None,'core_and_outside_preserved':True,'metrics':metrics}
 print(name,select.sum(),int(common.sum()),flush=True)
(O/'results.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False))
