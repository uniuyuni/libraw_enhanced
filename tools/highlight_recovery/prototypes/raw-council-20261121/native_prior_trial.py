import sys,json,hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
O=Path(__file__).parent;R=Path('/Users/uniuyuni/PythonProjects/ShadeWave');P=Path('/Users/uniuyuni/Prototype/raw-ratio-propagation-20261117');sys.path[:0]=[str(O),str(R/'scripts')]
from local_fill_native_anchor import implement_local_fill_native
report={}
for name in ('sun','flower_petals','warm_to_neutral','true_magenta','colour_boundary','no_op'):
 with np.load(O/(name+'-colour-pair-inputs.npz')) as z:d={k:z[k] for k in z.files}
 with np.load(O/(name+'-colour-pair.npz')) as z:a={k:z[k] for k in z.files}
 coeff=d['y_coeff'];base=d['base'];m=a['eligible'];core=d['core'];weight=d['weight'];colour,filled,maps,info=implement_local_fill_native(base,d['before'],d['valid'],d['cfa'],coeff,preserve_mask=core);y=colour@coeff;assert np.all(y[m]>0);qp=colour[m]/y[m,None];g=a['coverageG'][m,None];q=g*a['q_raw'][m]+(1-g)*qp;assert np.all(q[:,1]>0) and np.allclose(q@coeff,1,atol=1e-12);lower=d['before'][...,1][m]/q[:,1];newy=np.maximum(a['Yprefloor_current'][m],np.nextafter(lower,np.inf));out=base.copy();out[m]=(q*newy[:,None]).astype(base.dtype);bad=m&(out[...,1]<d['before'][...,1]);out[bad,1]=d['before'][...,1][bad]
 assert np.isfinite(out).all() and np.array_equal(out[core],base[core]) and np.array_equal(out[weight==0],base[weight==0]);images={'current':a['current'],'native_prior':out};np.savez_compressed(O/(name+'-native-prior.npz'),**images,q_native=q,eligible=m);result={'anchors':info,'changed':int(np.any(out!=a['current'],axis=-1).sum()),'metrics':{}}
 roi=d.get('roi',np.ones(m.shape,bool));truth=None;mask=None
 if name=='sun':
  with np.load(P/'quality-targets/approved-sun-linear.npz') as z:truth=z['colour-y'];mask=z['affected']
 elif name!='flower_petals':
  with np.load(R/'tests/results/no-rb-synthetic'/(name+'.npz')) as z:truth=z['truth']
  mask=binary_dilation(~d['valid'],iterations=8)&(truth.min(-1)<1)&((truth@coeff)>1e-8)
 for key,im in images.items():
  iy=im@coeff;r=np.take_along_axis(im,d['cfa'][...,None],-1)[...,0]-d['mosaic']*d['wb'][d['cfa']];v={'CFA_MAE':[float(abs(r[roi&d['valid']&(d['cfa']==k)]).mean()) for k in range(3)]}
  if truth is not None:
   ty=truth@coeff;sel=mask&(iy>0)&(ty>0);v.update(RGB_MAE=float(abs(im[mask]-truth[mask]).mean()) if mask.any() else None,q_MAE=float(abs(im[sel]/iy[sel,None]-truth[sel]/ty[sel,None]).mean()) if sel.any() else None,Y_MAE=float(abs(iy[mask]-ty[mask]).mean()) if mask.any() else None)
  result['metrics'][key]=v
 report[name]=result
report['input_sha256']={str(O/(n+'-colour-pair-inputs.npz')):hashlib.sha256((O/(n+'-colour-pair-inputs.npz')).read_bytes()).hexdigest() for n in ('sun','flower_petals','warm_to_neutral','true_magenta','colour_boundary','no_op')}
report['output_sha256']={str(O/(n+'-native-prior.npz')):hashlib.sha256((O/(n+'-native-prior.npz')).read_bytes()).hexdigest() for n in ('sun','flower_petals','warm_to_neutral','true_magenta','colour_boundary','no_op')}
report['limitations']='Appearance outer anchors only: native before RGB is a model, not full measured RGB; core retains base. Prior colour only changes, old pre-floor Y and mixture weights fixed. Same known cases, no full-frame equivalence or physical truth for sun. Synthetic truth loaded for scoring only after outputs formed.';report['source_hashes']={f:hashlib.sha256((O/f).read_bytes()).hexdigest() for f in ('native_prior_trial.py','local_fill_native_anchor.py')};(O/'native-prior-score.json').write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps({n:v['metrics'] for n,v in report.items() if isinstance(v,dict) and 'metrics' in v},indent=2))
