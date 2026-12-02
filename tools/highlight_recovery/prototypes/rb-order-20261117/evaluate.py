import sys,json
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave');sys.path[:0]=[str(R),str(R/'scripts')]
from order import solve
from evaluate_highlight_masked_rgb import headroom_weight
from local_highlight_fill import derive_preserve_mask
from evaluate_sun_no_rb import perimeter
from evaluate_rb_factorial import Y
P=Path(__file__).parent; results={}; saved={}
for name in ('warm_to_neutral','true_magenta','colour_boundary','no_op','sun'):
 with np.load(R/'tests/results/rb-blend-support-v1'/name/'maps.npz') as z:ref=z['g_only'].copy();rb=z['rb_added'].copy()
 if name=='sun':
  with np.load(R/'tests/results/sun-neutralisation-ablation/linear.npz') as z:before=z['before'];final=z['legacy'];core=z['core'];w=z['weight'];valid=z['valid'];cfa=z['cfa'];transform=z['transform'];coeff=Y@transform
  with np.load('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz') as z:mosaic=z['mosaic'];wb=z['wb']
  truth=None
 else:
  with np.load(R/'tests/results/no-rb-synthetic'/f'{name}.npz') as z:before=z['before'];final=z['old'];valid=z['valid'];cfa=z['cfa'];mosaic=z['mosaic'];truth=z['truth']
  wb=np.ones(3);core=derive_preserve_mask(valid,cfa);w=headroom_weight(mosaic,cfa,~valid,wb);coeff=Y
 editable=(w>0)&~core; metrics={}
 for label,img in [('rb',rb),('final',final)]:
  out,info=solve(ref,img,editable,coeff); y0=img@coeff;y1=out@coeff; ok=(y0>0)&(y1>0)&np.isfinite(y0)&np.isfinite(y1);r=np.take_along_axis(out,cfa[...,None],-1)[...,0]-mosaic*wb[cfa];
  m={'solver':info,'finite':bool(np.isfinite(out).all()),'outside_changed':int((np.any(out!=img,axis=-1)&~editable).sum()),'core_changed':int((np.any(out!=img,axis=-1)&core).sum()),'max_q_delta':float(np.max(np.abs(out[ok]/y1[ok,None]-img[ok]/y0[ok,None]))) if ok.any() else None,'max_Y_delta':float(np.max(y1-y0)),'step_max_before':float(np.abs(np.diff(y0,axis=1)).max()),'step_max_after':float(np.abs(np.diff(y1,axis=1)).max()),'hf_mean_before':float(np.mean(np.abs(np.diff(y0,axis=1)))),'hf_mean_after':float(np.mean(np.abs(np.diff(y1,axis=1)))),'cfa_mae':{str(k):float(np.mean(abs(r[valid&(cfa==k)]))) if np.any(valid&(cfa==k)) else None for k in range(3)}}
  if truth is not None:
   ty=truth@coeff;eligible=binary_dilation(~valid,iterations=8)&(truth.min(-1)<1)&(ty>1e-8)&ok;m['q_mae']=float(np.mean(abs(out[eligible]/y1[eligible,None]-truth[eligible]/ty[eligible,None]))) if eligible.any() else None;m['Y_mae']=float(np.mean(abs(y1[eligible]-ty[eligible]))) if eligible.any() else None;m['before_q_mae']=float(np.mean(abs(img[eligible]/y0[eligible,None]-truth[eligible]/ty[eligible,None]))) if eligible.any() else None;m['before_Y_mae']=float(np.mean(abs(y0[eligible]-ty[eligible]))) if eligible.any() else None
  else:
   sect=perimeter({'before':img,'after':out},core,transform);val={}
   for key,rows in sect.items():
    depths=[]
    for bins in rows:
     for i in range(2,len(bins)-1):
      a,b,c=(bins[j]['y_median'] for j in (i-1,i,i+1))
      if None not in (a,b,c) and min(a,b,c)>0 and b<a and b<c:depths.append(float(np.log2(min(a,c)/b)))
    val[key]={'count':len(depths),'max_depth_ev':max(depths) if depths else None}
   m['valleys']=val
  metrics[label]=m;saved[name+'_'+label+'_before']=img;saved[name+'_'+label+'_after']=out
 print(name,[(k,x['solver']) for k,x in metrics.items()],flush=True);results[name]=metrics
np.savez_compressed(P/'arrays.npz',**saved);(P/'results.json').write_text(json.dumps(results,indent=2)+'\n')
