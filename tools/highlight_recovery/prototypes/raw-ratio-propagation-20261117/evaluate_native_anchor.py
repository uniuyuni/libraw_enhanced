import sys,json
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
from ratio_native_anchor import propagate
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave');sys.path.insert(0,str(R/'scripts'))
from evaluate_highlight_masked_rgb import headroom_weight
from local_highlight_fill import derive_preserve_mask
from evaluate_rb_factorial import Y
sys.path.insert(0,'/Users/uniuyuni/Prototype/highlight-council-nonlocal-20261117/green-bound-field')
from bound import bound
from evaluate_loca_ratio_control import load
from evaluate_sun_no_rb import apply
from evaluate_highlight_masked_rgb import masked_recovery
from highlight_gate_trials import retain_green
from highlight_chroma_frame import refine_frame
lib=load(R/'tests/results/rb-blend-support-v1/bridge/no-rb.dylib')
P=Path(__file__).parent/'native-anchor-v1';P.mkdir(exist_ok=True); results={};arr={}
for name in ('warm_to_neutral','true_magenta','colour_boundary','no_op'):
 with np.load(R/'tests/results/no-rb-synthetic'/f'{name}.npz') as z:d={k:z[k].copy() for k in z.files}
 b=d['before'];base=d['old'];m=d['mosaic'];c=d['cfa'];v=d['valid'];truth=d['truth'];wb=np.ones(3);core=derive_preserve_mask(v,c);w=headroom_weight(m,c,~v,wb)
 stage=apply(lib,b,.5,3);masked=masked_recovery(b,stage,w);source,_=retain_green(b,stage,masked,w);refined,_=refine_frame(source,w,np.eye(3),prior_weakening=0);assert np.array_equal(base,refined); bounded,bs=bound(source,refined,b,(w>0)&~core)
 out,meta,support=propagate(m,c,v,wb,b,source,w,core);ty=truth@Y; mask=binary_dilation(~v,iterations=8)&(truth.min(-1)<1)&(ty>1e-8)
 for im in (base,out):mask &= np.isfinite(im).all(-1)&((im@Y)>1e-8)
 met={}
 for label,im in [('base',base),('bounded_base',bounded),('ratio',out)]:
  y=im@Y;r=np.take_along_axis(im,c[...,None],-1)[...,0]-m;met[label]={'direction_mae':float(np.mean(abs(im[mask]/y[mask,None]-truth[mask]/ty[mask,None]))) if mask.any() else None,'Y_mae':float(np.mean(abs(y[mask]-ty[mask]))) if mask.any() else None,'G_mae':float(np.mean(abs(im[...,1][mask]-truth[...,1][mask]))) if mask.any() else None,'g_below_before':int((im[...,1]<b[...,1]).sum()),'peak':float(im.max()),'finite':bool(np.isfinite(im).all()),'cfa_mae':{str(k):float(np.mean(abs(r[v&(c==k)]))) if np.any(v&(c==k)) else None for k in range(3)},'Y_step_max':float(np.abs(np.diff(y,axis=1)).max())}
 results[name]={'meta':meta,'bound':bs,'eligible':int(mask.sum()),'metrics':met,'core_changed':int((np.any(out!=base,axis=-1)&core).sum()),'outside_changed':int((np.any(out!=base,axis=-1)&(w<=0)).sum()),'negative_base_changed':int((np.any(out!=base,axis=-1)&(base<0).any(-1)&(w<=0)).sum()),'noop_exact':bool(np.array_equal(out,base)) if name=='no_op' else None};arr[name+'_base']=base;arr[name+'_ratio']=out;arr[name+'_support_G']=support[1]
 print(name,results[name],flush=True)
np.savez_compressed(P/'arrays.npz',**arr);(P/'results.json').write_text(json.dumps(results,indent=2)+'\n')
