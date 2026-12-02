import sys,json,hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave');sys.path[:0]=[str(R),str(R/'scripts')]
from bound import bound
from evaluate_loca_ratio_control import load
from evaluate_sun_no_rb import apply
from evaluate_highlight_masked_rgb import headroom_weight,masked_recovery
from highlight_gate_trials import retain_green
from highlight_chroma_frame import refine_frame
from evaluate_rb_factorial import Y
from local_highlight_fill import derive_preserve_mask
S=Path('/Users/uniuyuni/Prototype/highlight-loca-factorial-real-20261115/skip_only.dylib'); lib=load(S); results={}; arrays={}
for name in ('warm_to_neutral','true_magenta','colour_boundary','no_op'):
 with np.load(R/'tests/results/no-rb-synthetic'/f'{name}.npz') as z:d={k:z[k].copy() for k in z.files}
 before=d['before'];v=d['valid'];c=d['cfa']; truth=d['truth'];weight=headroom_weight(d['mosaic'],c,~v,np.ones(3));core=derive_preserve_mask(v,c); active=(weight>0)&~core
 stage=apply(lib,before,.5,3); masked=masked_recovery(before,stage,weight); source,_=retain_green(before,stage,masked,weight); refined,_=refine_frame(source,weight,np.eye(3),prior_weakening=0)
 invalid=active&(source[...,1]<before[...,1]); print(name,'source invalid',int(invalid.sum()),flush=True)
 if invalid.any(): results[name]={'source_below_before':int(invalid.sum()),'status':'source guarantee failed'};continue
 out,meta=bound(source,refined,before,active); ty=truth@Y;eligible=binary_dilation(~v,iterations=8)&(truth.min(-1)<1)&(ty>1e-8)
 for im in (refined,out):eligible &= np.isfinite(im).all(-1)&((im@Y)>1e-8)
 metrics={}
 for n,im in [('refined',refined),('bounded',out)]:
  iy=im@Y;res=np.take_along_axis(im,c[...,None],axis=-1)[...,0]-d['mosaic'];metrics[n]={'direction_mae':float(np.mean(abs(im[eligible]/iy[eligible,None]-truth[eligible]/ty[eligible,None]))) if eligible.any() else None,'Y_mae':float(np.mean(abs(iy[eligible]-ty[eligible]))) if eligible.any() else None,'G_mae':float(np.mean(abs(im[...,1][eligible]-truth[...,1][eligible]))) if eligible.any() else None,'g_below_before':int((im[...,1]<before[...,1]).sum()),'g_below_before_active':int(((im[...,1]<before[...,1])&active).sum()),'finite':bool(np.isfinite(im).all()),'peak':float(im.max()),'cfa_mae':{str(k):float(np.mean(abs(res[v&(c==k)]))) if np.any(v&(c==k)) else None for k in range(3)}}
 delta=np.abs((out@Y)-(refined@Y)); changes=np.any(out!=refined,axis=-1);q=(out@Y);dx=np.abs(np.diff(q,axis=1));
 results[name]={'status':'ok','active':int(active.sum()),'source_below_before':0,'meta':meta,'metrics':metrics,'eligible':int(eligible.sum()),'changed':int(changes.sum()),'changed_outside_active':int((changes&~active).sum()),'outside_active_source_differences':int((np.any(refined!=source,axis=-1)&~active).sum()),'max_Y_change':float(delta.max()),'Y_step_max_bounded':float(dx.max()),'Y_step_max_refined':float(np.abs(np.diff(refined@Y,axis=1)).max()),'change_bbox':([int(z.min()) for z in np.where(changes)]+[int(z.max()) for z in np.where(changes)]) if changes.any() else None,'core_change':int((changes&core).sum())};arrays.update({name+'_source':source,name+'_refined':refined,name+'_bounded':out,name+'_before':before,name+'_active':active,name+'_core':core,name+'_eligible':eligible})
np.savez_compressed(Path(__file__).parent/'arrays.npz',**arrays)
(Path(__file__).parent/'results.json').write_text(json.dumps(results,indent=2)+'\n')
