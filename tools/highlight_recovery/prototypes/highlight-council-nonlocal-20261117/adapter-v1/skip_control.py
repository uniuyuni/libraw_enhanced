import sys,json,hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave'); sys.path[:0]=[str(R),str(R/'scripts')]
from evaluate_loca_ratio_control import load
from evaluate_sun_no_rb import apply
from evaluate_highlight_masked_rgb import headroom_weight,masked_recovery
from highlight_gate_trials import retain_green
from highlight_chroma_frame import refine_frame
from evaluate_rb_factorial import Y
from local_highlight_fill import derive_preserve_mask
B=R/'tests/results/rb-blend-support-v1/bridge/no-rb.dylib'; S=Path('/Users/uniuyuni/Prototype/highlight-loca-factorial-real-20261115/skip_only.dylib'); libs={'legacy':load(B),'skip_only':load(S)}; out={}; hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [B,S]}
for name in ('warm_to_neutral','true_magenta','colour_boundary','no_op'):
 p=R/'tests/results/no-rb-synthetic'/f'{name}.npz';hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
 with np.load(p) as z:d={k:z[k].copy() for k in z.files}
 before=d['before'];v=d['valid'];c=d['cfa']; truth=d['truth']; weight=headroom_weight(d['mosaic'],c,~v,np.ones(3)); imgs={}
 for n,lib in libs.items():
  stage=apply(lib,before,.5,3); masked=masked_recovery(before,stage,weight); ret,_=retain_green(before,stage,masked,weight); final,_=refine_frame(ret,weight,np.eye(3),prior_weakening=0); imgs[n]=final
  if n=='legacy':assert np.array_equal(final,d['old'])
 ty=truth@Y; eligible=binary_dilation(~v,iterations=8)&(truth.min(-1)<1)&(ty>1e-8)
 for im in imgs.values():eligible &= np.isfinite(im).all(-1)&((im@Y)>1e-8)
 metrics={}
 for n,im in imgs.items():
  iy=im@Y; residual=np.take_along_axis(im,c[...,None],axis=-1)[...,0]-d['mosaic']; cf={}
  for k in range(3):
   r=residual[v&(c==k)];cf[str(k)]={'count':int(r.size),'mae':float(np.mean(abs(r))) if r.size else None,'max_abs':float(np.max(abs(r))) if r.size else None}
  metrics[n]={'direction_mae':float(np.mean(abs(im[eligible]/iy[eligible,None]-truth[eligible]/ty[eligible,None]))) if eligible.any() else None,'Y_mae':float(np.mean(abs(iy[eligible]-ty[eligible]))) if eligible.any() else None,'G_mae':float(np.mean(abs(im[...,1][eligible]-truth[...,1][eligible]))) if eligible.any() else None,'g_below_before':int((im[...,1]<before[...,1]).sum()),'peak':float(im.max()),'finite':bool(np.isfinite(im).all()),'cfa':cf}
 out[name]={'eligible':int(eligible.sum()),'changed_pixels':int(np.any(imgs['legacy']!=imgs['skip_only'],axis=-1).sum()),'metrics':metrics,'no_op_exact':bool(np.array_equal(before,imgs['skip_only'])) if name=='no_op' else None}
np.savez_compressed(Path(__file__).parent/'skip_inputs.npz')
(Path(__file__).parent/'skip-results.json').write_text(json.dumps({'cases':out,'input_sha256':hashes},indent=2)+'\n')
