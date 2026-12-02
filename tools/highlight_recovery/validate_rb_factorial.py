"""Check decomposition identities and characterize the held-core seam."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import json,sys
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
ROOT=_paths.SHADEWAVE;sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]
from evaluate_rb_factorial import factor,OUT,Y
from evaluate_local_fill_gallery import sha
# Signed RGB and HDR valid, nonpositive Y must fall back to B.
B=np.array([[[2.,.5,-.1],[.4,.6,.8],[.3,.3,.3]]]);N=np.array([[[1.5,.8,-.2],[-1.,-.5,-.4],[.3,.3,.3]]]);core=np.array([[False,False,True]])
p,h,good,support=factor(B,N,Y,core);assert good.tolist()==[[True,False,True]];assert p['Y'][0,0,2]<0 and p['Y'][0,0,0]>1;assert np.array_equal(p['N'][~good],B[~good]);assert all(np.array_equal(v[core],B[core]) for v in h.values());assert not support[0,2]
result={}
for case in ('sun','petals','leaves','warm_to_neutral','true_magenta','colour_boundary','no_op'):
 pth=OUT/case/'linear.npz'
 with np.load(pth) as z:
  coeff=Y@z['transform'];core=z['core'];ring=binary_dilation(core)&~core;summary={}
  # Across each immediate core/noncore edge, measure jump relative to B, including signed difference.
  for name in ('B','Y','colour','N'):
   image=z['held_'+name];base=z['held_B']; y=image@coeff;by=base@coeff;changes=[];rgb=[]
   for axis in (0,1):
    edge=np.diff(core.astype(np.int8),axis=axis)!=0
    changes.extend((np.diff(y,axis=axis)-np.diff(by,axis=axis))[edge].tolist())
    rgb.extend(np.max(abs(np.diff(image,axis=axis)-np.diff(base,axis=axis)),axis=-1)[edge].tolist())
   summary[name]={'core_edge_count':len(changes),'Y_step_delta_abs_p95':float(np.percentile(abs(np.array(changes)),95)) if changes else None,'Y_step_delta_abs_max':float(np.max(abs(np.array(changes)))) if changes else None,'rgb_step_delta_abs_p95':float(np.percentile(rgb,95)) if rgb else None,'rgb_step_delta_abs_max':float(max(rgb)) if rgb else None}
   assert np.array_equal(image[core],base[core]);assert np.array_equal(image[~z['support']],base[~z['support']]);assert np.isfinite(image).all()
  result[case]=summary
(OUT/'validation.json').write_text(json.dumps({'script_sha256':sha(Path(__file__)),'negative_rgb_hdr_and_bad_Y_fallback_passed':True,'core_and_outside_exact_all':True,'held_core_boundary_step_change':result},indent=2,allow_nan=False))
print('Synthetic signed RGB, HDR, bad-Y fallback, core/outside and all saved finite checks passed')
