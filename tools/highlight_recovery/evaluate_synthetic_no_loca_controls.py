"""Synthetic-only phase controls: no LoCA, identical saved postprocessing."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import ctypes,json,sys
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
from PIL import Image,ImageDraw
ROOT=_paths.SHADEWAVE;sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]
from evaluate_local_fill_gallery import sha
from evaluate_sun_no_rb import apply
from evaluate_highlight_masked_rgb import headroom_weight,masked_recovery
from highlight_gate_trials import retain_green
from highlight_chroma_frame import refine_frame
from evaluate_luminance_detail import encode
from local_highlight_fill import derive_preserve_mask
from evaluate_rb_factorial import Y
S=ROOT/'tests/results/no-rb-synthetic';A=ROOT/'tests/results/rb-blend-support-v1';OUT=ROOT/'tests/results/rb-boundary-causes-v1/synthetic-no-loca-controls';LIB=A/'bridge/no-rb.dylib'
def main():
 OUT.mkdir(parents=True,exist_ok=True);dll=ctypes.CDLL(str(LIB));a=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS');dll.ablation.argtypes=[a,ctypes.c_int,ctypes.c_int,ctypes.c_float,ctypes.c_int];dll.ablation.restype=ctypes.c_int
 cases=('warm_to_neutral','true_magenta','colour_boundary','no_op');paths=[LIB,A/'bridge/ablation.cpp']+[S/f'{n}.npz' for n in cases];hashes={str(p):sha(p) for p in paths};report={}
 for name in cases:
  with np.load(S/f'{name}.npz') as z:d={k:z[k].copy() for k in z.files}
  before=d['before'];valid=d['valid'];cfa=d['cfa'];truth=d['truth'];weight=headroom_weight(d['mosaic'],cfa,~valid,np.ones(3));core=derive_preserve_mask(valid,cfa)
  images={'before':before,'B':d['old'],'N':d['new']}; stages={}
  for label,phase in [('g_no_loca',1),('rb_no_loca',2)]:
   x=apply(dll,before,.5,phase);masked=masked_recovery(before,x,weight);ret,detail=retain_green(before,x,masked,weight);final,_=refine_frame(ret,weight,np.eye(3),prior_weakening=0);images[label]=final;fixed=final.copy();fixed[core]=d['old'][core];images[label+'_Bcore']=fixed
   assert np.array_equal(fixed[core],d['old'][core]) and np.array_equal(fixed[~core],final[~core]);assert np.isfinite(final).all();stages[label]={'retained_green_below_before_count':int((ret[...,1]<before[...,1]).sum()),'final_green_below_before_count':int((final[...,1]<before[...,1]).sum()),'fixed_green_below_before_count':int((fixed[...,1]<before[...,1]).sum()),'core_vs_pure_max_G_difference':float(np.max(abs(fixed[...,1][core]-final[...,1][core]))) if core.any() else 0.,'core_vs_B_max_G_difference':float(np.max(abs(fixed[...,1][core]-d['old'][...,1][core]))) if core.any() else 0.}
  true_y=truth@Y;eligible=binary_dilation(~valid,iterations=8)&~(truth.min(-1)>=1)&(true_y>1e-8)
  for image in images.values():eligible &= np.isfinite(image).all(-1)&((image@Y)>1e-8)
  metrics={}
  for label,img in images.items():
   lum=img@Y; own=np.take_along_axis(img,cfa[...,None],axis=-1)[...,0];res=own-d['mosaic'];m={};
   for c in range(3):
    q=valid&(cfa==c);r=res[q];m[str(c)]={'count':int(r.size),'bias':float(r.mean()) if r.size else None,'p95_abs':float(np.percentile(abs(r),95)) if r.size else None,'max_abs':float(np.max(abs(r))) if r.size else None}
   metrics[label]={'G_mae':float(np.mean(abs(img[...,1][eligible]-truth[...,1][eligible]))) if eligible.any() else None,'Y_mae':float(np.mean(abs(lum[eligible]-true_y[eligible]))) if eligible.any() else None,'direction_mae':float(np.mean(abs(img[eligible]/lum[eligible,None]-truth[eligible]/true_y[eligible,None]))) if eligible.any() else None,'valid_CFA_residual_RGB':m,'finite':bool(np.isfinite(img).all()),'range':[float(img.min()),float(img.max())]}
  if name=='no_op':assert all(np.array_equal(before,x) for x in images.values())
  folder=OUT/name;folder.mkdir(exist_ok=True);np.savez_compressed(folder/'linear.npz',**images,core=core,eligible=eligible,truth=truth)
  if name=='true_magenta':
   show=('before','g_no_loca','rb_no_loca','B');sheet=Image.new('RGB',(768*len(show),798),(25,25,25));draw=ImageDraw.Draw(sheet)
   for i,label in enumerate(show):
    im=encode(images[label],{'transform':np.eye(3),'exposure':1.,'flip':0},0).resize((768,768),Image.Resampling.NEAREST);im.save(folder/f'{label}-400.png');sheet.paste(im,(i*768,30));draw.text((768*i+4,5),label,fill='white')
   sheet.save(folder/'comparison-400.png')
  report[name]={'mask_count':int(eligible.sum()),'core_count':int(core.sum()),'metrics':metrics,'postprocessing':stages,'no_op_exact':name=='no_op'};print(name,flush=True)
 assert hashes=={p:sha(Path(p)) for p in hashes}
 (OUT/'results.json').write_text(json.dumps({'input_sha256':hashes,'script_sha256':sha(Path(__file__)),'notes':'Synthetic-only diagnostic; same postprocessing as B/N; no LoCA; no extrapolation to real images; core-fixed variant substitutes B core and can violate pure variant green floor; common truth mask; saturated truth core excluded.','cases':report},indent=2,allow_nan=False))
if __name__=='__main__':main()
