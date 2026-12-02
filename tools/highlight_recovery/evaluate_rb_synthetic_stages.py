"""Known-truth synthetic stage attribution, using the already-built CPU bridge."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import sys,json,ctypes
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
from evaluate_rb_factorial import Y
S=ROOT/'tests/results/no-rb-synthetic';A=ROOT/'tests/results/rb-blend-support-v1';O=ROOT/'tests/results/rb-boundary-causes-v1';LIB=A/'bridge/no-rb.dylib'
def main():
 dll=ctypes.CDLL(str(LIB));arr=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS');dll.ablation.argtypes=[arr,ctypes.c_int,ctypes.c_int,ctypes.c_float,ctypes.c_int];dll.ablation.restype=ctypes.c_int
 paths=[LIB,A/'bridge/ablation.cpp']+[S/f'{n}.npz' for n in ('warm_to_neutral','true_magenta','colour_boundary','no_op')];hs={str(p):sha(p) for p in paths};results={}
 for case in ('warm_to_neutral','true_magenta','colour_boundary','no_op'):
  with np.load(S/f'{case}.npz') as z:data={k:z[k].copy() for k in z.files}
  before=data['before'];valid=data['valid'];cfa=data['cfa'];truth=data['truth'];mosaic=data['mosaic'];w=headroom_weight(mosaic,cfa,~valid,np.ones(3));g=apply(dll,before,.5,1);rb=apply(dll,before,.5,2);old=apply(dll,before,.5,3);new=apply(dll,before,.5,4)
  stages={'before':before,'g_only':g,'rb_only':rb,'old_loca':old,'new_loca':new}
  for label,current in [('old',old),('new',new)]:
   masked=masked_recovery(before,current,w);retain,_=retain_green(before,current,masked,w);final,_=refine_frame(retain,w,np.eye(3),prior_weakening=0);stages[label+'_masked']=masked;stages[label+'_retain']=retain;stages[label+'_final']=final
   assert np.array_equal(final,data[label]),label
  ty=truth@Y; eligible=binary_dilation(~valid,iterations=8)&~(truth.min(-1)>=1)&(ty>1e-8)
  for im in stages.values():eligible &= np.isfinite(im).all(-1)&((im@Y)>1e-8)
  metrics={}
  for name,img in stages.items():
   iy=img@Y;err=img-truth;metrics[name]={'count':int(eligible.sum()),'G_mae':float(np.mean(abs(err[...,1][eligible]))) if eligible.any() else None,'G_bias':float(np.mean(err[...,1][eligible])) if eligible.any() else None,'Y_mae':float(np.mean(abs(iy[eligible]-ty[eligible]))) if eligible.any() else None,'Y_bias':float(np.mean((iy-ty)[eligible])) if eligible.any() else None,'direction_mae':float(np.mean(abs(img[eligible]/iy[eligible,None]-truth[eligible]/ty[eligible,None]))) if eligible.any() else None}
  results[case]={'truth_excludes_all_channel_clipped':'truth.min>=1','shared_mask_count':int(eligible.sum()),'final_B_N_exact':True,'stages':metrics}
  if case=='true_magenta':
   d=O/'synthetic-magenta-stages';d.mkdir(exist_ok=True);can=Image.new('RGB',(192*len(stages),222),(25,25,25));draw=ImageDraw.Draw(can)
   for i,(name,img) in enumerate(stages.items()):
    im=encode(img,{'transform':np.eye(3),'exposure':1.,'flip':0},0);im.save(d/f'{name}.png');can.paste(im,(i*192,30));draw.text((i*192+2,5),name,fill='white')
   can.save(d/'overview.png');np.savez_compressed(d/'linear.npz',truth=truth,valid_mask=eligible,**stages)
  print(case,flush=True)
 assert {p:sha(Path(p)) for p in hs}==hs
 (O/'synthetic-stages.json').write_text(json.dumps({'input_sha256':hs,'script_sha256':sha(Path(__file__)),'notes':'Common supported boundary truth mask for every stage; excluding true all-channel saturated core; CPU saved synthetic CFA input; stage changes interact; diagnostic, not calibrated accuracy on real images.','cases':results},indent=2,allow_nan=False))
if __name__=='__main__':main()
