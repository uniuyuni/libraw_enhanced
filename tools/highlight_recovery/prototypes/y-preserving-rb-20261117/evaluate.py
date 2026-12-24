import ctypes,sys,json
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
R=Path.home() / 'PythonProjects/ShadeWave'; P=Path(__file__).parent;sys.path[:0]=[str(R),str(R/'scripts'),str(Path.home() / 'Prototype/highlight-council-nonlocal-20261117/green-bound-field')]
from bound import bound
from evaluate_loca_ratio_control import load
from evaluate_sun_no_rb import apply, perimeter
from evaluate_highlight_masked_rgb import headroom_weight,masked_recovery
from highlight_gate_trials import retain_green
from highlight_chroma_frame import refine_frame
from local_highlight_fill import derive_preserve_mask
from evaluate_rb_factorial import Y
axis=load(P/'axis.dylib'); axis.set_coeff.argtypes=[ctypes.c_float,ctypes.c_float];axis.get_skipped.restype=ctypes.c_long;axis.get_attempted.restype=ctypes.c_long
libs={'legacy':load(R/'tests/results/rb-blend-support-v1/bridge/no-rb.dylib'),'skip_only':load(str(Path.home() / 'Prototype/highlight-loca-factorial-real-20261115/skip_only.dylib')),'axis':axis};result={};arrays={}
for name in ('warm_to_neutral','true_magenta','colour_boundary','no_op'):
 with np.load(R/'tests/results/no-rb-synthetic'/f'{name}.npz') as z:d={k:z[k].copy() for k in z.files}
 before=d['before']; g_only=apply(libs['legacy'],before,.5,1); valid=d['valid']; c=d['cfa'];truth=d['truth'];w=headroom_weight(d['mosaic'],c,~valid,np.ones(3)); core=derive_preserve_mask(valid,c); active=(w>0)&~core;imgs={}; stages={}; counters={}
 axis.set_coeff(float(Y[0]),float(Y[2]))
 for n,lib in libs.items():
  stage=apply(lib,before,.5,3);stages[n]=stage
  if n=='axis':counters={'attempted':axis.get_attempted(),'skipped':axis.get_skipped()}
  masked=masked_recovery(before,stage,w);source,_=retain_green(before,stage,masked,w);final,_=refine_frame(source,w,np.eye(3),prior_weakening=0);imgs[n]=final
  if n=='skip_only': imgs['skip_bound'],_=bound(source,final,before,active)
 ty=truth@Y;eligible=binary_dilation(~valid,iterations=8)&(truth.min(-1)<1)&(ty>1e-8)
 for im in imgs.values(): eligible &= np.isfinite(im).all(-1)&((im@Y)>1e-8)
 metrics={}
 for n,im in imgs.items():
  iy=im@Y; rr=np.take_along_axis(im,c[...,None],axis=-1)[...,0]-d['mosaic'];metrics[n]={'direction_mae':float(np.mean(abs(im[eligible]/iy[eligible,None]-truth[eligible]/ty[eligible,None]))) if eligible.any() else None,'Y_mae':float(np.mean(abs(iy[eligible]-ty[eligible]))) if eligible.any() else None,'G_mae':float(np.mean(abs(im[...,1][eligible]-truth[...,1][eligible]))) if eligible.any() else None,'g_below_before':int((im[...,1]<before[...,1]).sum()),'cfa_mae':{str(k):float(np.mean(abs(rr[valid&(c==k)]))) if np.any(valid&(c==k)) else None for k in range(3)},'max_Y_step_x':float(np.abs(np.diff(iy,axis=1)).max()),'finite':bool(np.isfinite(im).all()),'peak':float(im.max())}
 result[name]={'eligible':int(eligible.sum()),'metrics':metrics,'axis_counter':counters,'axis_stage2_Y_max_delta_from_g_only':float(np.abs((apply(axis,before,.5,2)-g_only)@Y).max()),'axis_stage2_G_max_delta_from_g_only':float(np.abs(apply(axis,before,.5,2)[...,1]-g_only[...,1]).max()),'axis_stage_G_max_delta_vs_legacy':float(np.abs(stages['axis'][...,1]-stages['legacy'][...,1]).max()),'axis_noop':bool(np.array_equal(imgs['axis'],before)) if name=='no_op' else None};arrays.update({name+'_'+k:v for k,v in imgs.items()})
with np.load(R/'tests/results/rb-blend-support-v1/sun/maps.npz') as z: before=z['before'];g=z['g_only'];old=z['rb_added'];core=z['core']
with np.load(str(Path.home() / 'Documents/Codex/2026-11-14/raw/outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz')) as z: coef=z['coeff'].astype(float);transform=z['transform']
threshold=np.float32(.5008292198181152);mask=(before[...,0]>=threshold)&(before[...,2]>=threshold);sp=np.minimum(g[...,0],g[...,2]);sl=(np.minimum(sp,np.float32(1))-threshold)/threshold
replay=g.copy();replay[...,0][mask]=g[...,0][mask]*(1-sl[mask])+g[...,1][mask]*sl[mask];replay[...,2][mask]=g[...,2][mask]*(1-sl[mask])+g[...,1][mask]*sl[mask];replay[...,1][mask]=(replay[...,0][mask]+replay[...,2][mask])*.5
L=coef[0]*g[...,0]+coef[2]*g[...,2];den=coef[0]+coef[2];tr=L/den;tb=L/den
use=mask&np.isfinite(L)&np.isfinite(tr)&np.isfinite(tb)&(tr>=0)&(tb>=0); newer=g.copy();newer[...,0][use]=g[...,0][use]*(1-sl[use])+tr[use]*sl[use];newer[...,2][use]=g[...,2][use]*(1-sl[use])+tb[use]*sl[use]
result['sun']={'coeff':coef.tolist(),'denominator':float(den),'target_count':int(mask.sum()),'sl_min':float(sl[mask].min()),'sl_max':float(sl[mask].max()),'valid_new_axis':int(use.sum()),'skipped':int(mask.sum()-use.sum()),'old_replay_max_abs':float(np.abs(replay-old).max()),'new_Y_max_diff':float(np.abs((newer-g)@coef).max()),'new_G_max_diff':float(np.abs(newer[...,1]-g[...,1]).max()),'L_negative':int((mask&(L<0)).sum()),'L_positive':int((mask&(L>0)).sum()),'target_negative':int((mask&((tr<0)|(tb<0))).sum()),'all_target_min':float(tr[mask].min()),'all_target_max':float(tr[mask].max()),'target_min':float(np.min(tr[use])) if use.any() else None,'target_max':float(np.max(tr[use])) if use.any() else None,'note':'k=1; 16-direction stage analysis only; no full-frame LoCA'}
sectors=perimeter({'g_only':g,'old':old,'new':newer},core,transform); valleys={}
for n,rows in sectors.items():
 depths=[]
 for bins in rows:
  for i in range(2,len(bins)-1):
   a,b,c=(bins[j]['y_median'] for j in (i-1,i,i+1))
   if None not in (a,b,c) and min(a,b,c)>0 and b<a and b<c: depths.append(float(np.log2(min(a,c)/b)))
 valleys[n]={'count':len(depths),'max_depth_ev':max(depths) if depths else None,'sum_depth_ev':sum(depths)}
result['sun']['valleys_16_sectors']=valleys
arrays.update(sun_g=g,sun_old=old,sun_new=newer,sun_old_replay=replay)
np.savez_compressed(P/'arrays.npz',**arrays);(P/'results.json').write_text(json.dumps(result,indent=2)+'\n')
