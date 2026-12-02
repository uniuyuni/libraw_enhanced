"""Synthetic causal control: unsupported LoCA skip and remove ratio floor."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import ctypes,json,subprocess,sys,difflib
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
A=ROOT/'tests/results/rb-blend-support-v1/bridge'; SYN=ROOT/'tests/results/no-rb-synthetic'; OFF=ROOT/'tests/results/rb-boundary-causes-v1/synthetic-no-loca-controls';OUT=ROOT/'tests/results/rb-boundary-causes-v1/loca-ratio-control';CORE=ROOT/'external/libraw_enhanced/core';PREFIX=ROOT/'.pixi/libraw-install'
OLD='''      const float local_ratio = static_cast<float>(ratio_w > 0.0 ? ratio_sum / ratio_w : 1.0);
      const float desired_g = rb * std::clamp(local_ratio, 0.95f, 1.08f);'''
NEW='''      if (ratio_w <= 0.0) continue;
      const float local_ratio = static_cast<float>(ratio_sum / ratio_w);
      const float desired_g = rb * std::min(local_ratio, 1.08f);'''
def load(path):
 dll=ctypes.CDLL(str(path));a=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS');dll.ablation.argtypes=[a,ctypes.c_int,ctypes.c_int,ctypes.c_float,ctypes.c_int];dll.ablation.restype=ctypes.c_int;return dll

def compile_cpp(src,dylib):
 subprocess.run(['/usr/bin/clang++','-O2','-std=c++17','-dynamiclib',f'-I{CORE}',f'-I{PREFIX}/include',str(src),f'-L{PREFIX}/lib','-lraw',f'-Wl,-rpath,{PREFIX}/lib','-framework','Accelerate','-o',str(dylib)],check=True)
def replace_once(s,a,b):
 if s.count(a)!=1:raise ValueError('unexpected code anchor')
 return s.replace(a,b)
def main():
 OUT.mkdir(parents=True,exist_ok=True);original=(A/'ablation.cpp').read_text(); assert original.count(OLD)==1;variant=original.replace(OLD,NEW);p=OUT/'ratio_control.cpp';p.write_text(variant);(OUT/'ratio_control.diff').write_text(''.join(difflib.unified_diff(original.splitlines(True),variant.splitlines(True),fromfile='original',tofile='control')))
 compile_cpp(p,OUT/'ratio_control.dylib');base=load(A/'no-rb.dylib');test=load(OUT/'ratio_control.dylib')
 # Separate instrumented bridge changes no numerical expression. Record attempted sites, accepted RGB-model neighbors and measured weighted ratio.
 inst=replace_once(variant,'using namespace libraw_enhanced;','using namespace libraw_enhanced;\nstatic float *audit_map=nullptr;\nextern "C" void set_audit(float *p){audit_map=p;}')
 inst=replace_once(inst,'      double ratio_w = 0.0;','      double ratio_w = 0.0;\n      int audit_count = 0;')
 inst=replace_once(inst,'          ratio_w += w;','          ratio_w += w;\n          audit_count++;')
 inst=replace_once(inst,'      if (ratio_w <= 0.0) continue;', '''      if (audit_map) { audit_map[6*idx]=float(audit_count); audit_map[6*idx+1]=float(ratio_w); audit_map[6*idx+2]=ratio_w>0?float(ratio_sum/ratio_w):-1.f; audit_map[6*idx+3]=1.f; float ar=ratio_w>0?float(ratio_sum/ratio_w):1.f; audit_map[6*idx+5]=rb*std::clamp(ar,0.95f,1.08f); }
      if (ratio_w <= 0.0) continue;''')
 inst=replace_once(inst,'      const float g_missing = desired_g - p[1];','      if (audit_map) audit_map[6*idx+4]=desired_g;\n      const float g_missing = desired_g - p[1];')
 q=OUT/'instrumented.cpp';q.write_text(inst);compile_cpp(q,OUT/'instrumented.dylib');ins=load(OUT/'instrumented.dylib');arr=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS');ins.set_audit.argtypes=[arr]
 cases=('warm_to_neutral','true_magenta','colour_boundary','no_op');paths=[A/'ablation.cpp',A/'no-rb.dylib',ROOT/'scripts/evaluate_no_rb_synthetic.py']+[SYN/f'{n}.npz' for n in cases]+[OFF/n/'linear.npz' for n in cases];hashes={str(x):sha(x) for x in paths};report={}
 for name in cases:
  with np.load(SYN/f'{name}.npz') as z:d={k:z[k].copy() for k in z.files}
  with np.load(OFF/name/'linear.npz') as z:off={k:z[k].copy() for k in z.files}
  before=d['before'];valid=d['valid'];cfa=d['cfa'];truth=d['truth'];weight=headroom_weight(d['mosaic'],cfa,~valid,np.ones(3));core=derive_preserve_mask(valid,cfa);images={'before':before,'B':d['old'],'N':d['new'],'no_loca_B':off['rb_no_loca'],'no_loca_N':off['g_no_loca']};detail={}; maps={}
  for branch,phase in [('B',3),('N',4)]:
   legacy=apply(base,before,.5,phase);masked=masked_recovery(before,legacy,weight);ret,_=retain_green(before,legacy,masked,weight);final,_=refine_frame(ret,weight,np.eye(3),prior_weakening=0);assert np.array_equal(final,d['old' if branch=='B' else 'new'])
   controlled=apply(test,before,.5,phase);telemetry=np.zeros((*valid.shape,6),np.float32);ins.set_audit(telemetry);instrumented=apply(ins,before,.5,phase);assert np.array_equal(controlled,instrumented)
   masked=masked_recovery(before,controlled,weight);ret,_=retain_green(before,controlled,masked,weight);new,_=refine_frame(ret,weight,np.eye(3),prior_weakening=0);images['control_'+branch]=new;fixed=new.copy();fixed[core]=d['old'][core];images['control_'+branch+'_Bcore']=fixed
   visited=telemetry[...,3]>0;has=visited&(telemetry[...,1]>0);missing=visited&~has;changed=np.any(legacy!=controlled,axis=-1); own_old=np.take_along_axis(legacy,cfa[...,None],axis=-1)[...,0];own_new=np.take_along_axis(controlled,cfa[...,None],axis=-1)[...,0]
   detail[branch]={'ratio_tested_pixels':int(visited.sum()),'ratio_unavailable_pixels':int(missing.sum()),'ratio_available_pixels':int(has.sum()),'available_below_floor_pixels':int((has&(telemetry[...,2]<.95)).sum()),'old_vs_control_changed_pixels':int(changed.sum()),'unavailable_changed_pixels':int((missing&changed).sum()),'available_changed_pixels':int((has&changed).sum()),'valid_CFA_changed_pixels':int((valid&(own_old!=own_new)).sum()),'core_policy':'B fixed only in Bcore variant','retain_G_below_before_count':int((ret[...,1]<before[...,1]).sum()),'final_G_below_before_count':int((new[...,1]<before[...,1]).sum()),'Bcore_G_below_before_count':int((fixed[...,1]<before[...,1]).sum()),'max_G_reduction_final':float(np.max(np.maximum(before[...,1]-new[...,1],0))),'accepted_count_percentiles':np.percentile(telemetry[...,0][has],[0,50,95,100]).tolist() if has.any() else None,'ratio_w_percentiles':np.percentile(telemetry[...,1][has],[0,50,95,100]).tolist() if has.any() else None,'local_ratio_percentiles':np.percentile(telemetry[...,2][has],[0,50,95,100]).tolist() if has.any() else None,'desired_G_old_vs_control_on_supported_median':[float(np.median(telemetry[...,5][has])),float(np.median(telemetry[...,4][has]))] if has.any() else None}
   maps[branch+'_telemetry']=telemetry;maps[branch+'_stage_old']=legacy;maps[branch+'_stage_control']=controlled
   assert np.array_equal(fixed[core],d['old'][core]) and np.array_equal(fixed[~core],new[~core])
  ty=truth@Y;eligible=binary_dilation(~valid,iterations=8)&~(truth.min(-1)>=1)&(ty>1e-8)
  for img in images.values():eligible &= np.isfinite(img).all(-1)&((img@Y)>1e-8)
  metrics={}
  for label,img in images.items():
   iy=img@Y;res=np.take_along_axis(img,cfa[...,None],axis=-1)[...,0]-d['mosaic'];cfa_res={}
   for c in range(3):
    r=res[valid&(cfa==c)];cfa_res[str(c)]={'count':int(r.size),'bias':float(r.mean()) if r.size else None,'p95_abs':float(np.percentile(abs(r),95)) if r.size else None,'max_abs':float(np.max(abs(r))) if r.size else None}
   metrics[label]={'G_mae':float(np.mean(abs(img[...,1][eligible]-truth[...,1][eligible]))) if eligible.any() else None,'Y_mae':float(np.mean(abs(iy[eligible]-ty[eligible]))) if eligible.any() else None,'direction_mae':float(np.mean(abs(img[eligible]/iy[eligible,None]-truth[eligible]/ty[eligible,None]))) if eligible.any() else None,'cfa_residual_rgb':cfa_res,'range':[float(img.min()),float(img.max())],'finite':bool(np.isfinite(img).all())}
  if name=='no_op':assert all(np.array_equal(before,v) for v in images.values())
  folder=OUT/name;folder.mkdir(exist_ok=True);np.savez_compressed(folder/'linear.npz',**images,**maps,core=core,eligible=eligible,truth=truth)
  if name=='true_magenta':
   labels=('before','B','N','no_loca_B','control_B','control_N');sheet=Image.new('RGB',(768*len(labels),798),(25,25,25));draw=ImageDraw.Draw(sheet)
   for i,label in enumerate(labels):
    im=encode(images[label],{'transform':np.eye(3),'exposure':1.,'flip':0},0).resize((768,768),Image.Resampling.NEAREST);im.save(folder/f'{label}-400.png');sheet.paste(im,(768*i,30));draw.text((768*i+3,5),label,fill='white')
   sheet.save(folder/'comparison-400.png')
  report[name]={'common_mask_count':int(eligible.sum()),'core_count':int(core.sum()),'metrics':metrics,'branch_telemetry':detail,'baseline_exact':True,'instrumentation_exact':True,'no_op_exact':name=='no_op'};print(name,flush=True)
 assert hashes=={p:sha(Path(p)) for p in hashes}
 (OUT/'results.json').write_text(json.dumps({'input_sha256':hashes,'source_unchanged':True,'script_sha256':sha(Path(__file__)),'control_cpp_sha256':sha(p),'instrumented_cpp_sha256':sha(q),'description':'Synthetic only. Accepted neighbours are recovered RGB-model ratios, not direct sensor support. Telemetry observes the control path; old-versus-control changes can include sequential propagation, not an isolated per-pixel ablation. One policy: skip unsupported ratio; preserve supported ratio without .95 floor, upper 1.08 retained. Diagnostic, no real image qualification.','cases':report},indent=2,allow_nan=False))
if __name__=='__main__':main()
