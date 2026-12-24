"""CPU _DSF4124 full-frame LoCA factorial, v0.1.0, diagnostic only."""
import sys,json,ctypes,subprocess,difflib,gc,time
from pathlib import Path
import numpy as np,cv2
from PIL import Image
ROOT=Path('/Users/uniuyuni/PythonProjects/ShadeWave'); sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from evaluate_sun_colour_gain import prepare_cpu,sha
from evaluate_sun_no_rb import apply
from evaluate_highlight_masked_rgb import headroom_weight,masked_recovery
from evaluate_highlight_recovery import camera_to_srgb
from evaluate_luminance_detail import encode
from highlight_gate_trials import retain_green
from highlight_chroma_frame import refine_frame
from local_highlight_fill import derive_preserve_mask
OUT=Path('/Users/uniuyuni/Prototype/highlight-loca-factorial-real-20261115'); MAN=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/inputs/raw-testset.json');OLD=Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/highlight-green-fullframe/_DSF4124'); CPP=ROOT/'tests/results/rb-blend-support-v1/bridge/ablation.cpp'; CORE=ROOT/'external/libraw_enhanced/core'; PREFIX=ROOT/'.pixi/libraw-install'
NAMES=('legacy','skip_only','floor_only','both');ROIS={'petals':(3168,6528,300,300),'leaves':(4300,1850,600,600)}
ORIG='''      const float local_ratio = static_cast<float>(ratio_w > 0.0 ? ratio_sum / ratio_w : 1.0);
      const float desired_g = rb * std::clamp(local_ratio, 0.95f, 1.08f);'''
def record(x): (OUT/'ledger.json').write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def loadlib(p):
 d=ctypes.CDLL(str(p));a=np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS');d.ablation.argtypes=[a,ctypes.c_int,ctypes.c_int,ctypes.c_float,ctypes.c_int];d.ablation.restype=ctypes.c_int;return d
def main():
 start=time.monotonic();entry=next(e for e in json.loads(MAN.read_text())['existing_test_raws'] if e['name']=='_DSF4124'); raw=Path(entry['path']);scripts=['evaluate_sun_colour_gain.py','evaluate_sun_no_rb.py','evaluate_highlight_masked_rgb.py','highlight_gate_trials.py','highlight_chroma_frame.py','highlight_chroma_field.py','highlight_trial_native.py','evaluate_highlight_recovery.py','evaluate_luminance_detail.py','local_highlight_fill.py'];paths=[Path(__file__),MAN,raw,CPP]+[OLD/x for x in ('source-linear.npy','green-linear.npy','weight.npy','source.json')]+[ROOT/'scripts'/x for x in scripts];hashes={str(p):sha(p) for p in paths};assert hashes[str(raw)]==entry['sha256']
 spec={'version':'0.1.0','raw':'_DSF4124','CPU_only':True,'phase':3,'policies':{'legacy':'fallback 1; floor .95','skip_only':'skip missing; floor .95','floor_only':'fallback 1; no floor','both':'skip missing; no floor'},'unchanged':'full-frame global ratios, scan order, max_val, upper cap, original alpha, all other bridge logic; shared headroom, retain_green and full-frame 24px colour field', 'rois':ROIS,'views':'fixed same source.json transform/exposure/flip; EV 0 and -4; crop 128x128 ROI center nearest 400%', 'CFA':'valid observed mosaic * white balance, color separate; empirical saturation, not calibrated', 'selection':'no fake-color positive label asserted; no thresholds or ROI alteration after results','unresolved':'one real RAW only; true positive unknown; no product adoption'}
 (OUT/'manifest.json').write_text(json.dumps({'spec':spec,'input_sha256':hashes},indent=2,ensure_ascii=False)+'\n');ledger={'status':'prepared','cases':{},'fixture':{},'elapsed_seconds':0};record(ledger)
 original=CPP.read_text();assert original.count(ORIG)==1;libs={}
 for n in NAMES:
  skip=n in ('skip_only','both');floor=n in ('floor_only','both');term='std::min(local_ratio, 1.08f)' if floor else 'std::clamp(local_ratio, 0.95f, 1.08f)';new=('      if (ratio_w <= 0.0) continue;\n' if skip else '')+('      const float local_ratio = static_cast<float>(ratio_w > 0.0 ? ratio_sum / ratio_w : 1.0);\n')+f'      const float desired_g = rb * {term};';source=original.replace(ORIG,new);cp=OUT/(n+'.cpp');cp.write_text(source);(OUT/(n+'.diff')).write_text(''.join(difflib.unified_diff(original.splitlines(True),source.splitlines(True),fromfile='original',tofile=n)));lib=OUT/(n+'.dylib');subprocess.run(['/usr/bin/clang++','-O2','-std=c++17','-dynamiclib',f'-I{CORE}',f'-I{PREFIX}/include',str(cp),f'-L{PREFIX}/lib','-lraw',f'-Wl,-rpath,{PREFIX}/lib','-framework','Accelerate','-o',str(lib)],check=True);libs[n]=loadlib(lib)
 # Every pixel is outside original highlight, retaining negative and HDR sentinel channels.
 fixture=np.empty((9,9,3),np.float32);fixture[:]=[-.25,.2,1.4]
 for n in NAMES: assert np.array_equal(apply(libs[n],fixture,.5,3),fixture)
 ledger['fixture']={'negative_hdr_noop_exact':True,'RGB':[-.25,.2,1.4]};ledger['bridge_hashes']={n:{'cpp':sha(OUT/(n+'.cpp')),'binary':sha(OUT/(n+'.dylib'))} for n in NAMES};ledger['status']='decoding';record(ledger);cv2.setNumThreads(2)
 print('prepare_cpu',flush=True);data,meta,cfa,clipped,mosaic,wb,before,current=prepare_cpu(entry);thr=float(data['thr']);tr=camera_to_srgb(data['mat']);info=json.loads((OLD/'source.json').read_text());assert np.array_equal(tr,np.asarray(info['transform']));weight=headroom_weight(mosaic,cfa,clipped,(meta['white']-data['black_levels'])/data['maximum']);oldweight=np.load(OLD/'weight.npy',mmap_mode='r');assert np.array_equal(weight,oldweight);oldsource=np.load(OLD/'source-linear.npy',mmap_mode='r');oldcolour=np.load(OLD/'green-linear.npy',mmap_mode='r'); view={'transform':tr,'exposure':info['exposure'],'flip':info['flip']}
 src=np.lib.format.open_memmap(OUT/'scratch-source.npy',mode='w+',dtype=np.float32,shape=before.shape);dst=np.lib.format.open_memmap(OUT/'scratch-colour.npy',mode='w+',dtype=np.float32,shape=before.shape);roi_images={n:{} for n in ROIS}
 for name in NAMES:
  print('policy',name,'elapsed',round(time.monotonic()-start,1),flush=True); stage=apply(libs[name],before,thr,3);equal_current=bool(np.array_equal(stage,current)) if name=='legacy' else None
  if name=='legacy':assert equal_current
  exactsource=True
  for y in range(0,len(weight),128):
   sl=np.s_[y:y+128];base=masked_recovery(before[sl],stage[sl],weight[sl]);ret,_=retain_green(before[sl],stage[sl],base,weight[sl]);src[sl]=ret
   if name=='legacy':exactsource &= np.array_equal(ret,oldsource[sl])
  src.flush();assert exactsource
  print('colour field',name,flush=True);_,field=refine_frame(src,weight,tr,prior_weakening=0,out=dst,progress=lambda y,h: print('field',name,y,h,flush=True) if y%2048==0 or y==h else None);dst.flush();exactcolour=True
  if name=='legacy':
   for y in range(0,len(weight),128):exactcolour &= np.array_equal(dst[y:y+128],oldcolour[y:y+128])
   assert exactcolour
  ledger['cases'][name]={'legacy_stage_exact':equal_current,'legacy_source_exact':exactsource if name=='legacy' else None,'legacy_colour_exact':exactcolour if name=='legacy' else None,'field':field,'regions':{}}
  for rn,(y,x,h,w) in ROIS.items():
   sl=np.s_[y:y+h,x:x+w];z=np.array(dst[sl]);base=np.array(oldcolour[sl]);br=before[sl];c=cfa[sl];v=~clipped[sl];m=mosaic[sl];wt=weight[sl];core=derive_preserve_mask(v,c);Y=np.asarray([.2126,.7152,.0722])@tr;dy=(z-base)@Y;zr=z@Y;br_y=base@Y;support=(zr>1e-8)&(br_y>1e-8);direrr=np.abs(z[support]/zr[support,None]-base[support]/br_y[support,None]);own=np.take_along_axis(z,c[...,None],-1)[...,0];res=own-m*wb[c];cstats={}
   for colour in range(3):
    rr=res[v&(c==colour)];cstats[str(colour)]={'count':int(rr.size),'mean':float(rr.mean()) if rr.size else None,'p95_abs':float(np.quantile(abs(rr),.95)) if rr.size else None}
   delta=z-base;gdrop=np.maximum(br[...,1]-z[...,1],0);entryroi={'finite':bool(np.isfinite(z).all()),'cfa_valid':cstats,'g_below_before_count':int((gdrop>0).sum()),'g_reduction_max':float(gdrop.max()),'delta_RGB_abs_max':float(abs(delta).max()),'delta_Y_mean':float(dy.mean()),'delta_Y_abs_max':float(abs(dy).max()),'delta_colour_direction_abs_mean':float(direrr.mean()) if direrr.size else None,'core_count':int(core.sum()),'core_changed_vs_legacy':int(np.any(z!=base,axis=-1)[core].sum()),'outside_weight_zero_changed_vs_before':int(np.any(z!=br,axis=-1)[wt==0].sum())};ledger['cases'][name]['regions'][rn]=entryroi;roi_images[rn][name]=z
   cy=h//2;cx=w//2;crop=z[cy-64:cy+64,cx-64:cx+64];dest=OUT/rn;dest.mkdir(exist_ok=True)
   for ev in (0,-4):encode(crop,view,ev).resize((512,512),Image.Resampling.NEAREST).save(dest/f'{name}_ev{ev}_400.png')
  del stage;gc.collect();ledger['elapsed_seconds']=time.monotonic()-start;ledger['status']='processing';record(ledger)
 for rn,(y,x,h,w) in ROIS.items():
  sl=np.s_[y:y+h,x:x+w];v=~clipped[sl];c=cfa[sl];np.savez_compressed(OUT/rn/'linear.npz',before=before[sl],mosaic=mosaic[sl],cfa=c,valid=v,weight=weight[sl],core=derive_preserve_mask(v,c),wb=wb[:3],transform=tr,**roi_images[rn])
 assert hashes=={str(p):sha(p) for p in paths};ledger.update(status='complete',input_hashes_unchanged=True,elapsed_seconds=time.monotonic()-start);record(ledger)
if __name__=='__main__':main()
