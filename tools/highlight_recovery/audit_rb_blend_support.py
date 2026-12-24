"""Audit native R/B blend seed/support with original float32 reduction and saved ROIs."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import sys,json,ctypes,subprocess,gc
from pathlib import Path
import numpy as np
from scipy.ndimage import maximum_filter,distance_transform_edt
from PIL import Image
ROOT=_paths.SHADEWAVE;sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]
from evaluate_local_fill_gallery import sha
from evaluate_sun_colour_gain import prepare_cpu
from evaluate_sun_no_rb import bridge,apply
from highlight_raw_luminance import local_plane
from local_highlight_fill import derive_preserve_mask
from evaluate_highlight_masked_rgb import masked_recovery
from highlight_gate_trials import retain_green
OUT=ROOT/'tests/results/rb-blend-support-v1'; MAN=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/inputs/raw-testset.json'); PROBE=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz');SYN=ROOT/'tests/results/no-rb-synthetic'; SUN=ROOT/'tests/results/sun-neutralisation-ablation/linear.npz';GREEN=Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/highlight-green-fullframe/_DSF4124')
C='''#include <stddef.h>\nextern "C" void seeds(const float *p,size_t n,float thr,float *out){float r=0,b=0,c=0; for(size_t i=0;i<n;i++){float R=p[3*i],G=p[3*i+1],B=p[3*i+2];if(R>=thr && B>=thr && R<0.95f && G>=thr && G<0.95f && B<0.95f){r+=R/G;b+=B/G;c+=1.f;}}out[0]=c;out[1]=c>0?r/c:1;out[2]=c>0?b/c:1;}'''
def build():
 cpp=OUT/'seed_audit.cpp';lib=OUT/'seed_audit.dylib';cpp.write_text(C);subprocess.run(['/usr/bin/clang++','-O2','-ffp-contract=off','-dynamiclib',str(cpp),'-o',str(lib)],check=True);d=ctypes.CDLL(str(lib));arr=np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS');d.seeds.argtypes=[arr,ctypes.c_size_t,ctypes.c_float,arr];return d

def seeds(x,t,d):
 out=np.empty(3,np.float32);d.seeds(x,x.shape[0]*x.shape[1],t,out);mask=(x[...,0]>=t)&(x[...,2]>=t)&(x[...,0]<np.float32(.95))&(x[...,1]>=t)&(x[...,1]<np.float32(.95))&(x[...,2]<np.float32(.95));count=int(mask.sum()); assert out[0]==np.float32(count) if count<=16777216 else out[0]==16777216
 return mask,{'count_integer':count,'count_native_float32':float(out[0]),'grf_float32':float(out[1]),'gbf_float32':float(out[2]),'k_float32':float(np.float32(out[1]/out[2])),'fallback':count==0,'grf_float64':float(np.mean((x[...,0][mask].astype(float)/x[...,1][mask]))) if count else 1.,'gbf_float64':float(np.mean((x[...,2][mask].astype(float)/x[...,1][mask]))) if count else 1.}

def stats(v):
 if not v.size:return {'count':0,'mean':None,'p05_p50_p95':None,'max_abs':None}
 return {'count':int(v.size),'mean':float(v.mean()),'p05_p50_p95':np.percentile(v,[5,50,95]).tolist(),'max_abs':float(np.max(abs(v)))}

def audit_roi(name,before,g,rb,mosaic,cfa,valid,wb,core,k,seed,flip):
 out=OUT/name;out.mkdir(exist_ok=True);sat=sum(maximum_filter((~valid&(cfa==c)).astype(np.uint8),size=7) for c in range(3));distance=distance_transform_edt(~core) if core.any() else np.full(core.shape,np.inf)
 zones={'all':np.ones(core.shape,bool),'core_outside_8px':(~core)&(distance<8)}
 if name=='sun':z=np.zeros(core.shape,bool);z[:,634:1146]=True;zones['fixed_roi']=z
 r={};observed=mosaic*wb[cfa]
 for zone,zm in zones.items():
  r[zone]={}
  for c in (0,1,2):
   for v in (True,False):
    m=zm&(cfa==c)&(valid==v);r[zone][f'{c}_{"valid" if v else "invalid"}']={'rb_update':stats((rb[...,c]-g[...,c])[m]),'g_minus_measurement':stats((g[...,c]-observed)[m]),'rb_minus_measurement':stats((rb[...,c]-observed)[m]),'before_minus_measurement':stats((before[...,c]-observed)[m])}
 # 7x7 planar intercepts from distinct R/B CFA sites, weighted by valid; not independent same-pixel colour observations.
 planes=[];infos=[]; supports=[]
 for c in (0,2):
  w=valid&(cfa==c); val,sp,info=local_plane(mosaic*wb[c],w.astype(float),radius=3);planes.append(val);supports.append(sp);infos.append(info)
 common=supports[0]&supports[1]&(planes[0]>0)&(planes[1]>0);ratio=np.full(core.shape,np.nan);ratio[common]=np.log(planes[0][common]/planes[1][common]/k)
 r['local_support']={'definition':'7x7 separate R/B valid CFA plane fits; unit relative weights; rank 3 and eigen ratio >=1e-6; positive intercept; not pointwise R/B measurement, noise calibration unknown', 'both_supported_positive_count':int(common.sum()),'unsupported_or_nonpositive_count':int((~common).sum()),'log_local_ratio_over_global_k':stats(ratio[common]),'seed_intersection':int((seed&common).sum()),'sample_count_R':stats(infos[0]['sample_count'][common]),'sample_count_B':stats(infos[1]['sample_count'][common]),'eigen_ratio_R':stats(infos[0]['eigen_ratio'][common]),'eigen_ratio_B':stats(infos[1]['eigen_ratio'][common])}
 for zone,zm in zones.items():r['local_support'][zone+'_log_ratio']=stats(ratio[common&zm])
 np.savez_compressed(out/'maps.npz',seed=seed,saturated_colours=sat,local_supported=common,log_local_over_global=ratio,R_count=infos[0]['sample_count'],B_count=infos[1]['sample_count'],R_eigen_ratio=infos[0]['eigen_ratio'],B_eigen_ratio=infos[1]['eigen_ratio'],core=core,before=before,g_only=g,rb_added=rb)
 for label,arr in [('seed',seed),('local-supported',common),('invalid',~valid)]:Image.fromarray((arr*255).astype('uint8')).save(out/f'{label}.png')
 return r

def main():
 OUT.mkdir(parents=True,exist_ok=True);d=build();dll=bridge(OUT/'bridge');manifest=json.loads(MAN.read_text());entries={e['name']:e for e in manifest['existing_test_raws']+manifest.get('added_samples',{}).get('raw',[])};paths=[MAN,PROBE,SUN,GREEN/'source-linear.npy',GREEN/'weight.npy',ROOT/'external/libraw_enhanced/core/libraw_wrapper.cpp']+[SYN/f'{x}.npz' for x in ('warm_to_neutral','true_magenta','colour_boundary','no_op')]+[Path(entries[s]['path']) for s in ('_DSF3426','_DSF4124')];hashes={str(p):sha(p) for p in paths};records={}
 for source in ('_DSF3426','_DSF4124'):
  entry=entries[source];assert hashes[entry['path']]==entry['sha256'];data,meta,cfa,clipped,mosaic,wb,before,current=prepare_cpu(entry);t=float(data['thr']);mask,global_info=seeds(before,t,d);valid=~clipped;sat=sum(maximum_filter((~valid&(cfa==c)).astype(np.uint8),size=7) for c in range(3)); global_info['seed_valid_cfa_colour_counts']=[int((mask&valid&(cfa==c)).sum()) for c in range(3)];global_info['seed_invalid_cfa_colour_counts']=[int((mask&~valid&(cfa==c)).sum()) for c in range(3)];global_info['seed_saturation_near_hist']=[int((mask&(sat==i)).sum()) for i in range(4)];global_info['threshold']=t
  g=apply(dll,before,t,1);rb=apply(dll,before,t,2);legacy=apply(dll,before,t,3);assert np.array_equal(legacy,current)
  if source=='_DSF3426':
   sl=np.s_[2590:2782,1200:4800]
   with np.load(SUN) as s:
    for key,arr in [('before',before),('g-only',g),('neutral-no-loca',rb)]:assert np.array_equal(s[key],arr[sl]),key
    core=s['core'].copy()
   cases=[('sun',sl,core)]
  else:
   cases=[]
   for name,y,x,n in [('petals',3168,6528,300),('leaves',4300,1850,600)]:
    sl=np.s_[y:y+n,x:x+n];w=np.load(GREEN/'weight.npy',mmap_mode='r')[sl];ref=np.load(GREEN/'source-linear.npy',mmap_mode='r')[sl];recon,_=retain_green(before[sl],current[sl],masked_recovery(before[sl],current[sl],w),w);assert np.array_equal(recon,ref);cases.append((name,sl,derive_preserve_mask(valid[sl],cfa[sl])))
  results={}
  for name,sl,core in cases:
   results[name]=audit_roi(name,before[sl].copy(),g[sl].copy(),rb[sl].copy(),mosaic[sl].copy(),cfa[sl].copy(),valid[sl].copy(),wb,core,global_info['k_float32'],mask[sl].copy(),meta['flip']);global_info[name+'_seed_count']=int(mask[sl].sum())
  records[source]={'global':global_info,'regions':results,'native_replay_exact':True};print(source,global_info,flush=True)
  del data,meta,cfa,clipped,mosaic,wb,before,current,mask,valid,sat,g,rb,legacy;gc.collect()
 for name in ('warm_to_neutral','true_magenta','colour_boundary','no_op'):
  with np.load(SYN/f'{name}.npz') as z:before=z['before'].copy();valid=z['valid'].copy();cfa=z['cfa'].copy();mosaic=z['mosaic'].copy();truth=z['truth'].copy()
  seed,info=seeds(before,.5,d);g=apply(dll,before,.5,1);rb=apply(dll,before,.5,2);core=derive_preserve_mask(valid,cfa);info['seed_valid_cfa_colour_counts']=[int((seed&valid&(cfa==c)).sum()) for c in range(3)];info['seed_invalid_cfa_colour_counts']=[int((seed&~valid&(cfa==c)).sum()) for c in range(3)];info['truth_seed_ratio_median']=float(np.median(truth[...,0][seed]/truth[...,2][seed])) if seed.any() else None
  records[name]={'global':info,'regions':{name:audit_roi(name,before,g,rb,mosaic,cfa,valid,np.ones(3),core,info['k_float32'],seed,0)}};print(name,info,flush=True)
 assert hashes=={p:sha(Path(p)) for p in hashes}
 (OUT/'results.json').write_text(json.dumps({'version':'0.1.0','source_sha256':hashes,'source_unchanged':True,'script_sha256':sha(Path(__file__)),'seed_cpp_sha256':sha(OUT/'seed_audit.cpp'),'bridge_cpp_sha256':sha(OUT/'bridge/ablation.cpp'),'notes':'Float32 row-order sums mirror C++; local plane intercepts are modeled from different CFA locations, not direct same-pixel RGB or calibrated confidence. ROI edge truncation affects fits; no correction applied. Synthetic seeds collected from entire synthetic frame.', 'cases':records},indent=2,ensure_ascii=False,allow_nan=False))
if __name__=='__main__':main()
