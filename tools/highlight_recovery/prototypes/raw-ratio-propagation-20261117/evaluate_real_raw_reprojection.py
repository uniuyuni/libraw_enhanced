import sys,json,hashlib,subprocess
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave');P=Path('/Users/uniuyuni/Prototype/raw-ratio-propagation-20261117');O=P/'raw-reprojection-v1/real';O.mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(P),str(R/'scripts'),'/Users/uniuyuni/Prototype/highlight-council-nonlocal-20261117/green-bound-field']
from ratio_display import propagate
import highlight_trial_native as native
from bound import bound
from analyze_matched_local_fill import ROIS
from export_highlight_recovery_gallery import orient
from evaluate_luminance_detail import encode
from evaluate_highlight_masked_rgb import headroom_weight
from evaluate_sun_no_rb import perimeter
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
inputs={}; results={};Y=np.array([.2126,.7152,.0722]);old=Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/highlight-green-fullframe');sun=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/sun-colour-gain-comparison'); probe=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz')
def track(p): inputs[str(p)]=sha(p);return p
PREFIX=R/'.pixi/libraw-install'
helper=O/'cfa_color.cpp'
helper.write_text('#include <libraw/libraw.h>\n#include <cstdio>\nint main(int argc,char**argv){if(argc!=2)return 1;LibRaw r;if(r.open_file(argv[1]))return 2;for(int y=0;y<6;y++)for(int x=0;x<6;x++){int c=r.COLOR(y,x);std::printf("%d%c",c==3?1:c,x==5?10:32);}return 0;}\n')
exe=O/'cfa_color';subprocess.run(['/usr/bin/clang++','-O2',f'-I{PREFIX}/include',str(helper),f'-L{PREFIX}/lib','-lraw',f'-Wl,-rpath,{PREFIX}/lib','-o',str(exe)],check=True)
manifest=json.loads((Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/inputs/raw-testset.json')).read_text())
entries={e['name']:e for e in manifest['existing_test_raws']+manifest['added_samples']['raw']}
def reproject(m,c,v,wb,before,base,model,w,core,rawpath,maximum,roi):
 pattern=np.array([int(t) for t in subprocess.check_output([str(exe),str(rawpath)],text=True).split()]).reshape(6,6)
 yy,xx=np.indices(c.shape);matches=[(dy,dx) for dy in range(6) for dx in range(6) if np.array_equal(c,pattern[(yy+dy)%6,(xx+dx)%6])]
 if not matches:raise ValueError('CFA phase mismatch')
 dy,dx=matches[0];h,width=m.shape;wb4=np.asarray([wb[0],wb[1],wb[2],wb[1]],np.float32)
 def demosaic(a):
  padded=np.pad(a,((dy,6),(dx,6)),mode='reflect').astype(np.float32)
  return native.demosaic(padded,rawpath,wb4,maximum)[dy:dy+h,dx:dx+width].copy()
 replay=demosaic(m);pred=np.take_along_axis(model,c[...,None],-1)[...,0]/np.asarray(wb)[c]
 fixed=m.copy();fixed[~v]=np.maximum(m[~v],pred[~v]);assert np.array_equal(fixed[v],m[v]);assert np.all(fixed[~v]>=m[~v])
 new=demosaic(fixed);out=base.copy();out[:]=np.where(w[...,None]==1,new,base+w[...,None]*(new-base));out[core]=base[core]
 # Rendering-only G bound, without a claim to preserve Y.
 safe,bs=bound(base,out,before,(w>0)&~core)
 diff=np.abs(replay-before);r=diff[roi]
 return safe,{'CFA_phase_padding':[dy,dx],'known_CFA_input_exact':True,'censor_lower_bound':True,'native_before_vs_saved_max_in_ROI':float(r.max()),'native_before_vs_saved_p95_in_ROI':float(np.percentile(r,95)),'G_bound':bs}
for name,box in ROIS.items():
 path=track(R/'tests/results/local-fill-gallery-v2'/name/'result.npz')
 with np.load(path) as z:d={k:z[k].copy() for k in ('new','before','valid','cfa','preserved','affected')}
 if name=='sun':
  with np.load(track(probe)) as z:
   maximum=float(z['maximum']);rawpath=Path(entries['_DSF3426']['path']);m=z['mosaic'][:,634:1146].copy();wb=z['wb'].copy();tr=z['transform'].copy();flip=int(z['flip']);ex=float(z['exposure']);y,x=map(int,z['box'][:2]);x+=634
  
  with np.load(track(R/'tests/results/sun-no-rb-comparison/linear.npz')) as z: weight=z['weight'][:,634:1146].copy()
  src=np.load(track(sun/'source-linear.npy'),mmap_mode='r')[y:y+192,x:x+512].copy();ref=np.load(track(sun/'colour-linear.npy'),mmap_mode='r')[y:y+192,x:x+512].copy(); assert np.array_equal(ref,d['new'])
 else:
  source={'sky':'IMGP1858','flower_petals':'_DSF4124','flower_leaf':'_DSF4124','room':'X-T5 Room'}[name];directory=old/source;rawpath=Path(entries[source]['path'])
  with np.load(track(R/'tests/results/highlight_recovery_v3/cache'/f'{name}.npz')) as z:
   maximum=float(z['maximum']);m=(z['mosaic'].astype(np.float32)-z['black_levels'][z['cfa']])/maximum;wb=z['wb'].copy();y,x=map(int,z['origin']);assert np.array_equal(z['cfa'],d['cfa']) and np.array_equal(~z['clipped'],d['valid'])
  info=json.loads(track(directory/'source.json').read_text());tr=np.array(info['transform']);flip=info['flip'];ex=info['exposure'];h,w=m.shape;sl=np.s_[y:y+h,x:x+w];weight=np.load(track(directory/'weight.npy'),mmap_mode='r')[sl].copy();src=np.load(track(directory/'source-linear.npy'),mmap_mode='r')[sl].copy();ref=np.load(track(directory/'green-linear.npy'),mmap_mode='r')[sl].copy();assert np.array_equal(ref,d['new'])
 h,w=m.shape;ids=orient(np.arange(h*w).reshape(h,w),flip);xx,yy,rw,rh=box;roi=np.zeros(h*w,bool);roi[ids[yy:yy+rh,xx:xx+rw]]=True;roi=roi.reshape(h,w);ys,xs=np.where(roi);pad=32;sy=slice(max(0,ys.min()-pad),min(h,ys.max()+pad+1));sx=slice(max(0,xs.min()-pad),min(w,xs.max()+pad+1));sl=np.s_[sy,sx]
 if name=='sun': sl=np.s_[:,:]
 m=m[sl];weight=weight[sl];src=src[sl];ref=ref[sl];roi=roi[sl];d={k:v[sl] for k,v in d.items()}; bounded,bs=bound(src,ref,d['before'],(weight>0)&~d['preserved']);model,meta,supp=propagate(m,d['cfa'],d['valid'],wb,d['before'],bounded,weight,d['preserved']);out,reprojection=reproject(m,d['cfa'],d['valid'],wb,d['before'],bounded,model,weight,d['preserved'],rawpath,maximum,roi);meta['raw_reprojection']=reprojection;use=roi&d['affected'];coeff=Y@tr;by=bounded@coeff
 met={}
 for key,im in [('bounded_base',bounded),('ratio',out)]:
  lum=im@coeff;hf=lum-gaussian_filter(lum,1); gy,gx=np.gradient(lum); bg=np.hypot(*np.gradient(by));grad=np.hypot(gx,gy);raw=np.take_along_axis(im,d['cfa'][...,None],-1)[...,0]-m*wb[d['cfa']];valid=d['valid']&roi
  corr=lambda a,b:float(np.corrcoef(a,b)[0,1]) if len(a)>1 and np.std(a)>0 and np.std(b)>0 else None
  v=use&(by>0)&(lum>0);met[key]={'cfa_mae_rgb':[float(np.mean(abs(raw[valid&(d['cfa']==k)]))) if (valid&(d['cfa']==k)).any() else None for k in range(3)],'Y_ratio_p10_p50_p90':np.percentile(lum[v]/by[v],[10,50,90]).tolist() if v.any() else None,'HF_rms':float(np.sqrt(np.mean(hf[use]**2))) if use.any() else None,'gradient_corr':corr(bg[use],grad[use]),'finite':bool(np.isfinite(im).all()),'min':float(im.min()),'max':float(im.max()),'above_one':int((im>1).sum())}
 changed=np.any(out!=bounded,axis=-1);folder=O/name;folder.mkdir(exist_ok=True);np.savez_compressed(folder/'result.npz',base=bounded,ratio=out,roi=roi,weight=weight,core=d['preserved']);
 for key,im in [('base',bounded),('ratio',out)]:
  image=encode(im,{'transform':tr,'exposure':ex,'flip':flip},0); mask=orient(roi,flip);iy,ix=np.where(mask);image.crop((ix.min(),iy.min(),ix.max()+1,iy.max()+1)).resize((rw*4,rh*4),Image.Resampling.NEAREST).save(folder/f'{key}-roi-400.png')
 valleys=None
 if name=='sun':
  sectors=perimeter({'base':bounded,'ratio':out},d['preserved'],tr);valleys={}
  for k,rows in sectors.items():
   vals=[]
   for bins in rows:
    for i in range(2,len(bins)-1):
     a,b,c=[bins[j]['y_median'] for j in (i-1,i,i+1)]
     if None not in (a,b,c) and min(a,b,c)>0 and b<a and b<c:vals.append(float(np.log2(min(a,c)/b)))
   valleys[k]={'count':len(vals),'max_ev':max(vals) if vals else None,'sum_ev':sum(vals)}
  (folder/'sectors.json').write_text(json.dumps(sectors,indent=2))
 results[name]={'crop_yx_yx':list(map(int,[sy.start or 0,sx.start or 0,sy.stop or h,sx.stop or w])) if name!='sun' else [0,0,h,w],'roi_affected':int(use.sum()),'bound':bs,'ratio_meta':meta,'changed':int(changed.sum()),'roi_changed':int((changed&roi).sum()),'core_changed':int((changed&d['preserved']).sum()),'outside_weight_changed':int((changed&(weight<=0)).sum()),'metrics':met,'sun_valleys':valleys,'bound_source_refined':'saved matching pair','weight':'saved'}
 print(name,results[name],flush=True)
inputs[str(P/'ratio_display.py')]=sha(P/'ratio_display.py');inputs[str(P/'hull.py')]=sha(P/'hull.py');inputs[str(Path('/Users/uniuyuni/Prototype/highlight-council-nonlocal-20261117/green-bound-field/bound.py'))]=sha('/Users/uniuyuni/Prototype/highlight-council-nonlocal-20261117/green-bound-field/bound.py');inputs[__file__]=sha(__file__)
(O/'results.json').write_text(json.dumps({'inputs':inputs,'cases':results,'limitations':'ROI plus 32 pixel halo; harmonic boundary differs from full saved frame. No ground truth. 400% uses same EV 0 per comparison.'},indent=2,allow_nan=False));(O/'output-sha256.json').write_text(json.dumps({str(p.relative_to(O)):sha(p) for p in O.rglob('*') if p.is_file()},indent=2))
