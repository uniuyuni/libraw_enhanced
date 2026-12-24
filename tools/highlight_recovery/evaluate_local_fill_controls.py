"""CPU diagnostic controls on immutable matched-fill crops; no RAW decode."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import json,sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, label, find_objects, distance_transform_edt, binary_dilation
from PIL import Image,ImageDraw
ROOT=_paths.SHADEWAVE;sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]
from evaluate_local_fill_gallery import sha
from evaluate_luminance_detail import encode
from export_highlight_recovery_gallery import orient
from analyze_matched_local_fill import ROIS
VERSION='0.1.0'
V=ROOT/'tests/results/local-fill-gallery-v2';OUT=ROOT/'tests/results/local-fill-controls-v1';Y=np.array([.2126,.7152,.0722]); sources={'sky':'IMGP1858','flower_petals':'_DSF4124','flower_leaf':'_DSF4124','room':'X-T5 Room'}
def main():
 OUT.mkdir(parents=True,exist_ok=True); summary={}; hashes={}; panels=[]
 for case,box in ROIS.items():
  path=V/case/'result.npz'; hashes[str(path)]=sha(path)
  if case=='sun':
   meta=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz');hashes[str(meta)]=sha(meta)
   with np.load(meta) as p: transform=p['transform'].copy();flip=int(p['flip']);exposure=float(p['exposure'])
  else:
   meta=Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/highlight-green-fullframe')/sources[case]/'source.json'; hashes[str(meta)]=sha(meta);info=json.loads(meta.read_text());transform=np.array(info['transform']);flip=info['flip'];exposure=info['exposure']
  coeff=Y@transform
  with np.load(path) as z: base=z['new'].copy(); filled=z['filled'].copy(); colour=z['colour_only'].copy(); affected=z['affected'].copy(); core=z['preserved'].copy(); expanded=z['expanded_invalid'].copy()
  by=base@coeff;fy=filled@coeff; ok=affected & np.isfinite(by)&np.isfinite(fy)&(by>0)&(fy>0)&np.all(np.isfinite(base),axis=-1)&np.all(base>0,axis=-1)
  gain=np.zeros(by.shape);gain[ok]=np.log(fy[ok]/by[ok]);gain=gaussian_filter(gain,3); scale=np.ones(by.shape);scale[ok]=np.exp(gain[ok])
  lum=base.astype(float)*scale[...,None];col=base.astype(float).copy();col[ok]=colour[ok]*scale[ok,None]
  labs,n=label(expanded,np.ones((3,3),bool)); distances=np.full(by.shape,np.inf); 
  for i,sl in enumerate(find_objects(labs),1):
   if sl is None: continue
   component=labs[sl]==i; held=component & core[sl]
   if not held.any():continue
   d=distance_transform_edt(~held);distances[sl][component]=d[component]
  variants={'new':base,'filled':filled,'detail_y':lum,'detail_colour':col}
  for width in (8,16,32):
   gate=affected & (distances<=width); x=base.astype(float).copy();x[gate]=filled[gate];variants[f'band{width}']=x
  valleys=None
  if case=='sun':
   from evaluate_sun_no_rb import perimeter
   sectors=perimeter(variants,core,transform);valleys={}
   for name,rows in sectors.items():
    depths=[]
    for bins in rows:
     for i in range(2,len(bins)-1):
      a,b,c=(bins[j]['y_median'] for j in (i-1,i,i+1))
      if None not in (a,b,c) and min(a,b,c)>0 and b<a and b<c: depths.append(float(np.log2(min(a,c)/b)))
    valleys[name]={'count':len(depths),'max_depth_ev':max(depths) if depths else None,'sum_depth_ev':sum(depths)}
  folder=OUT/case;folder.mkdir(exist_ok=True)
  x,y,w,h=box; display=orient(np.arange(affected.size).reshape(affected.shape),flip);roi=np.zeros(affected.size,bool);roi[display[y:y+h,x:x+w].ravel()]=True;roi=roi.reshape(affected.shape);use=roi&affected
  def corr(a,b):
   if len(a)<2 or np.std(a)==0 or np.std(b)==0:return None
   return float(np.corrcoef(a,b)[0,1])
  hbase=by-gaussian_filter(by,1);gy,gx=np.gradient(by);gb=np.hypot(gx,gy); metrics={}
  for name,img in variants.items():
   assert np.isfinite(img).all() and np.array_equal(img[~affected],base[~affected]) and np.array_equal(img[core],base[core])
   lumv=img@coeff;hf=lumv-gaussian_filter(lumv,1);ygrad,xgrad=np.gradient(lumv);grad=np.hypot(xgrad,ygrad); change=np.any(img!=base,axis=-1); valid=use & (by>0)&(lumv>0); rgb=(img-base)@transform.T
   m={'changed_pixels':int(change.sum()),'coverage_of_affected':float((change&affected).sum()/max(affected.sum(),1)),'roi_changed_pixels':int((change&use).sum()),'roi_Y_ratio_p10_p50_p90':np.percentile(lumv[valid]/by[valid],[10,50,90]).tolist() if valid.any() else None,'roi_HF_rms':float(np.sqrt(np.mean(hf[use]**2))),'roi_HF_correlation':corr(hbase[use],hf[use]),'roi_gradient_correlation':corr(gb[use],grad[use]),'roi_linear_srgb_delta_rms':float(np.sqrt(np.mean(rgb[use]**2)))}
   if name.startswith('band'):
    edge=binary_dilation(change)&~change; edge &= affected
    # Excess gradient introduced at the gate, relative to baseline.
    m['gate_edge_count']=int(edge.sum());m['gate_gradient_increase_p95']=float(np.percentile((grad-gb)[edge],95)) if edge.any() else None
   metrics[name]=m
   for ev in (0,-4,-6):encode(img,{'transform':transform,'exposure':exposure,'flip':flip},ev).save(folder/f'{name}-{ev}.png')
   preview=Image.open(folder/f'{name}-0.png').convert('RGB').crop((x,y,x+w,y+h)).resize((w*4,h*4),Image.Resampling.NEAREST);preview.save(folder/f'{name}-roi-400.png');preview.thumbnail((600,600));panels.append((case,name,preview.copy()))
  np.savez_compressed(folder/'result.npz',**{k:v for k,v in variants.items() if k not in ('new','filled')},same_component_core_distance=distances,valid_gain=ok)
  summary[case]={'display_roi_xywh':box,'affected_roi_pixels':int(use.sum()),'affected_pixels':int(affected.sum()),'gain_valid_pixels':int(ok.sum()),'components_without_core_affected':int((affected & ~np.isfinite(distances)).sum()),'metrics':metrics,'sun_valleys':valleys}
  print(case,flush=True)
 if any(sha(Path(p))!=h for p,h in hashes.items()):raise RuntimeError('input changed')
 (OUT/'results.json').write_text(json.dumps({'version':VERSION,'script_sha256':sha(Path(__file__)),'input_sha256':hashes,'source_unchanged':True,'cases':summary},indent=2,ensure_ascii=False,allow_nan=False))
 for case in ROIS:
  pp=[p for p in panels if p[0]==case];canvas=Image.new('RGB',(600*len(pp),640),(25,25,25));draw=ImageDraw.Draw(canvas)
  for i,(_,name,img) in enumerate(pp):canvas.paste(img,(600*i,30));draw.text((600*i+5,5),name,fill='white')
  canvas.save(OUT/case/'roi-overview.png')
 (OUT/'index.html').write_text((ROOT/'scripts/local_fill_controls_viewer.html').read_text())
if __name__=='__main__':main()
