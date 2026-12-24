"""Matched CPU baseline and local fill study; saved full-frame baselines are immutable."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import sys,json,hashlib,gc
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, label
from PIL import Image
ROOT=_paths.SHADEWAVE;sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]
from evaluate_sun_colour_gain import prepare_cpu
from evaluate_highlight_masked_rgb import masked_recovery
from highlight_gate_trials import retain_green
from local_highlight_fill import implement_local_fill,derive_preserve_mask
from evaluate_luminance_detail import encode
from export_highlight_recovery_gallery import orient
from evaluate_local_fill_gallery import sha
VERSION = '0.1.0'
OLD=Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/highlight-green-fullframe')
SUN=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/sun-colour-gain-comparison')
MAN=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/inputs/raw-testset.json')
CACHE=ROOT/'tests/results/highlight_recovery_v3/cache';OUT=ROOT/'tests/results/local-fill-gallery-v2';Y=np.array([.2126,.7152,.0722])
CASES={'sky':'IMGP1858','flower_petals':'_DSF4124','flower_leaf':'_DSF4124','room':'X-T5 Room'}
def run_case(name,old,new,before,valid,cfa,transform,exposure,flip,origin,inputs):
 coeff=Y@transform;core=derive_preserve_mask(valid,cfa)
 colour,both,maps,diag=implement_local_fill(new,before,valid,cfa,coeff,radius=3,preserve_mask=core)
 a=maps['affected']; by=new@coeff; fy=both@coeff
 yonly=new.astype(float)*(fy/np.maximum(by,1e-20))[...,None]
 assert np.array_equal(both[~a],new[~a]) and np.array_equal(both[core],new[core]) and np.isfinite(both).all()
 folder=OUT/name;folder.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(folder/'result.npz',old=old,new=new,before=before,colour_only=colour,filled=both,y_only=yonly,valid=valid,cfa=cfa,**maps)
 params={'transform':transform,'exposure':exposure,'flip':flip}
 for k,img in [('old',old),('new',new),('colour',colour),('yonly',yonly),('filled',both)]:
  for ev in (0,-4,-6):encode(img,params,ev).save(folder/f'{k}-{ev}.png')
 for k in ('affected','excluded','preserved','display_held_boundary','outer_boundary'):
  Image.fromarray(orient(np.uint8(maps[k])*255,flip)).save(folder/f'mask-{k}.png')
 # Saturated colour count is local within radius 3, not an RGB observation.
 from scipy.ndimage import maximum_filter
 sat=np.stack([maximum_filter((~valid & (cfa==c)).astype(np.uint8),size=7) for c in range(3)],-1).sum(-1)
 depth=distance_transform_edt(a); near=distance_transform_edt(~maps['display_held_boundary']) if maps['display_held_boundary'].any() else np.full(a.shape,np.inf)
 def measure(mask):
  n=int(mask.sum())
  if not n:return {'count':0}
  out={'count':n,'sat_colours_hist':[int(np.sum(mask&(sat==i))) for i in range(4)],'valid_raw_fraction':float(valid[mask].mean()),'depth_p50_p95':np.percentile(depth[mask],[50,95]).tolist(),'held_distance_p50_p95':np.percentile(near[mask],[50,95]).tolist() if np.isfinite(near[mask]).all() else None,'y_ratio_p10_p50_p90':np.percentile(fy[mask]/np.maximum(by[mask],1e-20),[10,50,90]).tolist()}
  for k,img in [('new',new),('colour',colour),('yonly',yonly),('filled',both)]:
   rgb=img@transform.T; lum=img@coeff; mx=rgb.max(-1);mn=rgb.min(-1);satv=(mx-mn)/np.maximum(np.abs(mx),1e-8); hf=lum-gaussian_filter(lum,1)
   out[k]={'srgb_linear_saturation_median':float(np.median(satv[mask])),'y_median':float(np.median(lum[mask])),'y_high_frequency_rms':float(np.sqrt(np.mean(hf[mask]**2)))}
  return out
 # Explicit deterministic ROI around strongest change and central crop; sensor coordinates recorded.
 delta=np.max(abs(both-new),axis=-1);cy,cx=np.unravel_index(np.argmax(delta),delta.shape);r=128
 box=[max(0,int(cy)-r),max(0,int(cx)-r),min(a.shape[0],int(cy)+r),min(a.shape[1],int(cx)+r)]; roi=np.zeros(a.shape,bool);roi[box[0]:box[2],box[1]:box[3]]=True
 record={'origin_yx':list(map(int,origin)),'shape':list(a.shape),'max_change_roi_yx_yx':box,'affected':measure(a),'roi_affected':measure(a&roi),'held_anchor_count':int(maps['display_held_boundary'].sum()),'outer_anchor_count':int(maps['outer_boundary'].sum()),'components':diag['components'],'hashes':inputs,'exact_outside_and_core':True}
 (folder/'results.json').write_text(json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False));return record

def main():
 OUT.mkdir(parents=True,exist_ok=True); manifest=json.loads(MAN.read_text());entries={e['name']:e for e in manifest['existing_test_raws']+manifest.get('added_samples',{}).get('raw',[])};allresults={}
 for source in dict.fromkeys(CASES.values()):
  entry=entries[source]; d=OLD/source; paths=[d/'source-linear.npy',d/'green-linear.npy',d/'weight.npy',d/'source.json',Path(entry['path'])]; hashes={str(p):sha(p) for p in paths};assert hashes[str(paths[-1])]==entry['sha256']
  data,meta,cfa,clipped,mosaic,wb,before,current=prepare_cpu(entry);weight=np.load(d/'weight.npy',mmap_mode='r');src=np.load(d/'source-linear.npy',mmap_mode='r');green=np.load(d/'green-linear.npy',mmap_mode='r');info=json.loads((d/'source.json').read_text())
  for name,s in CASES.items():
   if s!=source:continue
   cache=CACHE/f'{name}.npz';hashes[str(cache)]=sha(cache)
   with np.load(cache) as z: y,x=map(int,z['origin']);h,w=z['rgb'].shape[:2]; assert np.array_equal(cfa[y:y+h,x:x+w],z['cfa']) and np.array_equal(clipped[y:y+h,x:x+w],z['clipped'])
   sl=np.s_[y:y+h,x:x+w]; rebuilt,_=retain_green(before[sl],current[sl],masked_recovery(before[sl],current[sl],weight[sl]),weight[sl]); diff=float(np.max(abs(rebuilt-src[sl])));print(name,'source max',diff,flush=True)
   if diff>1e-6:raise ValueError('native reconstruction mismatch')
   allresults[name]=run_case(name,current[sl].copy(),green[sl].copy(),before[sl].copy(),~clipped[sl],cfa[sl],np.array(info['transform']),float(info['exposure']),int(info['flip']),(y,x),hashes.copy());allresults[name]['source_reconstruction_max_abs']=diff
  del data,meta,cfa,clipped,mosaic,wb,before,current,weight,src,green;gc.collect()
 # Sun already has bridge before in original-sun-comparison; position verified in its results.json.
 probe=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz');orig=ROOT/'tests/results/original-sun-comparison/linear.npz';sd=ROOT/'tests/results/sun-no-rb-comparison/linear.npz';meta=ROOT/'tests/results/original-sun-comparison/results.json';paths=[probe,orig,sd,meta,SUN/'colour-linear.npy',SUN/'source-linear.npy',SUN/'results.json'];hs={str(p):sha(p) for p in paths}
 with np.load(probe) as p,np.load(orig) as o,np.load(sd) as d:
  sl=np.s_[:,634:1146]; y,x=map(int,p['box'][:2]); x+=634; new=np.load(SUN/'colour-linear.npy',mmap_mode='r')[y:y+192,x:x+512].copy()
  allresults['sun']=run_case('sun',o['on'].copy(),new,o['before'].copy(),d['valid'][sl].copy(),d['cfa'][sl].copy(),p['transform'].copy(),float(p['exposure']),int(p['flip']),(y,x),hs)
 (OUT/'results.json').write_text(json.dumps({'cases':allresults},indent=2,ensure_ascii=False,allow_nan=False))
 (OUT/'index.html').write_text('''<!doctype html><meta charset="utf-8"><title>同一基準の比較</title><style>body{background:#222;color:white;font:15px sans-serif}.grid{display:flex;gap:8px}.pane{overflow:auto;width:50%;height:75vh}.pane img{display:block;image-rendering:pixelated}</style><h1>同一基準の比較</h1><p>G保持基準に同じ局所補完を追加した比較。色のみ・明るさのみも選べます。補完前の基準と、補完後を左右で比較してください。参考復元は太陽のみ白均しON、他は白均しOFFで、前回ギャラリーの元ONとは異なります。</p><select id="c"><option value="sun">太陽3426</option><option value="sky">空・屋根</option><option value="flower_petals">花びら</option><option value="flower_leaf">葉</option><option value="room">室内カーテン</option></select><select id="l"></select><select id="r"></select><select id="e"><option>0</option><option>-4</option><option selected>-6</option></select><select id="z"><option value="fit">全体</option><option value="1">100%</option><option value="4">400%</option></select><div class="grid"><div class="pane"><img></div><div class="pane"><img></div></div><script>let c=document.querySelector('#c'),l=document.querySelector('#l'),r=document.querySelector('#r'),e=document.querySelector('#e'),z=document.querySelector('#z'),imgs=[...document.querySelectorAll('img')],panes=[...document.querySelectorAll('.pane')];for(let s of [l,r])for(let t of ['old','new','filled','colour','yonly'])s.add(new Option(({old:'参考復元（説明参照）',new:'G保持基準',filled:'G保持＋色と明るさ補完',colour:'G保持＋色のみ補完',yonly:'G保持＋明るさのみ補完'})[t],t));l.value='new';r.value='filled';function u(){imgs.forEach((im,i)=>{im.onload=()=>{im.style.width=z.value==='fit'?'100%':im.naturalWidth*Number(z.value)+'px'};im.src=c.value+'/'+(i?r.value:l.value)+'-'+e.value+'.png'})}for(let s of [c,l,r,e,z])s.onchange=u;let busy=false;panes.forEach((p,i)=>p.onscroll=()=>{if(busy)return;busy=true;panes[1-i].scrollLeft=p.scrollLeft;panes[1-i].scrollTop=p.scrollTop;requestAnimationFrame(()=>busy=false)});u()</script>''')
if __name__=='__main__':main()
