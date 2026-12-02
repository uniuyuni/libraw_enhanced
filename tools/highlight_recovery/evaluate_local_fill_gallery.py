"""CPU-only gallery using saved full-frame decode crops and one fixed fill policy."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image
ROOT=_paths.SHADEWAVE
sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]
import libraw_enhanced as lre
from local_highlight_fill import implement_local_fill,derive_preserve_mask
from evaluate_highlight_recovery import camera_to_srgb
from evaluate_luminance_detail import encode
from export_highlight_recovery_gallery import orient

BASE=ROOT/'tests/results/highlight_recovery_v3/cache'
MANIFEST=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/inputs/raw-testset.json')
SUN=ROOT/'tests/results/original-sun-comparison/linear.npz'
SUNDATA=ROOT/'tests/results/sun-no-rb-comparison/linear.npz'
SUNV2=ROOT/'tests/results/local-highlight-fill-v2/linear.npz'
PROBE=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz')
OUT=ROOT/'tests/results/local-fill-gallery-v1'
Y=np.array([.2126,.7152,.0722])
CASES={'sky':'IMGP1858','flower_petals':'_DSF4124','flower_leaf':'_DSF4124','magenta':'_DSF4164','fireworks':'_DSF5719','room':'X-T5 Room'}

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(1024*1024),b''):h.update(x)
 return h.hexdigest()

def process(name,base,before,mosaic,cfa,valid,wb,transform,exposure,flip,expected=None):
 coeff=Y@transform;preserved=derive_preserve_mask(valid,cfa)
 colour,filled,maps,diag=implement_local_fill(base,before,valid,cfa,coeff,radius=3,preserve_mask=preserved)
 affected=maps['affected']
 if expected is not None and (not np.array_equal(preserved,expected['core']) or not np.array_equal(filled,expected['colour-y'])):raise ValueError('sun control differs from approved v2')
 if not np.isfinite(filled).all() or not np.array_equal(filled[~affected],base[~affected]) or not np.array_equal(filled[preserved],base[preserved]):raise ValueError('invariant failed')
 folder=OUT/name;folder.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(folder/'result.npz',original=base,filled=filled,affected=affected,preserved=preserved,excluded=maps['excluded'],expanded_invalid=maps['expanded_invalid'],changed=maps['changed'])
 params={'transform':transform,'exposure':float(exposure),'flip':int(flip)}
 for key,img in [('original',base),('filled',filled)]:
  for ev in (0,-2,-4,-6):encode(img,params,ev).save(folder/f'{key}-{ev}.png')
 for key in ('affected','excluded','expanded_invalid','changed'):
  Image.fromarray(orient(np.uint8(maps[key])*255,int(flip))).save(folder/f'mask-{key}.png')
 delta=np.max(np.abs(filled.astype(float)-base.astype(float)),axis=-1)
 diff=np.uint8(np.clip(delta/max(float(delta.max()),1e-12),0,1)*255)
 Image.fromarray(orient(diff,int(flip))).save(folder/'difference.png')
 residual={}
 for key,img in [('original',base),('filled',filled)]:
  own=np.take_along_axis(img,cfa[...,None],axis=-1)[...,0];err=own-mosaic*wb[cfa];residual[key]={}
  for c in range(3):
   a=err[valid&(cfa==c)];residual[key][str(c)]={'count':int(a.size),'mean_abs':float(np.mean(np.abs(a))) if a.size else None,'bias':float(a.mean()) if a.size else None}
 by=base@coeff;fy=filled@coeff;bh=by-gaussian_filter(by,1);fh=fy-gaussian_filter(fy,1)
 info={'shape':list(valid.shape),'flip':int(flip),'exposure':float(exposure),'affected':int(affected.sum()),'preserved':int(preserved.sum()),'excluded':int(maps['excluded'].sum()),
       'component_diagnostics':diag['components'],'outside_exact':True,'preserved_exact':True,'finite':True,
       'range_original':[float(base.min()),float(base.max())],'range_filled':[float(filled.min()),float(filled.max())],
       'raw_residual':residual,'affected_y_high_frequency_rms_original':float(np.sqrt(np.mean(bh[affected]**2))) if affected.any() else None,
       'affected_y_high_frequency_rms_filled':float(np.sqrt(np.mean(fh[affected]**2))) if affected.any() else None,
       'sun_control_exact':True if expected is not None else None}
 return info

def main():
 manifest=json.loads(MANIFEST.read_text());entries=manifest['existing_test_raws']+manifest.get('added_samples',{}).get('raw',[])
 byname={e['name']:e for e in entries};hashes={str(p):sha(p) for p in (MANIFEST,SUN,SUNDATA,SUNV2,PROBE,Path(__file__),ROOT/'scripts/local_highlight_fill.py',ROOT/'scripts/evaluate_highlight_recovery.py')}
 OUT.mkdir(parents=True,exist_ok=True);results={};metadata={}
 with np.load(SUN) as z,np.load(SUNDATA) as d,np.load(SUNV2) as prior,np.load(PROBE) as p:
  sl=np.s_[:,634:1146];results['sun']=process('sun',z['on'].copy(),z['before'].copy(),d['mosaic'][sl].copy(),d['cfa'][sl].copy(),d['valid'][sl].copy(),p['wb'].copy(),p['transform'].copy(),float(p['exposure']),int(p['flip']),{'core':prior['core'].copy(),'colour-y':prior['colour-y'].copy()})
 for name,source in CASES.items():
  entry=byname.get(source)
  if entry:
   path=Path(entry['path']);h=sha(path)
   if h!=entry['sha256']:raise ValueError(f'{source} RAW hash mismatch')
   hashes[str(path)]=h
   if source not in metadata:metadata[source]=lre.read_sensor_metadata(str(path))['geometry']
   flip=metadata[source]['flip'];orientation_state='native metadata verified'
  else:
   oldmeta=BASE/f'{source}.json';hashes[str(oldmeta)]=sha(oldmeta)
   path=Path(json.loads(oldmeta.read_text())['source']);flip=0;orientation_state='unverified; sensor coordinates shown; source unavailable'
  cache=BASE/f'{name}.npz';hashes[str(cache)]=sha(cache)
  with np.load(cache) as z:
   cfa=z['cfa'];mosaic=(z['mosaic'].astype(np.float32)-z['black_levels'][cfa])/float(z['maximum']);transform=camera_to_srgb(z['matrix']);exposure=.7/max(float(np.percentile((z['rgb']@transform.T)[...,1],90)),1e-6)
   results[name]=process(name,z['current'],z['rgb'],mosaic,cfa,~z['clipped'],z['wb'],transform,exposure,flip)
  results[name]['orientation_state']=orientation_state;results[name]['source_verified']=entry is not None;results[name]['source_id']=source;results[name]['source_path']=str(path);results[name]['cache_sha256']=hashes[str(cache)]
  print(name,results[name]['affected'],results[name]['excluded'],flush=True)
 if hashes!={p:sha(Path(p)) for p in hashes}:raise RuntimeError('input changed')
 (OUT/'results.json').write_text(json.dumps({'source_sha256':hashes,'source_unchanged':True,'policy':'fixed radius 3; preserved cores; excluded edge components unchanged','cases':results},indent=2,ensure_ascii=False,allow_nan=False)+'\n')
 with (OUT/'summary.csv').open('w',newline='') as f:
  writer=csv.writer(f);writer.writerow(['case','source_id','affected','preserved','excluded','component_status']);
  for name,v in results.items():writer.writerow([name,v.get('source_id','_DSF3426'),v['affected'],v['preserved'],v['excluded'],'; '.join(c['status'] for c in v['component_diagnostics'])])
 (OUT/'index.html').write_text('''<!doctype html><html lang="ja"><meta charset="utf-8"><title>境界補完の比較</title><style>body{background:#222;color:#eee;font-family:sans-serif;margin:16px}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}.pane{overflow:auto;height:70vh;background:#111}.pane img{display:block;image-rendering:pixelated}h2{font-size:1.2rem;min-height:2em}select{padding:5px}</style><h1>境界補完の比較</h1><p>① 元の処理と、③ 境界の色・明るさを補完した画像です。中心は表示上保持し、真値や高い信頼性を意味しません。画像端に接した対象は除外して元のままです。</p><select id="case"><option value="sun">太陽（確認用）</option><option value="sky">空・K-70</option><option value="flower_petals">花びら</option><option value="flower_leaf">葉</option><option value="magenta">マゼンタ（向き未確認）</option><option value="fireworks">花火（向き未確認）</option><option value="room">室内</option></select><label>露出 <select id="ev"><option>0</option><option>-2</option><option>-4</option><option selected>-6</option></select>EV</label><select id="zoom"><option value="fit">全体表示</option><option value="1">100%</option><option value="4">400%</option></select><div class="grid"><section><h2>① 元の処理</h2><div class="pane"><img id="original"></div></section><section><h2>③ 境界の色と明るさ</h2><div class="pane"><img id="filled"></div></section></div><p>白：<a id="aff">補完領域</a>・<a id="exc">除外領域</a>・<a id="dif">差分（各画像の最大差で表示）</a></p><script>const panes=[...document.querySelectorAll('.pane')],imgs=[...document.querySelectorAll('.pane img')],c=document.querySelector('#case'),ev=document.querySelector('#ev'),z=document.querySelector('#zoom');let busy=false;function size(i){if(z.value==='fit'){i.style.width='auto';i.style.maxWidth='100%'}else{i.style.maxWidth='none';i.style.width=i.naturalWidth*Number(z.value)+'px'}}function update(){imgs.forEach(i=>{i.onload=()=>size(i);i.src=c.value+'/'+i.id+'-'+ev.value+'.png';size(i)});aff.href=c.value+'/mask-affected.png';exc.href=c.value+'/mask-excluded.png';dif.href=c.value+'/difference.png'}z.onchange=()=>{imgs.forEach(size);if(z.value==='4')requestAnimationFrame(()=>panes.forEach(p=>{p.scrollLeft=(p.scrollWidth-p.clientWidth)/2;p.scrollTop=(p.scrollHeight-p.clientHeight)/2}))};panes.forEach((p,i)=>p.onscroll=()=>{if(busy)return;busy=true;let q=panes[1-i];q.scrollLeft=p.scrollLeft;q.scrollTop=p.scrollTop;requestAnimationFrame(()=>busy=false)});c.onchange=ev.onchange=update;update()</script></html>''')

if __name__=='__main__':main()
