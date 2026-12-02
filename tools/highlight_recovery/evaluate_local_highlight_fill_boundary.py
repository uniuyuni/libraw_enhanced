"""Compare three simple local highlight completions using frozen CPU replay data."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import hashlib,json,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=_paths.SHADEWAVE
sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]
from local_highlight_fill import implement_local_fill
from evaluate_luminance_detail import encode
from evaluate_sun_no_rb import perimeter
from export_highlight_recovery_gallery import orient

ORIG=ROOT/'tests/results/original-sun-comparison'
SUN=ROOT/'tests/results/sun-no-rb-comparison/linear.npz'
PROBE=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz')
OUT=ROOT/'tests/results/local-highlight-fill-v2'
FONT='/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc'
Y=np.array([.2126,.7152,.0722])

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()

def main():
 paths=[ORIG/'linear.npz',ORIG/'results.json',SUN,PROBE,Path(__file__),ROOT/'scripts/local_highlight_fill.py',ROOT/'scripts/evaluate_sun_no_rb.py']
 hashes={str(p):sha(p) for p in paths};origin=json.loads((ORIG/'results.json').read_text())
 if not origin['sources_unchanged'] or not all(origin[k]['exact'] for k in ('normalized_mosaic_comparison','before_vs_sun','before_vs_ablation','off_vs_ablation_legacy')):
  raise ValueError('original full-frame replay validation failed')
 with np.load(ORIG/'linear.npz') as z:base=z['on'].copy();before=z['before'].copy()
 with np.load(SUN) as z:
  sl=np.s_[:,634:1146];valid=z['valid'][sl].copy();cfa=z['cfa'][sl].copy();mosaic=z['mosaic'][sl].copy();core=z['core'][sl].copy()
  if not np.array_equal(before,z['before'][sl]):raise ValueError('before data mismatch')
 with np.load(PROBE) as z:wb=z['wb'].copy();transform=z['transform'].copy();exposure=float(z['exposure']);flip=int(z['flip'])
 coeff=Y@transform;colour,both,maps,diag=implement_local_fill(base,before,valid,cfa,coeff,radius=3,preserve_mask=core)
 images={'original':base,'colour':colour,'colour-y':both};affected=maps['affected']
 if not np.isfinite(base).all() or any(not np.isfinite(v).all() or not np.array_equal(v[~affected],base[~affected]) for v in images.values()):raise ValueError('finite or outside-mask invariant failed')
 yerr=np.max(np.abs((colour@coeff-base@coeff)[affected])) if affected.any() else 0.
 if yerr>1e-5:raise ValueError('colour-only luminance changed')
 if any(not np.array_equal(im[core],base[core]) for im in (colour,both)):raise ValueError('protected core changed')
 if np.any(affected&core):raise ValueError('fill overlaps protected core')
 core_diff=max(float(np.max(np.abs(im[core].astype(float)-base[core]))) for im in (colour,both))
 display_core=orient(core.astype(np.uint8),flip).astype(bool)
 display_exact={}
 OUT.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(OUT/'linear.npz',**images,valid=valid,cfa=cfa,mosaic=mosaic,core=core,**maps)
 labels={'original':'① 元の処理','colour':'② 境界の色のみ','colour-y':'③ 境界の色と明るさ'}
 params={'transform':transform,'exposure':exposure,'flip':flip};font=ImageFont.truetype(FONT,17)
 for ev in (0,-2,-4,-6,-8):
  views=[]
  for name,image in images.items():
   im=encode(image,params,ev);im.save(OUT/f'{name}-{ev}.png');views.append(im)
  base_display=np.asarray(views[0]);same=all(np.array_equal(np.asarray(im)[display_core],base_display[display_core]) for im in views[1:])
  display_exact[str(ev)]=bool(same)
  if not same:raise ValueError('protected displayed pixels changed')
  if ev in (0,-6):
   w=max(im.width for im in views);h=max(im.height for im in views);panel=Image.new('RGB',(3*(w+20)+20,h+75),'#1b1d20');draw=ImageDraw.Draw(panel)
   for i,(key,im) in enumerate(zip(images,views)):
    x=20+i*(w+20);draw.text((x,12),labels[key],font=font,fill='white');panel.paste(im,(x,42))
   panel.save(OUT/f'comparison-{ev}.png')
 for key in ('expanded_invalid','changed','affected','excluded'):
  Image.fromarray(orient(np.uint8(maps[key])*255,flip)).save(OUT/f'mask-{key}.png')
 rawres={}
 for name,img in images.items():
  measured=np.take_along_axis(img,cfa[...,None],axis=-1)[...,0];res=measured-mosaic*wb[cfa];rawres[name]={}
  for k in range(3):
   r=res[valid&(cfa==k)];rawres[name][str(k)]={'count':int(r.size),'mean_abs':float(np.mean(abs(r))) if r.size else None,'bias':float(r.mean()) if r.size else None}
 sectors=perimeter(images,core,transform);valleys={}
 for name,rows in sectors.items():
  depths=[]
  for bins in rows:
   for i in range(2,len(bins)-1):
    a,b,c=(bins[j]['y_median'] for j in (i-1,i,i+1))
    if None not in (a,b,c) and min(a,b,c)>0 and b<a and b<c:depths.append(float(np.log2(min(a,c)/b)))
  valleys[name]={'count':len(depths),'max_depth_ev':max(depths) if depths else None,'sum_depth_ev':sum(depths)}
 if hashes!={str(p):sha(p) for p in paths}:raise RuntimeError('source changed')
 record={'source_sha256':hashes,'sources_unchanged':True,'full_frame_replay_verified':True,'diagnostic':diag,
         'mask_counts':{k:int(v.sum()) for k,v in maps.items()},'colour_only_max_y_error':float(yerr),
         'all_outside_exact':True,'all_finite':True,'core_count':int(core.sum()),'core_rgb_max_difference':core_diff,'core_y_max_difference':max(float(np.max(np.abs((im@coeff-base@coeff)[core]))) for im in (colour,both)),'core_display_exact_by_ev':display_exact,'ranges':{k:[float(v.min()),float(v.max())] for k,v in images.items()},
         'raw_residual_by_colour':rawres,'valley_summary':valleys,'note':'completion is a model, not measured centre truth; no centre detail generated'}
 (OUT/'results.json').write_text(json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
 (OUT/'perimeter.json').write_text(json.dumps(sectors,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
 (OUT/'index.html').write_text('''<!doctype html><html lang="ja"><meta charset="utf-8"><title>太陽の局所補完比較</title><style>body{background:#222;color:#eee;font-family:sans-serif;margin:16px}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}section h2{font-size:1.2rem;min-height:3em;margin:.83em 0}.pane{overflow:auto;max-height:72vh;background:#111}.pane img{display:block;max-width:100%;image-rendering:pixelated}select{padding:5px}</style><h1>太陽の局所補完比較</h1><p>元処理、色だけ、色と明るさを補完した３案です。中心は表示上そのまま保持し、境界だけ補完します。中心の真値は不明で、保護はRAWの高信頼性を意味しません。</p><label>露出 <select id="ev"><option>0</option><option>-2</option><option>-4</option><option selected>-6</option><option>-8</option></select> EV</label> <label>拡大 <select id="zoom"><option value="fit">全体表示</option><option value="1">100%</option><option value="4">400%</option></select></label><div class="grid"><section><h2>① 元の処理</h2><div class="pane"><img id="original"></div></section><section><h2>② 境界の色のみ</h2><div class="pane"><img id="colour"></div></section><section><h2>③ 境界の色と明るさ</h2><div class="pane"><img id="colour-y"></div></section></div><p>白は該当領域：<a href="mask-expanded_invalid.png">飽和近傍</a>・<a href="mask-changed.png">処理で変化した位置</a>・<a href="mask-affected.png">実際に補完した領域</a>・<a href="mask-excluded.png">除外領域</a></p><script>
const ev=document.getElementById('ev'),zoom=document.getElementById('zoom'),panes=[...document.querySelectorAll('.pane')],imgs=[...document.querySelectorAll('.pane img')];let syncing=false;
function size(img){if(zoom.value==='fit'){img.style.width='auto';img.style.maxWidth='100%'}else{img.style.maxWidth='none';img.style.width=(img.naturalWidth*Number(zoom.value))+'px'}}
function center(){panes.forEach(p=>{p.scrollLeft=(p.scrollWidth-p.clientWidth)/2;p.scrollTop=(p.scrollHeight-p.clientHeight)/2})}
function update(){imgs.forEach(img=>{img.onload=()=>size(img);img.src=img.id+'-'+ev.value+'.png';size(img)})}
zoom.onchange=()=>{imgs.forEach(size);if(zoom.value==='4')requestAnimationFrame(center)};
panes.forEach((p,i)=>p.addEventListener('scroll',()=>{if(syncing)return;syncing=true;panes.forEach((q,j)=>{if(i!==j){q.scrollLeft=p.scrollLeft;q.scrollTop=p.scrollTop}});requestAnimationFrame(()=>syncing=false)}));ev.onchange=update;update()
</script></html>''')

if __name__=='__main__':main()
