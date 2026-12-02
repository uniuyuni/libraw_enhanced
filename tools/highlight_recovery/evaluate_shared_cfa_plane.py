"""Fixed synthetic 24x24 affine-CFA shared-field pilot; CPU only."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
from shared_cfa_plane import fit,VERSION
from highlight_trial_native import demosaic
from evaluate_highlight_recovery import sensor_metadata

OUT=(_paths.SHADEWAVE / 'tests/results/shared-cfa-plane-pilot-v2')
RAW=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/inputs/highlight recovery/_DSF3426.RAF')
CACHED=(_paths.SHADEWAVE / 'tests/results/no-rb-synthetic/true_magenta.npz'); Y=np.array([.2126,.7152,.0722])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(a):
 a=np.asarray(a); return None if not a.size else {'mae':float(np.mean(abs(a))),'p95':float(np.quantile(abs(a),.95)),'max':float(np.max(abs(a)))}
def main():
 OUT.mkdir(parents=True,exist_ok=False); inputs={str(p):sha(p) for p in (RAW,CACHED)}; meta=sensor_metadata(RAW)
 yy,xx=np.indices((24,24)); u=(xx-11.5)/23; v=(yy-11.5)/23; pattern=np.asarray(meta['raw_pattern']); cfa=pattern[(yy+meta['top_margin'])%6,(xx+meta['left_margin'])%6]
 with np.load(CACHED) as f: assert np.array_equal(cfa,f['cfa'][:24,:24])
 warm=np.stack([.93+.35*u+.16*v,.84+.26*u+.13*v,.77+.34*u+.20*v],-1)
 magenta=np.stack([.95+.36*u+.14*v,.74+.20*u+.10*v,.93+.33*u+.18*v],-1)
 boundary=warm.copy(); boundary[xx>=12]=magenta[xx>=12]
 failure=warm.copy(); failure[...,2]=1.2
 scenes={'warm_exact':(warm,0.),'magenta_exact':(magenta,0.),'warm_noise':(warm,.01),'magenta_noise':(magenta,.01),'colour_boundary':(boundary,0.),'rank_failure':(failure,0.)}
 rng=np.random.default_rng(742); report={'version':VERSION,'inputs_sha256':inputs,'code_sha256':{str(p):sha(p) for p in (Path(__file__),Path('scripts/shared_cfa_plane.py'))},'metadata':meta,'noise_seed':742,'noise_sigma':.01,'scenes':{}}
 for name,(truth,sigma) in scenes.items():
  raw=np.take_along_axis(truth,cfa[...,None],-1)[...,0]; noisy=raw+rng.normal(0,sigma,raw.shape); valid=noisy<1; mosaic=np.minimum(noisy,1)
  fullsat=np.all(truth>=1,axis=-1); domain=~fullsat; boundarymask=binary_dilation(~valid,iterations=8)&domain
  baseline=demosaic(raw.astype(np.float32),RAW,np.ones(4,np.float32),1.).astype(float)
  folder=OUT/name; folder.mkdir(); arrays={'truth':truth,'raw_unclipped':raw,'raw_noisy_unclipped':noisy,'mosaic':mosaic,'cfa':cfa,'valid':valid,'baseline_unclipped_demosaic':baseline,'domain':domain,'boundary':boundarymask}; rec={'truth_sha256':hashlib.sha256(np.ascontiguousarray(truth).tobytes()).hexdigest(),'valid':int(valid.sum()),'clipped':int((~valid).sum()),'fullsat':int(fullsat.sum()),'folds':[]}; report['scenes'][name]=rec
  def metrics(pred,mask):
   if not mask.any() or not np.isfinite(pred).all():return None
   py=pred@Y; ty=truth@Y; direction=mask&(py>1e-8)&(ty>1e-8)
   return {'rgb':stats((pred-truth)[mask]),'y':stats((py-ty)[mask]),'chroma_direction':stats(pred[direction]/py[direction,None]-truth[direction]/ty[direction,None]),'phase_rgb_mae':[[stats((pred-truth)[i::6,j::6][mask[i::6,j::6]]) for j in range(6)] for i in range(6)]}
  rec['unclipped_demosaic']={'domain':metrics(baseline,domain),'boundary':metrics(baseline,boundarymask)}
  for fold in range(2):
   tile=(yy//6+xx//6)%2; training=valid&(tile==fold); heldout=valid&(tile!=fold); pred,info=fit(mosaic,cfa,training); arrays.update({f'fold{fold}_training':training,f'fold{fold}_heldout':heldout,f'fold{fold}_prediction':pred,f'fold{fold}_coefficients':info['coefficients']})
   available=np.isfinite(pred).all(); pred_cfa=np.take_along_axis(pred,cfa[...,None],-1)[...,0]; ranges=[]
   for c in range(3):
    observed=mosaic[training&(cfa==c)]; p=pred[...,c][domain]; ranges.append(None if not observed.size or not np.isfinite(p).all() else {'observed_min':float(observed.min()),'observed_max':float(observed.max()),'outside_count':int(((p<observed.min())|(p>observed.max())).sum()),'maximum_outside':float(np.maximum(np.maximum(observed.min()-p,p-observed.max()),0).max())})
   rec['folds'].append({'rank':info['rank'],'singular_values':info['singular_values'],'train_by_colour':[int((training&(cfa==c)).sum()) for c in range(3)],'heldout_by_colour':[int((heldout&(cfa==c)).sum()) for c in range(3)],'available':bool(available),'heldout_cfa_error':stats((pred_cfa-mosaic)[heldout]) if available else None,'heldout_cfa_error_by_phase':[[stats((pred_cfa-mosaic)[i::6,j::6][heldout[i::6,j::6]]) if available else None for j in range(6)] for i in range(6)],'negative_components':int((pred<0).sum()) if available else None,'observed_value_extrapolation':ranges,'domain':metrics(pred,domain),'boundary':metrics(pred,boundarymask)})
   if available: save_images(folder,f'fold{fold}',pred)
  save_images(folder,'truth',truth);save_images(folder,'baseline',baseline);np.savez_compressed(folder/'diagnostic.npz',**arrays)
 if inputs!={str(p):sha(p) for p in (RAW,CACHED)}: raise RuntimeError('input changed')
 (OUT/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False));(OUT/'index.html').write_text(PAGE)
def save_images(folder,name,rgb):
 for ev in (0,-2):
  for kind in ('color','gray'):
   x=rgb if kind=='color' else np.repeat((rgb@Y)[...,None],3,-1);x=np.clip(x*2.**ev,0,1);x=np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055);Image.fromarray(np.uint8(np.rint(x*255))).save(folder/f'{name}-{kind}-{ev}.png')
PAGE='''<!doctype html><html lang="ja"><meta charset="utf-8"><title>共有一次場の合成診断</title><style>body{background:#222;color:#eee;font:15px system-ui}select{margin:5px;padding:5px}.pair{display:grid;grid-template-columns:1fr 1fr}.pane{height:76vh;overflow:auto}img{image-rendering:pixelated}</style><h1>共有一次RGB場：合成パッチ診断</h1><p>左は解析真値、右は学習した共有場または未クリップRAWのデモザイク。24×24画素の固定試験で、実写復元ではありません。推定不能の場合は画像を生成しません。</p><select id="s"><option value="warm_exact">暖色・ノイズなし</option><option value="magenta_exact">マゼンタ・ノイズなし</option><option value="warm_noise">暖色・ノイズあり</option><option value="magenta_noise">マゼンタ・ノイズあり</option><option value="colour_boundary">色境界</option><option value="rank_failure">ランク不足</option></select><select id="f"><option value="fold0">共有場：分割0</option><option value="fold1">共有場：分割1</option><option value="baseline">未クリップデモザイク</option></select><select id="k"><option value="color">カラー</option><option value="gray">輝度</option></select><select id="e"><option>0</option><option>-2</option></select><select id="z"><option value="8">800%</option><option value="16">1600%</option><option value="32">3200%</option></select><div class="pair"><div class="pane"><img></div><div class="pane"><span id="unavailable" hidden>Bの有効観測不足・推定不能</span><img></div></div><script>let s=document.querySelector('#s'),f=document.querySelector('#f'),k=document.querySelector('#k'),e=document.querySelector('#e'),z=document.querySelector('#z'),im=[...document.images];let notice=document.querySelector('#unavailable'), panes=[...document.querySelectorAll('.pane')];function update(){let unavailable=s.value==='rank_failure'&&f.value!=='baseline';notice.hidden=!unavailable;im[1].hidden=unavailable;im.forEach((v,i)=>{if(i&&unavailable)return;v.src=s.value+'/'+(i?f.value:'truth')+'-'+k.value+'-'+e.value+'.png';v.style.width=24*+z.value+'px'})}[s,f,k,e,z].forEach(x=>x.onchange=update);let busy=false;panes.forEach(p=>p.onscroll=()=>{if(busy)return;busy=true;panes.filter(q=>q!==p).forEach(q=>{q.scrollTop=p.scrollTop;q.scrollLeft=p.scrollLeft});requestAnimationFrame(()=>busy=false)});update()</script></html>'''
if __name__=='__main__':main()
