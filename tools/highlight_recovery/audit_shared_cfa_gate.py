"""Additive audit of frozen CFA gate results; no calibration or decisions changed."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import ConvexHull,QhullError

OUT=(_paths.SHADEWAVE / 'tests/results/shared-cfa-gate')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def convex_support(points,targets):
 """Exact polygon distance in pixels; no support for an absent/degenerate hull."""
 points=np.asarray(points,dtype=float);targets=np.asarray(targets,dtype=float)
 shape=targets.shape[:-1]
 try:
  hull=ConvexHull(points); vertices=points[hull.vertices]; edges=np.roll(vertices,-1,axis=0)-vertices
  inside=np.all(targets@hull.equations[:,:2].T+hull.equations[:,2]<=1e-12,axis=-1)
  delta=targets[...,None,:]-vertices; t=np.clip((delta*edges).sum(-1)/(edges*edges).sum(-1),0,1)
  distance=np.min(np.linalg.norm(delta-t[...,None]*edges,axis=-1),axis=-1); return inside,np.where(inside,0.,distance)
 except (QhullError,ValueError):return np.zeros(shape,bool),np.full(shape,np.nan)

def main():
 data=json.loads((OUT/'results.json').read_text()); manifest=json.loads((OUT/'manifest.json').read_text()); threshold=json.loads((OUT/'threshold.json').read_text())
 assert sha(OUT/'manifest.json')==data['manifest_sha256']==threshold['manifest_sha256'] and sha(OUT/'threshold.json')==data['threshold_sha256']
 saved_page=OUT/'index-before-audit.html'; saved_page.write_bytes((OUT/'index.html').read_bytes())
 groups={}; entries=[]; yy,xx=np.indices((24,24)); coords=np.stack([xx,yy],-1); (OUT/'audit').mkdir(exist_ok=False); (OUT/'audit-images').mkdir(exist_ok=False)
 for rec in data['patches']:
  with np.load(OUT/'patches'/f"{rec['id']}.npz") as z: d={k:z[k] for k in z.files}
  cfa=d['cfa']; mosaic=d['mosaic']; valid=d['valid']; training=d['training']; true=d['truth']; noisy_clipped=mosaic>=1
  inside=np.zeros((2,3,24,24),bool); distance=np.empty((2,3,24,24))
  for f in range(2):
   for c in range(3): inside[f,c],distance[f,c]=convex_support(coords[training[f]&(cfa==c)],coords)
  joint=np.all(inside,axis=(0,1)); assert np.array_equal(joint,d['support'])
  observed=[int((noisy_clipped&(cfa==c)).sum()) for c in range(3)]; observed_trusted=[int((noisy_clipped&(cfa==c)&d['trusted']).sum()) for c in range(3)]
  unsupported=[int((~valid&~noisy_clipped&(cfa==c)).sum()) for c in range(3)]
  scene=rec['scene']; g=groups.setdefault(scene,{'cases':0,'observed_clipped_by_colour':[0,0,0],'trusted_observed_clipped_by_colour':[0,0,0],'invalid_nonclipped_by_colour':[0,0,0]});g['cases']+=1
  for c in range(3):
   g['observed_clipped_by_colour'][c]+=observed[c];g['trusted_observed_clipped_by_colour'][c]+=observed_trusted[c];g['invalid_nonclipped_by_colour'][c]+=unsupported[c]
  # hidden-bump raw_noiseless is rederived from modified truth; frozen NPZ never stored that field.
  derived=np.take_along_axis(true,cfa[...,None],-1)[...,0]
  np.savez_compressed(OUT/'audit'/f"{rec['id']}.npz",hull_inside=inside,hull_distance_pixels=distance,raw_noiseless_derived=derived)
  key=scene+'-'+('pass' if rec['passed'] else 'reject')
  if not any(e['key']==key for e in entries):
   available=np.isfinite(d['prediction']).all(); keydir=OUT/'audit-images';
   def rgbimage(arr):
    x=np.clip(arr*.5,0,1); x=np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055);return Image.fromarray(np.uint8(np.rint(x*255)))
   rgbimage(true).save(keydir/f'{key}-truth.png')
   if available: rgbimage(d['prediction'][0]).save(keydir/f'{key}-pred.png')
   for name,mask in [('trusted',d['trusted']),('support',d['support'])]:Image.fromarray(np.uint8(mask)*255).save(keydir/f'{key}-{name}.png')
   entries.append({'key':key,'id':rec['id'],'scene':scene,'passed':rec['passed'],'score':rec['score'],'trusted':rec['trusted_count'],'available':bool(available)})
 record={'original_manifest_sha256':sha(OUT/'manifest.json'),'original_threshold_sha256':sha(OUT/'threshold.json'),'original_results_sha256':sha(OUT/'results.json'),'original_page_sha256':sha(saved_page),'audit_script_sha256':sha(Path(__file__)),'groups':groups,'hidden_raw_note':'hidden_bump raw_noiseless was stale only in the transient generator dictionary; it was not stored or used by the gate, manifest or score. raw_noiseless_derived now uses its modified truth.','policy':'Additive audit only; original scores, threshold, predictions and masks unchanged.'}
 (OUT/'audit-results.json').write_text(json.dumps(record,indent=2)); (OUT/'index.html').write_text(viewer(entries,threshold['threshold']))

def viewer(entries,threshold):
 labels={'affine_warm':'一次・暖色','affine_magenta':'一次・マゼンタ','curvature':'滑らかな曲率','colour_boundary':'真の色境界','biased_support':'偏った支持','rank_failure':'B観測不足','hidden_base':'同一観測・一次真値','hidden_bump':'同一観測・隆起真値'}
 for e in entries:e['label']=labels[e['scene']]+'・'+('通過' if e['passed'] else '不通過')
 return '''<!doctype html><html lang="ja"><meta charset="utf-8"><title>共有CFA場の判定診断</title><style>body{background:#222;color:#eee;font:15px system-ui}select{padding:6px}.pair{display:grid;grid-template-columns:1fr 1fr}.pane{overflow:auto;height:70vh}img{width:384px;image-rendering:pixelated}</style><h1>共有CFA場：合成ゲート</h1><p>左は解析真値、右は選択した予測かマスク。白は条件を満たす画素です。パッチ通過は個々の画素の利用可否と別です。</p><select id="scene"></select><select id="kind"><option value="pred">右：共有場予測</option><option value="trusted">右：暫定利用可マスク</option><option value="support">右：6つの凸包の共通支持</option></select><select id="zoom"><option value="16">1600%</option><option value="8">800%</option><option value="32">3200%</option></select><p id="status"></p><div class="pair"><div class="pane">解析真値<br><img></div><div class="pane"><span id="unavailable" hidden>有効なB観測不足のため推定不能</span><img></div></div><script>const entries='''+json.dumps(entries,ensure_ascii=False)+''',T='''+str(threshold)+''',s=document.querySelector('#scene'),k=document.querySelector('#kind'),z=document.querySelector('#zoom'),status=document.querySelector('#status'),notice=document.querySelector('#unavailable'),im=[...document.images],panes=[...document.querySelectorAll('.pane')];entries.forEach((a,i)=>s.add(new Option(a.label,i)));function update(){let a=entries[s.value],missing=k.value==='pred'&&!a.available;notice.hidden=!missing;im[1].hidden=missing;status.textContent='ID '+a.id+' / スコア '+(a.score===null?'算出不能':a.score.toPrecision(4))+' / 閾値 '+T.toPrecision(4)+' / 利用可 '+a.trusted+'/576画素';im[0].src='audit-images/'+a.key+'-truth.png';if(!missing)im[1].src='audit-images/'+a.key+'-'+k.value+'.png';im.forEach(x=>x.style.width=24*+z.value+'px')}[s,k,z].forEach(x=>x.onchange=update);let lock=false;panes.forEach(p=>p.onscroll=()=>{if(lock)return;lock=true;panes.filter(q=>q!==p).forEach(q=>{q.scrollLeft=p.scrollLeft;q.scrollTop=p.scrollTop});requestAnimationFrame(()=>lock=false)});update()</script></html>'''
if __name__=='__main__':main()
