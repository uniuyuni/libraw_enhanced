"""Render representative measured-CFA diagnostics from frozen outputs only."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image
OUT=(_paths.SHADEWAVE / 'tests/results/shared-cfa-extrapolation')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 r=json.loads((OUT/'results.json').read_text()); (OUT/'images').mkdir(exist_ok=False); opts=[]
 for cap in (.05,.2,.8):
  rows=[x for x in r['real_evaluation_records'] if x['cap']==cap and x['usable']>0]
  if not rows:continue
  row=max(rows,key=lambda x:x['usable']);p=OUT/'real-patches'/f"cap{cap}-y{row['y']}-x{row['x']}.npz"
  with np.load(p) as z:d={k:z[k] for k in z.files}
  pred=np.take_along_axis(d['prediction'][0],d['cfa'][...,None],axis=-1)[...,0]; truth=d['truth_cfa']; mask=d['usable'];id=f"c{cap}-y{row['y']}-x{row['x']}"
  for label,v in [('truth',truth),('pred',pred),('error',abs(pred-truth))]:
   # Black marks sites outside selected CFA targets; intensity is relative to fixed cap.
   a=np.where(mask,np.clip(v/cap,0,1),0);Image.fromarray(np.uint8(np.rint(a*255))).save(OUT/'images'/f'{id}-{label}.png')
  opts.append({'id':id,'cap':cap,'y':row['y'],'x':row['x'],'target':row['target'],'usable':row['usable']})
 page='''<!doctype html><html lang="ja"><meta charset="utf-8"><title>人工クリップCFA外挿</title><style>body{background:#222;color:#eee;font:15px system-ui}select{padding:5px}.grid{display:grid;grid-template-columns:repeat(3,1fr)}img{width:288px;image-rendering:pixelated}</style><h1>実写CFAの人工クリップ検証</h1><p>太陽の元RAWで未飽和・非負の24×24窓から、人工白レベル以上の測定CFAだけを予測した対照。RGB真値画像ではありません。予測不可・対象外は黒。白は人工白レベル以上で飽和表示、誤差表示も同じ白レベルで正規化。</p><select id="sel"></select><p id="info"></p><div class="grid"><div>元の実測CFA<br><img></div><div>fold 0 の予測CFA<br><img></div><div>絶対誤差<br><img></div></div><script>const rows='''+json.dumps(opts,ensure_ascii=False)+''',s=document.querySelector('#sel'),i=document.querySelector('#info'),imgs=[...document.images];rows.forEach((x,n)=>s.add(new Option('人工白レベル '+x.cap,n)));function update(){let x=rows[s.value];i.textContent='位置 y='+x.y+' x='+x.x+'、対象 '+x.target+'、予測 '+x.usable+' サイト';['truth','pred','error'].forEach((v,j)=>imgs[j].src='images/'+x.id+'-'+v+'.png')}s.onchange=update;if(rows.length)update()</script></html>'''
 (OUT/'index.html').write_text(page);(OUT/'viewer-metadata.json').write_text(json.dumps({'finalizer_sha256':sha(Path(__file__)),'results_sha256':sha(OUT/'results.json'),'representative_selection':'largest usable count independently per fixed cap','examples':opts},indent=2))
if __name__=='__main__':main()
