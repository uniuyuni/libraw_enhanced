"""Display-only correction for frozen artificial-clipping CFA diagnostics."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image
OUT=(_paths.SHADEWAVE / 'tests/results/shared-cfa-extrapolation')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 r=json.loads((OUT/'results.json').read_text());rows=[]
 for cap in (.05,.2,.8):
  candidates=[x for x in r['real_evaluation_records'] if x['cap']==cap and x['usable']>0]
  if not candidates:continue
  row=max(candidates,key=lambda x:x['usable']);p=OUT/'real-patches'/f"cap{cap}-y{row['y']}-x{row['x']}.npz"
  with np.load(p) as z:d={k:z[k] for k in z.files}
  pred=np.take_along_axis(d['prediction'][0],d['cfa'][...,None],axis=-1)[...,0];truth=d['truth_cfa'];mask=d['usable'];rows.append((row,pred,truth,mask))
 # Display maximum is fixed globally from original measured references only, before rendering.
 scale=max([1.]+[float(truth[mask].max()) for _,_,truth,mask in rows]);(OUT/'images-v2').mkdir(exist_ok=False)
 opts=[]
 for row,pred,truth,mask in rows:
  cap=row['cap'];ident=f"c{cap}-y{row['y']}-x{row['x']}"; err=np.abs(pred-truth)
  for label,a,divisor in [('truth',truth,scale),('pred',pred,scale),('error',err,cap)]:
   image=np.where(mask,np.clip(a/divisor,0,1),0);Image.fromarray(np.uint8(np.rint(image*255))).save(OUT/'images-v2'/f'{ident}-{label}.png')
  opts.append({'id':ident,'cap':cap,'y':row['y'],'x':row['x'],'target':row['target'],'usable':row['usable'],'truth_max':float(truth[mask].max()),'prediction_max':float(pred[mask].max()),'pred_display_clipped':int((pred[mask]>scale).sum()),'truth_display_clipped':int((truth[mask]>scale).sum()),'mae':float(err[mask].mean()),'max_error':float(err[mask].max())})
 (OUT/'index-before-viewer-v2.html').write_bytes((OUT/'index.html').read_bytes())
 page='''<!doctype html><html lang="ja"><meta charset="utf-8"><title>人工クリップCFA外挿</title><style>body{background:#222;color:#eee;font:15px system-ui}select{padding:5px}.grid{display:grid;grid-template-columns:repeat(3,1fr)}img{width:288px;image-rendering:pixelated}</style><h1>実写CFAの人工クリップ検証</h1><p>太陽の元RAWで未飽和・非負の24×24窓。人工白レベル以上の測定CFAだけを予測した対照で、RGB真値画像ではありません。対象外・予測不可は黒です。左と中央は共通の実測RAW基準最大値 '''+str(scale)+''' で表示し、これを超える値は白で表示上クリップします。右は絶対誤差を人工白レベルで割った表示です。</p><select id="sel"></select><p id="info"></p><div class="grid"><div>元の実測CFA<br><img></div><div>fold 0 の予測CFA<br><img></div><div>絶対誤差／人工白レベル<br><img></div></div><script>const rows='''+json.dumps(opts,ensure_ascii=False)+''',s=document.querySelector('#sel'),i=document.querySelector('#info'),imgs=[...document.images];rows.forEach((x,n)=>s.add(new Option('人工白レベル '+x.cap,n)));function update(){let x=rows[s.value];i.textContent='位置 y='+x.y+' x='+x.x+'、対象 '+x.target+'、予測 '+x.usable+' サイト。実測最大 '+x.truth_max.toPrecision(5)+'、予測最大 '+x.prediction_max.toPrecision(5)+'、MAE '+x.mae.toPrecision(4)+'、最大誤差 '+x.max_error.toPrecision(4)+'。表示上の上限超過：実測 '+x.truth_display_clipped+'、予測 '+x.pred_display_clipped+' サイト';['truth','pred','error'].forEach((v,j)=>imgs[j].src='images-v2/'+x.id+'-'+v+'.png')}s.onchange=update;if(rows.length)update()</script></html>'''
 (OUT/'index.html').write_text(page)
 metadata={'version':'0.1.1','finalizer_sha256':sha(Path(__file__)),'prior_page_sha256':sha(OUT/'index-before-viewer-v2.html'),'prior_viewer_metadata_sha256':sha(OUT/'viewer-metadata.json'),'results_sha256':sha(OUT/'results.json'),'shared_truth_prediction_display_scale':scale,'error_display_scale':'per-patch artificial cap','representative_selection':'largest usable count per fixed cap, unchanged from prior viewer','examples':opts}
 (OUT/'viewer-v2-metadata.json').write_text(json.dumps(metadata,indent=2))
if __name__=='__main__':main()
