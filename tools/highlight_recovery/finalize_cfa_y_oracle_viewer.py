"""Add cached synthetic truth references to the oracle viewer; no solver runs."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import hashlib, json
from pathlib import Path
import numpy as np
from PIL import Image

OUT=(_paths.SHADEWAVE / 'tests/results/cfa-y-oracle'); SOURCE=(_paths.SHADEWAVE / 'tests/results/no-rb-synthetic')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 report=json.loads((OUT/'results.json').read_text())
 for path in sorted(SOURCE.glob('*.npz')):
  assert sha(path)==report['input_sha256'][str(path)]
  with np.load(path) as f:
   for name,key in [('truth','truth'),('demosaic','truth_demosaiced')]:
    rgb=f[key].astype(float); y=rgb@np.array([.2126,.7152,.0722])
    for kind in ('color','gray'):
     for ev in (0,-2,-4):
      x=rgb if kind=='color' else np.repeat(y[...,None],3,axis=-1)
      x=np.clip(x*2.**ev,0,1); x=np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)
      Image.fromarray(np.uint8(np.rint(x*255))).save(OUT/path.stem/f'reference-{name}-{kind}-{ev}.png')
 (OUT/'index.html').write_text(PAGE)
 metadata={'finalizer_sha256':sha(Path(__file__)),'index_sha256':sha(OUT/'index.html'),'generator_sha256_recorded':report['code_sha256'],'inputs_sha256_recorded':report['input_sha256'],'purpose':'Viewer and cached truth reference PNGs only; no solver evaluation.'}
 (OUT/'viewer-metadata.json').write_text(json.dumps(metadata,indent=2))
PAGE='''<!doctype html><html lang="ja"><meta charset="utf-8"><title>合成真値Y診断</title><style>body{background:#222;color:#eee;font:15px system-ui}select{margin:5px;padding:5px}.pair{display:grid;grid-template-columns:1fr 1fr}.pane{height:70vh;overflow:auto}img{image-rendering:pixelated}</style><h1>合成真値Yによる原因分離</h1><p>右は選択したYと実測CFAを同時に拘束した結果。真値Yは合成でのみ使える参考情報です。有効な実測サイトだけに拘束を適用し、無効サイトは候補のままです。全色飽和中心の灰色は未変更の候補に由来し、真値Yの拘束が失敗した証拠ではありません。</p><select id="scene"><option value="true_magenta">真のマゼンタ</option><option value="warm_to_neutral">暖色から中立</option><option value="colour_boundary">実在する色境界</option><option value="no_op">補正不要</option></select><select id="candidate"><option value="new">R/B混合なし</option><option value="old">既存③</option></select><select id="reference"><option value="candidate">左：元の候補</option><option value="truth">左：解析真値</option><option value="demosaic">左：未クリップデモザイク真値</option></select><select id="method"><option value="analytic_y">右：解析真値Y</option><option value="demosaic_y">右：未クリップデモザイクY</option><option value="candidate_y">右：候補自身のY</option></select><select id="kind"><option value="color">カラー</option><option value="gray">輝度</option></select><select id="ev"><option>0</option><option>-2</option><option>-4</option></select><select id="zoom"><option value="4">400%</option><option value="8">800%</option><option value="1">100%</option></select><div class="pair"><div class="pane"><img></div><div class="pane"><img></div></div><script>const s=document.querySelector('#scene'),c=document.querySelector('#candidate'),r=document.querySelector('#reference'),m=document.querySelector('#method'),k=document.querySelector('#kind'),e=document.querySelector('#ev'),z=document.querySelector('#zoom'),im=[...document.images],pan=[...document.querySelectorAll('.pane')];function update(){im.forEach((v,i)=>{let stem=i?c.value+'-'+m.value:(r.value==='candidate'?c.value+'-candidate':'reference-'+r.value);v.src=s.value+'/'+stem+'-'+k.value+'-'+e.value+'.png';v.style.width=192*+z.value+'px'})}[s,c,r,m,k,e,z].forEach(x=>x.onchange=update);let lock=false;pan.forEach(p=>p.onscroll=()=>{if(lock)return;lock=true;pan.filter(q=>q!==p).forEach(q=>{q.scrollTop=p.scrollTop;q.scrollLeft=p.scrollLeft});requestAnimationFrame(()=>lock=false)});update()</script></html>'''
if __name__=='__main__': main()
