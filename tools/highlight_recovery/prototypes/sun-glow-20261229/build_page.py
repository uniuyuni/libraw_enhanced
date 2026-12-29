"""run_photo.py の結果から、off／on を切り替えて見るページを作る。"""
import json
import shutil
from pathlib import Path

OUT = Path.home() / 'Prototype/libraw_enhanced/sun-glow-20261229'
PAGE = OUT / 'page'
NOTES = {
    '_DSF3204': '暖色の太陽。船と建物の間。',
    '_DSF3426': '暖色の太陽。港の夕日。',
    '_DSF5366': '暖色の太陽。芯がいちばん大きい。',
    'IMGP1503': '白い太陽。孤立した白い芯を持ち上げる経路。',
}

photos = []
(PAGE / 'img').mkdir(parents=True, exist_ok=True)
for tag, note in NOTES.items():
    r = json.loads((OUT / f'{tag}.json').read_text())
    if not r['n_changed']:
        continue
    for f in OUT.glob(f'{tag}_*.jpg'):
        shutil.copy(f, PAGE / 'img' / f.name)
    photos.append(dict(tag=tag, note=note, g=r['max_g'], ev=r['auto_ev']))

html = '''<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8"><title>太陽の処理の比較</title>
<meta name="claude:search" content="RAW 現像で太陽を明るくする処理の、なし・ありを切り替えて見比べるページ。写真・表示範囲・露出を選べる。暗い灰色の地の写真ビューア。">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{color-scheme:dark}*{box-sizing:border-box;min-width:0}
body{margin:0;background:#262626;color:#eee;font:16px/1.6 system-ui,"Hiragino Sans",sans-serif}
main{max-width:1240px;margin:auto;padding:20px 16px 48px}
h1{font-size:26px;line-height:1.25;margin:0 0 4px}p{margin:4px 0 12px;max-width:70ch}
fieldset{border:0;padding:0;margin:0 0 8px;display:flex;flex-wrap:wrap;gap:6px;align-items:center}
legend{float:left;width:4.5em;color:#bbb;font-size:14px}
button{font:inherit;min-height:44px;padding:6px 14px;border:1px solid #666;border-radius:6px;background:#333;color:#eee;cursor:pointer}
button[aria-pressed=true]{background:#eee;color:#111;border-color:#eee}
button:focus-visible{outline:3px solid #ffb347;outline-offset:2px}
.pic{position:relative;margin:12px 0 4px;background:#111;text-align:center;touch-action:manipulation}
.pic img{display:block;margin:auto;max-width:100%;max-height:85vh}
#side{position:absolute;left:8px;top:8px;background:#000c;padding:2px 10px;border-radius:4px}
small{color:#bbb;font-size:14px}
</style></head><body><main>
<h1>太陽を明るくする処理：なし／あり</h1>
<p>画像を押すか、スペースキーで「なし」と「あり」が切り替わります。</p>
<fieldset id="photo"><legend>写真</legend></fieldset>
<fieldset id="area"><legend>範囲</legend></fieldset>
<fieldset id="ev"><legend>露出</legend></fieldset>
<fieldset id="glow"><legend>処理</legend></fieldset>
<div class="pic" id="pic"><img id="im" alt=""><span id="side"></span></div>
<p id="note"></p>
<p><small>復元は libraw_enhanced 0.19.0（PD）。色収差の補正、デフリンジ、白の肩は ShadeWave と同じ関数を通しています。露出は「なし」の自動露出にそろえました。「自動露出のまま」だけは、「あり」の側も自分の自動露出で表示します。</small></p>
</main><script>{
const P=__DATA__,$=i=>document.getElementById(i);
const S={photo:P[0].tag,area:'crop',ev:'2',glow:'on'};
const O={photo:P.map(p=>[p.tag,p.tag.replace(/^_/,'')]),area:[['crop','太陽のまわり'],['full','全体']],ev:[['0','0 EV'],['2','−2 EV'],['4','−4 EV'],['auto','自動露出のまま（全体）']],glow:[['off','なし'],['on','あり']]};
function draw(){
 if(S.ev==='auto')S.area='full';
 for(const k in O)for(const b of $(k).querySelectorAll('button'))b.setAttribute('aria-pressed',b.dataset.v===S[k]);
 const p=P.find(p=>p.tag===S.photo),on=S.glow==='on';
 $('im').src='img/'+p.tag+'_'+S.area+'_'+(S.ev==='auto'?(on?'onauto_0':'off_0'):S.glow+'_'+S.ev)+'.jpg';
 $('im').alt=p.tag+' 処理'+(on?'あり':'なし');$('side').textContent=on?'あり':'なし';
 $('note').textContent=p.note+' 最も明るい所の G は '+p.g[0].toFixed(1)+' → '+p.g[1].toFixed(1)+'、自動露出の差は '+(p.ev[1]-p.ev[0]>=0?'+':'')+(p.ev[1]-p.ev[0]).toFixed(2)+' EV。';
}
for(const k in O)for(const [v,t] of O[k]){const b=document.createElement('button');b.type='button';b.dataset.v=v;b.textContent=t;b.onclick=()=>{if(k==='area'&&v==='crop'&&S.ev==='auto')S.ev='0';S[k]=v;draw()};$(k).append(b)}
const flip=()=>{S.glow=S.glow==='on'?'off':'on';draw()};
$('pic').onclick=flip;
addEventListener('keydown',e=>{if(e.key===' '&&e.target.tagName!=='BUTTON'){e.preventDefault();flip()}});
draw();
}</script></body></html>'''
(PAGE / 'index.html').write_text(html.replace('__DATA__', json.dumps(photos, ensure_ascii=False)))
print(len(photos), sum(f.stat().st_size for f in PAGE.rglob('*') if f.is_file()) // 1024, 'KB')
