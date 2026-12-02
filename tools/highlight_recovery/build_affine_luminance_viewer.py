"""Build a small local viewer for Y-only diagnostics; no publication step."""
import argparse
import json
from pathlib import Path

VERSION = '0.2.0'

PAGE = r'''<!doctype html><html lang="ja"><meta charset="utf-8">
<title>RAW輝度の診断比較</title><style>
body{margin:20px;background:#202124;color:#eee;font:15px system-ui}select{font:inherit;padding:6px;margin-right:15px}
.panels{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.viewport{overflow:auto;height:68vh;background:#111}img{display:block;margin:auto}
h2{font-size:16px}.note{color:#ccc;line-height:1.6}a{color:#9bd0ff}#profile{max-width:900px;width:100%;margin:20px 0}
</style><h1>RAW輝度の診断比較</h1>
<p class="note">同じ線形色度で明るさだけを変更する診断です。完成したハイライト復元案ではありません。<br>
未推定・非正値の場所は基準画像を維持します。通常表示には共通の圧縮があり、−2／−4 EVは圧縮なしです。</p>
<p class="note">状態マップ：灰＝置換、赤＝支持なし、黄＝非正値などで置換せず。<a id="ratio-status">色比の状態</a> ／ <a id="affine-status">一次式の状態</a></p>
<p><select id="scene"></select><select id="ev"><option value="0">通常表示</option><option value="-2">−2 EV・圧縮なし</option><option value="-4">−4 EV・圧縮なし</option></select>
<select id="context" hidden></select><a id="unrecovered-link" hidden>復元なしを見る</a>
<select id="zoom"><option value="fit">全体</option><option value="1">100%</option><option value="2">200%</option><option value="4">400%</option><option value="8">800%</option></select></p>
<p id="status" class="note"></p><div class="panels">
<section><h2 id="reference-label">基準</h2><div class="viewport"><img id="reference"></div></section>
<section><h2>色比モデル由来の輝度</h2><div class="viewport"><img id="ratio"></div></section>
<section><h2>一次式モデル由来の輝度</h2><div class="viewport"><img id="affine"></div></section></div>
<img id="profile" alt="同じ領域の線形Y断面"><script>
const records=__DATA__;
const scene=document.querySelector('#scene'),ev=document.querySelector('#ev'),zoom=document.querySelector('#zoom'),context=document.querySelector('#context');
for(const r of records){const option=new Option(r.label||r.name,r.name);scene.add(option)}
const methods=['reference','ratio','affine'];let syncing=false;
function size(){for(const id of methods){const im=document.getElementById(id),view=im.parentElement;if(!im.naturalWidth)continue;
 const k=zoom.value==='fit'?Math.min(view.clientWidth/im.naturalWidth,view.clientHeight/im.naturalHeight):Number(zoom.value);
 im.style.width=im.naturalWidth*k+'px';im.style.height=im.naturalHeight*k+'px';im.style.imageRendering=k>=1?'pixelated':'auto';}}
function update(){const group=records[scene.selectedIndex],r=group.variants?group.variants[context.value]:group,path=r.directory||r.name;document.querySelector('#reference-label').textContent=r.reference_label;
 document.querySelector('#status').textContent='RAW座標の切り出し '+r.box.join(', ')+' ／ 実写の正解輝度は未取得。';
 for(const id of methods){const im=document.getElementById(id);im.onload=size;im.src=encodeURI(path+'/'+id+'-ev'+ev.value+'.png');im.parentElement.scrollTo(0,0)}
 for(const id of ['ratio','affine'])document.getElementById(id+'-status').href=encodeURI(path+'/'+id+'-status.png');
 const un=document.querySelector('#unrecovered-link');un.hidden=!r.has_unrecovered;un.href=encodeURI(path+'/unrecovered-ev'+ev.value+'.png');
 document.querySelector('#profile').src=encodeURI(path+'/profile.png');}
function selectScene(){const group=records[scene.selectedIndex],previous=context.value;context.replaceChildren();context.hidden=!group.variants;
 if(group.variants){for(const [key,r] of Object.entries(group.variants))context.add(new Option(r.context_label||key,key));
 if(group.variants[previous])context.value=previous;}update();}
for(const view of document.querySelectorAll('.viewport'))view.addEventListener('scroll',()=>{if(syncing)return;syncing=true;
 for(const other of document.querySelectorAll('.viewport'))if(other!==view){other.scrollTop=view.scrollTop;other.scrollLeft=view.scrollLeft}
 requestAnimationFrame(()=>syncing=false)});
scene.onchange=selectScene;ev.onchange=context.onchange=update;zoom.onchange=size;window.onresize=size;selectScene();
</script></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--records', default='results.json', help='Record filename inside directory')
    args = parser.parse_args()
    records = json.loads((args.directory/args.records).read_text())
    flattened = [variant for r in records for variant in r['variants'].values()] if records and 'variants' in records[0] else records
    for record in flattened:
        for method in ('reference', 'ratio', 'affine'):
            for ev in (0, -2, -4):
                if not (args.directory/record.get('directory', record['name'])/f'{method}-ev{ev}.png').is_file():
                    raise FileNotFoundError(f'Missing {record["name"]}/{method}/EV{ev}')
    (args.directory/'index.html').write_text(PAGE.replace('__DATA__', json.dumps(records, ensure_ascii=False)))
    print(args.directory/'index.html')


if __name__ == '__main__':
    main()
