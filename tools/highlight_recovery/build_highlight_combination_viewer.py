"""Build synchronized, native-pixel comparisons for the A/B/C prototypes."""
import json
from pathlib import Path

OUT=Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/highlight-combinations')
LABELS={'reference':'③・基準','abc100':'A：色差の反転を防ぐ','abc010':'B：色収差補償を同時更新',
        'abc110':'A＋B','abc001':'C：明るさを滑らかに合わせる',
        'abc101':'A＋C','abc011':'B＋C','abc111':'A＋B＋C','abc000':'③・再現確認用'}


def replace_once(text,old,new):
    if text.count(old)!=1:raise ValueError('Viewer template changed: '+old[:70])
    return text.replace(old,new)


def build():
    metadata=[json.loads(p.read_text()) for p in OUT.glob('*/roi*/result.json')]
    metadata.sort(key=lambda r:(0 if r['name']=='IMGP1858' else 1 if r['name']=='_DSF4124' else 2,
                                r['name'],0 if r['label']=='空の移行帯' else 1,r['roi']))
    if not metadata:raise ValueError('No completed comparisons')
    records=[]
    for r in metadata:
        h,w=r['raw_box'][2:]
        if r['flip'] in (5,6):w,h=h,w
        prefix=r['name']+'/'+r['roi']+'/'
        region=r['label'].replace('Claudeの','')
        failed=[k for k,v in r['combinations'].items()
                if not v.get('halo_192_vs_384',{}).get('context_converged',True)]
        records.append(dict(name=r['name']+' ／ '+region,image=r['name'],region=region,
            width=w,height=h,default_left='reference',default_right='abc111',
            warning='Cを含む条件は周辺幅の確認が未通過です。要再検証。' if failed else '',
            presets=[dict(label='切り出し中央',x=w/2,y=h/2)],
            sources={k:dict(label=v+('【要再検証】' if k in failed else ''),path=prefix+k+'-ev0.png',preview=prefix+k+'-ev0-preview.jpg')
                     for k,v in LABELS.items()}))
    text=Path(__file__).with_name('sky_tone_viewer.html').read_text()
    text=replace_once(text,'<title>③を固定した表示の比較</title>','<title>ハイライト復元・組み合わせ試作</title>')
    text=replace_once(text,'</select></label><label>左 ','</select></label><label>地点 <select id="region" aria-label="地点"></select></label><label>表示 <select id="view" aria-label="表示条件"><option value="ev0">0 EV・圧縮あり</option><option value="evm2">−2 EV・圧縮なし</option><option value="evm4">−4 EV・圧縮なし</option></select></label><label>左 ')
    start=text.index('<p><strong>');end=text.index('</p>',start)+4
    text=text[:start]+'''<p><strong>③を基準に、3種類の変更を組み合わせた復元試作です。</strong>全て同じ露出・表示で、元解像度の同じ地点を比較します。全体画像のクリック・左右のドラッグ・400%以上の拡大で確認できます。<a href="../highlight-green-fullframe/index.html">③の全画面11枚</a></p>'''+text[end:]
    start=text.index('<p class="muted">');end=text.index('</p>',start)+4
    text=text[:start]+'''<p class="muted">AはR/Bの混合係数を0〜1へ制限。Bは色収差補償の近傍を同じ時点の画像から読み、処理順の影響を抑えます。Cは候補のRGB比を保ったまま、RAWの残存信号から明るさの補正量を滑らかに求めます。Cの補正量は最大±0.5 EVです。これらは採用前の比較で、方式名は優劣を示しません。</p>'''+text[end:]
    start=text.index('<details>');end=text.index('</details>',start)+10
    text=text[:start]+'''<details><summary>比較条件と注意点</summary><p>A/Bは全画面の色比と最大値を使って計算しています。共通のG保持・色のつなぎは残し、白の均しは無効です。Cは画素ごとに値を戻す方式とは異なり、RAW実測からの観測とゼロ補正の事前項を使った一つの明るさ場です。色ごとの希望補正量が食い違う場合は信頼度を下げます。</p><p>③・再現確認用は元の③と照合しています。他の条件の色と明るさ場は周囲384pxの文脈で計算し、192pxとの比較も測定しています。候補Cを加えたことで実測残差が減っても、飽和成分の下限不足や見た目が改善したとは限りません。−2/−4 EVでもSDR表示でクリップする場合があります。切り出しの外の任意位置は既存の全画面比較を参照してください。本番アプリとHDR出力は変更していません。</p></details>'''+text[end:]
    text=replace_once(text,"(i?'combined':'baseline')","(i?current.default_right:current.default_left)")
    text=replace_once(text,'records.forEach((r,i)=>photo.add(new Option(r.name,i)));', '''const region=el('region'),view=el('view');
const photoNames=[...new Set(records.map(r=>r.image))];photoNames.forEach(name=>photo.add(new Option(name,name)));
function choosePhoto(){region.replaceChildren();records.filter(r=>r.image===photo.value).forEach((r,i)=>region.add(new Option(r.region,i)));choose();}
function viewPath(path){return path.replace('-ev0','-'+view.value);}''')
    text=replace_once(text,'current=records[Number(photo.value)];','current=records.filter(r=>r.image===photo.value)[Number(region.value)];')
    text=replace_once(text,'const a=r.sources[left.value],b=r.sources[right.value];',"const a=Object.fromEntries(Object.entries(r.sources[left.value]).map(([k,v])=>[k,k==='label'?v:viewPath(v)])),b=Object.fromEntries(Object.entries(r.sources[right.value]).map(([k,v])=>[k,k==='label'?v:viewPath(v)]));")
    text=replace_once(text,"photo.addEventListener('change',choose);","photo.addEventListener('change',choosePhoto);region.addEventListener('change',choose);view.addEventListener('change',load);")
    text=replace_once(text,"new ResizeObserver(draw).observe(el('reference').parentElement);choose();","new ResizeObserver(draw).observe(el('reference').parentElement);choosePhoto();")
    text=replace_once(text,"el('status').textContent=`${current.name}","el('status').textContent=(current.warning?current.warning+' ':'')+`${current.name}")
    (OUT/'index.html').write_text(text.replace('__CATALOG__',json.dumps(records,ensure_ascii=False)))
    (OUT/'catalog.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
    print(len(records),'completed ROI comparisons')


if __name__=='__main__':build()
