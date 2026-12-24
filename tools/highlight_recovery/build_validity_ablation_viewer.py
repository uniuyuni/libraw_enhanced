"""Reuse the synchronized image viewer for the ROI validity audit."""
import json
from pathlib import Path

ROOT = Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs')
OUT = ROOT / 'highlight-validity-ablation'
LABELS = {'final': '③・採用試作', 'before': '復元なし',
          'restored': '診断：有効成分を戻す', 'anchored': '診断：色比を保ち明るさを戻す',
          'ratioonly': '既存復元・色収差補償なし', 'current': '既存復元・全強度',
          'weighted': 'RAW重み適用後', 'source': '③・色のつなぎ前',
          'source_noloca': '色のつなぎ前・色収差補償も無効',
          'valid_g_restored': '診断：有効Gだけ戻す',
          'valid_rb_restored': '診断：有効R/Bだけ戻す'}


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Viewer template changed: ' + old[:70])
    return text.replace(old, new)


def build():
    metadata = json.loads((OUT / 'results.json').read_text())
    metadata.sort(key=lambda r: (0 if r['image']=='IMGP1858' else 1 if r['image']=='_DSF4124' else 2,
                                  r['image'], 0 if r['label']=='空の移行帯' else 1, r['roi']))
    records = []
    for r in metadata:
        roles = OUT / r['image'] / r['roi'] / 'component-roles.json'
        variant_keys = set(r['variants'])
        if roles.exists():
            variant_keys.update(json.loads(roles.read_text())['variants'])
        w, h = r['native_size']
        if r['flip'] in (5, 6): w, h = h, w
        prefix = r['image'] + '/' + r['roi'] + '/'
        records.append(dict(name=f"{r['image']} ／ {r['label']}", image=r['image'], region=r['label'], width=w, height=h,
                            default_left='final', default_right='restored',
                            presets=[dict(label='切り出し中央', x=w/2, y=h/2)],
                            sources={k:dict(label=v, path=prefix+k+'.png',
                                            preview=prefix+k+'-preview.png') for k,v in LABELS.items()
                                     if k in variant_keys}))
    text = Path(__file__).with_name('sky_tone_viewer.html').read_text()
    text = replace_once(text, '<title>③を固定した表示の比較</title>', '<title>有効値の変更を戻す診断比較</title>')
    text = replace_once(text, '</select></label><label>左 ', '</select></label><label>地点 <select id="region" aria-label="地点"></select></label><label>表示条件 <select id="view" aria-label="表示条件"><option value="ev0">0 EV・圧縮あり</option><option value="evm2">−2 EV・圧縮なし</option><option value="evm4">−4 EV・圧縮なし</option></select></label><label>左 ')
    start=text.index('<p><strong>'); end=text.index('</p>', start)+4
    text=text[:start]+'''<p><strong>有効値の変更が見た目を支えているか調べる診断比較です。</strong>対象は元解像度の切り出しです。左右の条件と場所を選び、400%以上でも比較できます。③と同じ露出・表示を使い、表示カーブを変更していません。<a href="../highlight-green-fullframe/index.html">③の全画面11枚</a></p>'''+text[end:]
    start=text.index('<p class="muted">'); end=text.index('</p>', start)+4
    text=text[:start]+'''<p class="muted">「有効成分を戻す」はRAWに飽和がなく上限98%未満の近傍から、復元前の成分へ戻す診断です。境界は24pxで馴染ませています。「色比を保ち明るさを戻す」は③のRGB比を保って、残った測定値に明るさを近づけます。どちらも完成した修正案ではありません。戻した方が自然か、③が自然かを確認してください。</p>'''+text[end:]
    start=text.index('<details>'); end=text.index('</details>', start)+10
    text=text[:start]+'''<details><summary>各段階と比較の限界</summary><p>デモザイク前に実測した成分と、デモザイクで補間した成分は同じではありません。有効域の判定は保守的な局所判定で、補間成分の正しさを保証しません。切り出し外周では診断の変更量を抑え、数値評価から32pxを除いています。単に一部を戻すと、残った欠損成分の推定と不整合になる場合があります。戻して悪化したことだけでは、上書きが不可欠とは言えません。</p><p>段階別では「色のつなぎ前」対③で連続色フィールド、「RAW重み適用後」対「色のつなぎ前」で緑の保持、「色のつなぎ前」対「色のつなぎ前・色収差補償も無効」で、③の重みと緑保持を適用した状態の色収差補償を比較できます。既存復元の全強度は、③のRAW重みで制限する前の中間段階です。白の均しは③では無効です。</p><p>実測値との一致が増えても、見た目や欠損色の推定が良くなったとは限りません。これらの数値は自然さの採点ではありません。−2 EV・圧縮なしでもSDR範囲外の成分は表示上クリップするため、各画像のメタデータにその割合を記録しています。HDR出力や本番アプリは変更していません。</p></details>'''+text[end:]
    text=replace_once(text, "(i?'combined':'baseline')", "(i?current.default_right:current.default_left)")
    text=replace_once(text, 'records.forEach((r,i)=>photo.add(new Option(r.name,i)));', '''const region=el('region'),view=el('view');
const photoNames=[...new Set(records.map(r=>r.image))];photoNames.forEach(name=>photo.add(new Option(name,name)));
function choosePhoto(){region.replaceChildren();records.filter(r=>r.image===photo.value).forEach((r,i)=>region.add(new Option(r.region,i)));choose();}
function viewPath(path){return view.value!=='ev0'?path.replace(/(-preview)?\\.png$/, '-'+view.value+'$1.png'):path;}''')
    text=replace_once(text, 'current=records[Number(photo.value)];', 'current=records.filter(r=>r.image===photo.value)[Number(region.value)];')
    text=replace_once(text, "const a=r.sources[left.value],b=r.sources[right.value];", "const a=Object.fromEntries(Object.entries(r.sources[left.value]).map(([k,v])=>[k,k==='label'?v:viewPath(v)])),b=Object.fromEntries(Object.entries(r.sources[right.value]).map(([k,v])=>[k,k==='label'?v:viewPath(v)]));")
    text=replace_once(text, "photo.addEventListener('change',choose);", "photo.addEventListener('change',choosePhoto);region.addEventListener('change',choose);view.addEventListener('change',load);")
    text=replace_once(text, "new ResizeObserver(draw).observe(el('reference').parentElement);choose();", "new ResizeObserver(draw).observe(el('reference').parentElement);choosePhoto();")
    (OUT / 'index.html').write_text(text.replace('__CATALOG__', json.dumps(records, ensure_ascii=False)))
    (OUT / 'catalog.json').write_text(json.dumps(records, ensure_ascii=False, indent=2))
    print(f'{len(records)} ROI comparisons')


if __name__ == '__main__':
    build()
