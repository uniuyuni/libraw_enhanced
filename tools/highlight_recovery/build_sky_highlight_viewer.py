"""Synchronized display experiment; the original recovery viewer is untouched."""
import json
from pathlib import Path

OUTPUT=Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/IMGP1858-highlight-display')

def build():
    text=Path(__file__).with_name('highlight_a_viewer.html').read_text()
    text=text.replace('A案・11枚の全画面比較','IMGP1858・ハイライト表示の比較')
    start=text.index('<label>表示 <select');end=text.index('</label>',start)+8
    text=text[:start]+'''<label>右側 <select id="exposure" aria-label="比較画像"><option value="weak">ハイライト弱</option><option value="strong">ハイライト強</option><option value="exposure-minus-1">全体露出 −1 EV</option><option value="camera">カメラJPEG</option><option value="lightroom">Lightroom</option><option value="baseline">③・変更なし</option></select></label>'''+text[end:]
    text=text.replace('<option value="fit">全体</option>','<option value="fit" selected>全体</option>').replace('<option value="4" selected>400%</option>','<option value="4">400%</option>')
    text=text.replace('左は前回評価された中心保持24px、右はA案です。','左は③の変更なし、右は選択した表示です。復元データを固定し、ハイライトの表示だけを変えています。')
    text=text.replace('基準：中心保持24px','③・変更なし').replace('A案：中心保持・拘束の弱化なし','選択した表示')
    text=text.replace('全列で同じ露出条件を使用し、中心と補正範囲外は保持しています。','ハイライト弱/強は同じ基準露出で明るい部分だけを抑制。カメラJPEG・Lightroomは別の現像結果で、露出や色・トーンの条件は同一ではありません。')
    start=text.index('<details>');end=text.index('</details>',start)+10
    text=text[:start]+'''<details><summary>比較条件</summary><p id="timing"></p><p>ハイライト弱/強は線形sRGBの輝度0.18より上だけを単調な曲線で圧縮し、その後は同じ診断表示を適用します。RGB比は圧縮時に保持しますが、表示の色域処理によって見える彩度は変わりえます。Lightroomのハイライトスライダーを再現したものではありません。カメラJPEGは同じ撮影の画像をaffineで位置合わせしています。撮影時の真の色を示す正解データではありません。</p></details>'''+text[end:]
    start=text.index("function file(stage,suffix='')");end=text.index('\nasync function load',start)
    text=text[:start]+"function file(stage,suffix=''){return (stage==='reference'?'baseline':exposure.value)+suffix;}"+text[end:]
    start=text.index(' const t=current.filter_seconds;');end=text.index('\n load();',start)
    text=text[:start]+" el('timing').textContent='元の③のfloatデータは変更していません。暗部はハイライト調整で保持し、全体露出−1EVを別の対照として用意しています。';"+text[end:]
    # The registered reference images have transparent unavailable margins.
    text=text.replace('ctx.imageSmoothingEnabled=fit;ctx.drawImage',"ctx.imageSmoothingEnabled=fit;for(let yy=0;yy<ch;yy+=12)for(let xx=0;xx<cw;xx+=12){ctx.fillStyle=((xx/12+yy/12)%2)?'#343941':'#22262c';ctx.fillRect(xx,yy,12,12);}ctx.drawImage")
    records=[dict(name='IMGP1858',width=6020,height=4016,presets=[dict(label='上側の空',x=5580,y=500),dict(label='空の移行部',x=5580,y=1500),dict(label='明るい空',x=5400,y=2750)])]
    (OUTPUT/'index.html').write_text(text.replace('__CATALOG__',json.dumps(records,ensure_ascii=False)))

if __name__=='__main__':build()
