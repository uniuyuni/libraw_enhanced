"""Readable full-frame saturation overview and synchronized original-pixel viewer."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from build_validity_ablation_viewer import replace_once

OUT=Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/IMGP1858-saturation-maps')
LABELS={'source':'位置の参考：③の写真','raw-sites':'RAW：実際に飽和した観測点',
        'raw-count':'RAW：飽和した色数（2×2集計）','demosaic-count':'デモザイク直後：上限に達した色数',
        'raw-r':'RAW・Rの観測点','raw-g':'RAW・Gの観測点','raw-b':'RAW・Bの観測点',
        'demosaic-r':'デモザイク直後・R','demosaic-g':'デモザイク直後・G','demosaic-b':'デモザイク直後・B'}


def build():
    meta=json.loads((OUT/'metadata.json').read_text())
    for key in LABELS:
        with Image.open(OUT/(key+'.png')) as im:
            # Area averaging keeps sparse CFA dots visible at overview scale.
            mode=Image.Resampling.BOX if key.startswith('raw-') and key!='raw-count' else Image.Resampling.NEAREST
            im.thumbnail((1500,1500),mode if key!='source' else Image.Resampling.LANCZOS)
            im.save(OUT/(key+'-preview.png'))
    font_path='/System/Library/Fonts/Hiragino Sans GB.ttc'
    title=ImageFont.truetype(font_path,36);font=ImageFont.truetype(font_path,27)
    small=ImageFont.truetype(font_path,22)
    sheet=Image.new('RGB',(2040,1770),'#15191e');d=ImageDraw.Draw(sheet)
    d.text((24,15),'IMGP1858｜飽和している場所を全画面で比較',font=title,fill='white')
    cases=[('source','① 位置の参考：③の写真','写真の白さでは、RAWの飽和は判断しません。'),
           ('raw-sites','② RAW：実際に飽和した観測点','赤い点＝その場所で測った一色が頭打ちです。'),
           ('raw-count','③ RAW：飽和した色の数','2×2内のR・G・Bを集計（Gは2点の片方でも飽和なら数える）。'),
           ('demosaic-count','④ デモザイク直後：上限に達した色の数','復元前のRGBを、各色のRAW上限に合わせて判定しています。')]
    for i,(key,label,caption) in enumerate(cases):
        x=20+(i%2)*1020;y=85+(i//2)*785
        d.text((x,y),label,font=font,fill='white')
        with Image.open(OUT/(key+'-preview.png')) as im:
            im.thumbnail((1000,668),Image.Resampling.NEAREST if 'count' in key else Image.Resampling.BOX)
            sheet.paste(im,(x,y+45))
        d.text((x,y+720),caption,font=small,fill='#d5dce2')
    d.text((24,1660),'下段の凡例：',font=font,fill='white')
    for i,(color,label) in enumerate([('#454b55','未飽和'),('#ffdc28','1色が飽和'),('#ff8723','2色が飽和'),('#eb2d3c','3色が飽和')]):
        x=220+i*440;d.rectangle((x,1662,x+30,1692),fill=color);d.text((x+43,1658),label,font=font,fill='white')
    d.text((24,1715),'黄・橙が「部分的な飽和」。色は説明用です。各パネルとも画面全体を表示しています。',font=font,fill='white')
    sheet.save(OUT/'overview.png')
    channels=Image.new('RGB',(2440,1110),'#15191e');cd=ImageDraw.Draw(channels)
    cd.text((20,12),'IMGP1858｜上段：RAWの実測点　下段：デモザイク直後（復元前）',font=title,fill='white')
    for row,prefix in enumerate(('raw','demosaic')):
        for col,channel in enumerate(('r','g','b','count')):
            key=prefix+'-'+channel;x=20+col*610;y=80+row*470
            label=('RAW' if row==0 else 'RGB')+'・'+(channel.upper() if channel!='count' else '飽和した色数')
            cd.text((x,y),label,font=font,fill='white')
            with Image.open(OUT/(key+'-preview.png')) as im:
                im.thumbnail((590,394),Image.Resampling.NEAREST if channel=='count' else Image.Resampling.BOX)
                channels.paste(im,(x,y+45))
    cd.text((20,1035),'R/G/B列：赤い点・領域がその色の飽和。右端：黄＝1色、橙＝2色、赤＝3色。',font=font,fill='white')
    cd.text((20,1075),'RAWの色数は2×2集計です。RAWの点は縮小すると薄く見えます。元解像度で確認できます。',font=small,fill='#d5dce2')
    channels.save(OUT/'channels-overview.png')
    r=dict(name='IMGP1858',width=meta['width'],height=meta['height'],
           presets=[dict(label='空の移行部',x=5580,y=1400),dict(label='下側の空',x=5400,y=2750)],
           sources={k:dict(label=v,path=k+'.png',preview=k+'-preview.png') for k,v in LABELS.items()})
    text=Path(__file__).with_name('sky_tone_viewer.html').read_text()
    text=replace_once(text,'<title>③を固定した表示の比較</title>','<title>IMGP1858・RAWとRGBの飽和マップ</title>')
    start=text.index('<p><strong>');end=text.index('</p>',start)+4
    text=text[:start]+'''<p><strong>IMGP1858の全画面：RAWとデモザイク直後の飽和マップです。</strong>左右で写真・マップ・R/G/B別の表示を選べます。全体図をクリックして任意の位置を400%以上で比較できます。<a href="overview.png" target="_blank">4分割の説明画像</a> ／ <a href="channels-overview.png" target="_blank">R/G/B別・8分割</a></p>'''+text[end:]
    start=text.index('<p class="muted">');end=text.index('</p>',start)+4
    text=text[:start]+'''<p class="muted">色数マップ：<span style="color:#bbb">■ 未飽和</span>　<span style="color:#ffdc28">■ 1色が飽和</span>　<span style="color:#ff8723">■ 2色が飽和</span>　<span style="color:#eb2d3c">■ 3色が飽和</span>。黄・橙が部分飽和です。R/G/B別とRAWの観測点表示では、赤がその成分の飽和点です。色は診断用で、写真の実際の色とは無関係です。</p>'''+text[end:]
    start=text.index('<details>');end=text.index('</details>',start)+10
    text=text[:start]+'''<details><summary>RAWとRGBの違い・判定条件</summary><p>RAWの1画素はR/G/Bの一色しか測っていません。「RAWの色数」は2×2のBayer配置に含まれるR・G・Bを集計したものです。Gは2点あり、一方でも飽和していればGの飽和として数えます。1画素で三色を実測した意味ではありません。</p><p>デモザイク直後のRGBは、元の一色の実測値と周囲から補間した成分を含みます。ここではハイライト復元前のカメラRGBを使用し、色ごとの飽和値とWB係数を合わせて判定しました。補間後の値から見た判定なので、元RAWの情報欠損と完全には一致しません。</p><p>RAWは既存の局所的な頭打ち検出を使用。この画像ではR/G/Bとも16377の張り付きが検出されました（公称白値16383）。表示露出や共通WBしきい値で飽和を決めていません。写真③は位置の参考だけで、復元結果から飽和を逆算していません。観測点の縮小表示は点の密度を平均するため薄く見える場合があります。元解像度では実際の点を保持します。</p></details>'''+text[end:]
    text=replace_once(text,"(i?'combined':'baseline')","(i?'raw-count':'source')")
    (OUT/'index.html').write_text(text.replace('__CATALOG__',json.dumps([r],ensure_ascii=False)))


if __name__=='__main__':build()
