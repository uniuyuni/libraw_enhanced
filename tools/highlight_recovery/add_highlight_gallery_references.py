#!/usr/bin/env python3
"""Attach archived Claude comparisons without changing native recovery exports."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import argparse
import html
import json
from pathlib import Path
import re
import shutil

ROOT=_paths.SHADEWAVE
BEGIN='<!-- BEGIN ARCHIVED COMPARISONS -->'
END='<!-- END ARCHIVED COMPARISONS -->'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    catalog=json.loads((args.output/'catalog.json').read_text())
    source=ROOT/'tests/results/highlight_impact'
    references={}
    for row in catalog:
        if not row['ready']:continue
        stem=row['name'].replace(' ','_')
        candidates=[(f'{stem}_false_recovery.png','未飽和の色を変えた箇所：Claude当時の表示'),
                    (f'{stem}_compare2.png','方式比較：Claude当時の表示')]
        if not (source/f'{stem}_compare2.png').is_file():
            candidates.append((f'{stem}_compare.png','初期の方式比較：Claude当時の表示'))
        refs=[]
        for filename,label in candidates:
            src=source/filename
            if not src.is_file():continue
            dst=args.output/row['id']/f'claude_{filename}'
            shutil.copyfile(src,dst)
            refs.append(dict(path=f'{row["id"]}/{dst.name}',label=label))
        if refs:references[row['id']]=refs
    (args.output/'claude-references.json').write_text(json.dumps(references,ensure_ascii=False,indent=2))
    page=args.output/'index.html'
    text=page.read_text()
    text=re.sub(re.escape(BEGIN)+r'.*?'+re.escape(END),'',text,flags=re.S)
    note=('全体は元解像度で復元してから長辺2560pxへ縮小。拡大は元画素の切り抜きです。'
          'これは色域圧縮を含む診断表示で、現行アプリの完成表示とは異なります。'
          '色の破綻が弱く見えるため、保存されているClaude当時の比較も下に併記します。'
          '新試作は製品未組込。← → キーで移動できます。')
    text=re.sub(r'<p class="note">元解像度で復元した全体画像.*?</p>',
                '<p class="note">'+html.escape(note)+'</p>',text,count=1)
    text=text.replace('共通の通常表示','共通の圧縮表示').replace('両方 −2EV','圧縮表示 −2EV')
    text=text.replace('現行の復元','現行の復元（方式3単体）') if '現行の復元（方式3単体）' not in text else text
    text=text.replace('let selected=Math.max(0,data.findIndex(d=>d.ready));',
                      "const preferred=data.findIndex(d=>d.ready&&d.name==='_DSF4124');let selected=preferred>=0?preferred:Math.max(0,data.findIndex(d=>d.ready));" )
    script='''
<script>
const archivedComparisons=__REFERENCES__;
const precisionImages=__PRECISION__;
function hasPrecision(d){return precisionImages[d.id]&&precisionImages[d.id].reference_fingerprint===d.fingerprint}
const previewPath=path;
path=function(stage){const d=data[selected],r=$('region').value;
 if(hasPrecision(d)&&r!=='full'&&$('render')&&$('render').value==='linear_')return d.id+'/linear16_crop'+r+'_'+stage+'_'+$('ev').value+'.png';
 return previewPath(stage);
};
const archiveHost=document.createElement('div');$('info').after(archiveHost);
const precisionNote=document.createElement('p');precisionNote.className='note';archiveHost.before(precisionNote);
const showWithoutArchive=show;
show=function(reset=false){showWithoutArchive(reset);archiveHost.replaceChildren();
 precisionNote.textContent=hasPrecision(data[selected])&&$('region').value!=='full'&&$('render').value==='linear_'?'この拡大は16bit sRGB PNGです。画像をクリックすると元ファイルを開きます。':'';
 const refs=archivedComparisons[data[selected].id]||[];
 for(const ref of refs){const details=document.createElement('details');
  const summary=document.createElement('summary');summary.textContent=ref.label;details.appendChild(summary);
  const note=document.createElement('p');note.className='note';note.textContent='当時の保存画像をそのまま掲載。上の全体ビューとは色変換・露出・クリップの条件が異なります。各列の方式は画像内に記載されています。';details.appendChild(note);
  const a=document.createElement('a');a.href=ref.path;a.target='_blank';const im=document.createElement('img');im.src=ref.path;im.loading='lazy';im.alt=ref.label;a.appendChild(im);details.appendChild(a);archiveHost.appendChild(details);}
 if(__DIAGNOSIS__&&data[selected].name==='_DSF4124'){
  const details=document.createElement('details');const summary=document.createElement('summary');summary.textContent='同じデータで表示だけを変えた比較';details.appendChild(summary);
  const p=document.createElement('p');p.className='note';p.textContent='上下とも同じ復元前・現行方式3のデータ。上が当時の表示、下が今回の圧縮表示です。新試作との比較ではありません。';details.appendChild(p);
  const im=document.createElement('img');im.src='display-diagnosis.png';im.loading='lazy';im.alt='同じデータの表示条件による違い';details.appendChild(im);archiveHost.appendChild(details);
 }
};show(false);
</script>
'''.replace('__REFERENCES__',json.dumps(references,ensure_ascii=False).replace('</','<\\/')).replace(
    '__PRECISION__',json.dumps(json.loads((args.output/'precision.json').read_text())['images'] if (args.output/'precision.json').is_file() else {})).replace(
    '__DIAGNOSIS__','true' if (args.output/'display-diagnosis.png').is_file() else 'false')
    text=text.replace('</html>',BEGIN+script+END+'</html>')
    page.write_text(text)
    print(f'Added archived comparisons for {len(references)} images')


if __name__=='__main__':main()
