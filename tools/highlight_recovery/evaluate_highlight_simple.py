#!/usr/bin/env python3
"""Three-frame review of the simple CFA trial, with the CPU decoder held fixed."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import time

import cv2
import numpy as np

from evaluate_highlight_recovery import load_native, old_helpers, sensor_metadata, camera_to_srgb, display
from export_highlight_recovery_gallery import inventory, orient, linear_display
import highlight_recovery_simple as S
import highlight_trial_native as N

CASES = {
    '_DSF4124': ('紫陽花', [('花びら',3168,6528,300), ('葉の反射',4300,1850,600)]),
    'IMGP1858': ('空', [('空の勾配',1600,4150,600), ('明るい空',2450,5100,600)]),
    '_DSF5366': ('太陽', []),
}
STAGES = {'baseline':'現行・白の均しなし', 'trial':'単純試作'}
VIEWS = {'ev0':1., 'evm2':.25, 'evm4':.0625}


def stats(a, b):
    diff = np.abs(a[::4, ::4] - b[::4, ::4])
    return dict(p99=float(np.quantile(diff,.99)), sampled_max=float(diff.max()))


def write_image(path, rgb):
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise IOError(f'Could not write {path}')


def write_views(directory, stage, rgb, transform, exposure, flip, crops):
    h, w = rgb.shape[:2]
    factor = min(1., 1920/max(h,w))
    full = cv2.resize(rgb, (round(w*factor),round(h*factor)), interpolation=cv2.INTER_AREA)
    for key, gain in VIEWS.items():
        render = display if key == 'ev0' else linear_display
        write_image(directory/f'{stage}_full_{key}.jpg', orient(render(full,transform,exposure*gain),flip))
        for i, (_,y,x,s) in enumerate(crops):
            crop = rgb[y:y+s,x:x+s]
            write_image(directory/f'{stage}_crop{i}_{key}.png', orient(render(crop,transform,exposure*gain),flip))


def evaluate(entry, output):
    name = entry['name']
    directory = output/name
    directory.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f'{name}: decoding', flush=True)
    d = load_native(entry['path'])
    m = sensor_metadata(d['path'])
    native = d.pop('v0'); current = d.pop('v3'); raw = d.pop('raw')
    h,w = native.shape[:2]; oy,ox = m['top_margin'],m['left_margin']
    if (h,w)!=(m['height'],m['width']):
        raise ValueError(f'Unsupported output geometry for {name}')
    pattern = np.asarray(m['raw_pattern'],np.uint8); p = len(pattern)
    cfa_full = pattern[np.arange(raw.shape[0])[:,None]%p,np.arange(raw.shape[1])[None,:]%p]
    _,PM,_,_ = old_helpers()
    clipped_full,_,peaks = PM.clip_map(raw,cfa_full,d['black'],m['white'])
    sl = np.s_[oy:oy+h,ox:ox+w]
    cfa = np.ascontiguousarray(cfa_full[sl]); clipped = np.ascontiguousarray(clipped_full[sl])
    mosaic = raw[sl].astype(np.float32)
    mosaic -= d['black_levels'][cfa]
    mosaic /= d['maximum']
    del cfa_full,clipped_full,raw
    wb = np.asarray(d['wb'],np.float32)
    yy,xx = np.mgrid[0:h:11,0:w:11]
    channels = cfa[yy,xx]
    expected = mosaic[yy,xx]*wb[channels]
    observed = native[yy,xx,channels]
    valid = (expected>.05)&(expected<.8)
    alignment = float(np.quantile(abs(expected[valid]-observed[valid])/expected[valid],.95))
    if alignment > .01:
        raise ValueError(f'RAW alignment failed: {name}: {alignment}')

    # First validate the extracted current algorithm against the actual decode.
    control = N.recover(native,d['thr'])
    replay = stats(control,current)
    if replay['p99'] > 1e-5 or replay['sampled_max'] > .002:
        raise ValueError(f'Current recovery replay disagrees with native: {name}: {replay}')
    del control,current
    transform = camera_to_srgb(d['mat'])
    exposure = float(np.clip(.7/max(float(np.percentile(native[::8,::8]@transform[1],95)),1e-6),.05,8.))
    print(f'{name}: {int(clipped.sum()):,} clipped CFA sites; reconstructing',flush=True)
    diag = {}
    recovered = S.reconstruct(mosaic,cfa,clipped,ceiling=(m['white']-d['black_levels'])/d['maximum'],diagnostics=diag)
    if not np.array_equal(recovered[~clipped],mosaic[~clipped]) or np.any(recovered[clipped]<mosaic[clipped]) or not np.isfinite(recovered).all():
        raise ValueError(f'CFA preservation failed: {name}')

    label,crops = CASES[name]
    if not crops:
        # The solar disk is the strongest coherent clipping region in this frame.
        density = cv2.blur(clipped.astype(np.float32),(101,101))
        _,_,_,(x,y) = cv2.minMaxLoc(density)
        # The maximum can be a flat plateau: centre its largest connected region.
        _,labels,components,centres = cv2.connectedComponentsWithStats((density>=.9*density.max()).astype(np.uint8))
        if len(components)>1:
            x,y = np.round(centres[1+np.argmax(components[1:,cv2.CC_STAT_AREA])]).astype(int)
        del density,labels
        crops = [('太陽と周辺',y-240,x-240,480),('太陽中心',y-90,x-90,180)]
    crops = [(title,int(np.clip(y,0,h-s)),int(np.clip(x,0,w-s)),s) for title,y,x,s in crops]
    print(f'{name}: common native CPU demosaic',flush=True)
    cpu = N.demosaic(mosaic,d['path'],wb,d['maximum'])
    demosaic_delta = stats(cpu,native)
    del native
    baseline = N.recover(cpu,d['thr'],white_average=False)
    del cpu
    write_views(directory,'baseline',baseline,transform,exposure,m['flip'],crops)
    trial = N.demosaic(recovered,d['path'],wb,d['maximum'])
    if not np.isfinite(trial).all():
        raise ValueError(f'Nonfinite reconstructed RGB: {name}')
    write_views(directory,'trial',trial,transform,exposure,m['flip'],crops)

    linear = N.ROOT/'tests/results/highlight_simple'/output.name/name
    linear.mkdir(parents=True,exist_ok=True)
    for i, (_,y,x,s) in enumerate(crops):
        roi = np.s_[y:y+s,x:x+s]
        np.savez_compressed(linear/f'crop{i}.npz',baseline=baseline[roi],trial=trial[roi],
                            raw=mosaic[roi],recovered=recovered[roi],cfa=cfa[roi],clipped=clipped[roi],
                            transform=transform,exposure=exposure)
    result = dict(name=name,label=label,crops=crops,shape=[h,w],flip=m['flip'],exposure=exposure,
                  alignment_p95=alignment,native_recovery_replay=replay,cpu_vs_decode=demosaic_delta,
                  raw_peaks={int(c):[int(v) for v in values] for c,values in peaks.items()},
                  reconstruction=diag,seconds=time.perf_counter()-t0)
    (directory/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(f'{name}: {result["seconds"]:.1f}s; {diag}',flush=True)
    return result


def index(output, results, *, title='RAW ハイライト単純試作', stages=STAGES):
    body = []
    for r in results:
        name=html.escape(r['name']); label=html.escape(r['label'])
        body.append(f'<section><h2>{label} · {name}</h2>')
        for kind,title in [('full','全体')]+[(f'crop{i}',c[0]) for i,c in enumerate(r['crops'])]:
            body.append(f'<h3>{html.escape(title)}</h3><div class="pair">')
            ext = 'jpg' if kind=='full' else 'png'
            for stage,caption in stages.items():
                base = f'{name}/{stage}_{kind}'
                body.append(f'<figure><figcaption>{caption}</figcaption><a href="{base}_ev0.{ext}">'
                            f'<img loading="lazy" src="{base}_ev0.{ext}" data-base="{base}" data-ext="{ext}"></a></figure>')
            body.append('</div>')
        body.append('</section>')
    page = '''<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>__TITLE__</title>
<style>body{background:#171717;color:#eee;font:16px system-ui;margin:1.2rem auto;max-width:1280px;padding:0 1rem}
header{position:sticky;top:0;background:#171717;padding:.6rem 0;z-index:1}button{margin-right:.5em}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:.65rem}figure{margin:0;min-width:0}
figcaption{margin:.3em 0}img{max-width:100%;height:auto;display:block}section{margin:2rem 0 3rem}
</style><header><strong>__TITLE__</strong>&emsp;
<button onclick="view('ev0')">EV 0 · 圧縮表示</button><button onclick="view('evm2')">−2 EV · 圧縮なし</button>
<button onclick="view('evm4')">−4 EV · 圧縮なし</button></header>
<p>両方とも同じCPUデモザイクと表示条件。切り抜きはクリックで元画素を表示できます。</p>
''' + '\n'.join(body) + '''<script>function view(ev){for(const img of document.querySelectorAll('img[data-base]')){
img.src=img.dataset.base+'_'+ev+'.'+img.dataset.ext;img.parentElement.href=img.src;}}</script></html>'''
    (output/'index.html').write_text(page.replace('__TITLE__', html.escape(title)))
    (output/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--names',nargs='+',choices=CASES,default=list(CASES))
    args=parser.parse_args()
    cv2.setNumThreads(2)
    entries={e['name']:e for e in inventory()}
    results=[evaluate(entries[name],args.output) for name in args.names]
    index(args.output,results)
