"""Isolate sun core/outer-gain connection without changing colour estimation."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt

from evaluate_luminance_detail import encode
from saturated_core_gain import repair_saturated_core_gain

ROOT = Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs')
INPUT = ROOT/'raw-luminance-detail/comparison'
OUTPUT = ROOT/'sun-halo-trials/comparison'
EVS = (0, -2, -4, -6, -8)
EXCERPT = (0, 2400, 192, 3000)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mono(y, data, ev):
    linear = y*float(data['exposure'])*2.**ev
    if ev == 0:
        linear = linear/(1+linear)
    linear = np.clip(linear, 0, 1)
    coded = np.where(linear <= .0031308, 12.92*linear, 1.055*linear**(1/2.4)-.055)
    from export_highlight_recovery_gallery import orient
    return Image.fromarray(orient(np.round(coded*255).astype(np.uint8), int(data['flip'])))


def summary(y, core):
    shell = binary_dilation(core) & ~core
    jumps = []
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        crossing = core[a] != core[b]
        jumps.extend(abs(np.log2(y[a][crossing]/y[b][crossing])))
    values = np.asarray(jumps)
    return dict(core_y_median=float(np.median(y[core])),
                first_shell_y_median=float(np.median(y[shell])),
                boundary_abs_ev_median=float(np.median(values)),
                boundary_abs_ev_p95=float(np.percentile(values, 95)),
                maximum_y=float(y.max()))


def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    before_hashes = {str(p): sha(p) for p in INPUT.rglob('*.png')}
    source = ROOT/'raw-luminance-affine'
    with np.load(source/'real-inputs-center/_DSF3426.npz') as z:
        data = {k: z[k].copy() for k in z.files}
    with np.load(INPUT/'overview-gain/_DSF3426/linear.npz') as z:
        old = {k: z[k].copy() for k in z.files}
    ref = old['reference_y']
    records = {}
    for method in ('ratio', 'affine'):
        current = old[method+'_applied_y']
        use = old[method+'_applied']
        ys = {'old': current, 'source': ref}
        infos = {}
        for label, mode, width in [('continue', 'continue', 64), ('fade32', 'fade', 32), ('fade64', 'fade', 64)]:
            ys[label], core, infos[label] = repair_saturated_core_gain(
                ref, current, use, data['valid'], data['cfa'], mode=mode, fade_width=width)
        distance = distance_transform_edt(~core)
        for label in ('continue', 'fade32', 'fade64'):
            unchanged = ~core if label == 'continue' else distance >= int(label[4:])
            assert np.array_equal(ys[label][unchanged], current[unchanged])
        original_rgb = data['before'].copy()
        original_rgb[use] *= (current[use]/ref[use])[..., None]
        record = dict(method=method, core_pixels=int(core.sum()), treatments={})
        for label, y in ys.items():
            directory = OUTPUT/method/label
            directory.mkdir(parents=True, exist_ok=False)
            if label == 'source':
                image = data['before'].copy()
            else:
                image = original_rgb.copy()
                changed = y != current
                image[changed] = data['before'][changed]*(y[changed]/ref[changed])[..., None]
                if label != 'old':
                    assert np.array_equal(image[~changed], original_rgb[~changed])
            for ev in EVS:
                rgb = encode(image, data, ev)
                grey = mono(y, data, ev)
                rgb.crop(EXCERPT).save(directory/f'color-ev{ev}.png')
                grey.crop(EXCERPT).save(directory/f'gray-ev{ev}.png')
                if label == 'old' and ev in (0, -2, -4):
                    with Image.open(INPUT/'overview-gain/_DSF3426'/f'{method}-ev{ev}.png') as existing:
                        assert np.array_equal(np.asarray(rgb), np.asarray(existing))
            record['treatments'][label] = summary(y, core)
            if label in infos:
                record['treatments'][label]['info'] = infos[label]
        np.savez_compressed(OUTPUT/f'{method}-linear.npz', core=core, **ys)
        records[method] = record
    after_hashes = {str(p): sha(p) for p in INPUT.rglob('*.png')}
    assert before_hashes == after_hashes
    validation = dict(existing_pngs_checked=len(before_hashes), existing_pngs_unchanged=True,
                      outside_treatment_exact=True, old_sun_png_replay_exact=True,
                      original_other_nine_locations_unchanged=True)
    (OUTPUT/'results.json').write_text(json.dumps(records, indent=2))
    (OUTPUT/'validation.json').write_text(json.dumps(validation, indent=2))
    (OUTPUT/'index.html').write_text(PAGE)
    print(json.dumps(records, indent=2), flush=True)


PAGE = r'''<!doctype html><html lang="ja"><meta charset="utf-8"><title>太陽周辺の接続比較</title>
<style>body{background:#222;color:#eee;font:15px system-ui;margin:20px}select{padding:6px;margin:6px}a{color:#9cd0ff}.panels{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:15px}.viewport{height:70vh;overflow:auto;background:#111}img{display:block;margin:auto}h2{font-size:17px}p{line-height:1.6}</style>
<h1>朝日の輪を切り分ける比較</h1><p>色の推定は変更せず、中心と周辺の明るさの接続だけを比較しています。中心へつなぐ案の内部値は推測です。<br>
元画像の偽マゼンタは今回の輝度比較の対象外です。「輝度のみ」で明るい輪・暗い芯を確認できます。<a id="source">復元なしの基準</a></p>
<select id="model"><option value="affine">一次式</option><option value="ratio">色比</option></select>
<select id="kind"><option value="color">カラー</option><option value="gray">輝度のみ</option></select>
<select id="ev"><option value="0">通常表示</option><option value="-2">−2EV</option><option value="-4" selected>−4EV</option><option value="-6">−6EV</option><option value="-8">−8EV</option></select>
<select id="fade"><option value="fade64">周辺を弱める範囲：64px</option><option value="fade32">周辺を弱める範囲：32px</option></select>
<select id="zoom"><option value="fit">全体</option><option value="1">100%</option><option value="2">200%</option><option value="4">400%</option><option value="8">800%</option></select>
<div class="panels"><section><h2>前の試作：輪が出る</h2><div class="viewport"><img id="old"></div></section><section><h2>中心へつなぐ：推測</h2><div class="viewport"><img id="continue"></div></section><section><h2>中心付近の補正を弱める</h2><div class="viewport"><img id="reduced"></div></section></div>
<script>const ids=['old','continue','reduced'];let syncing=false;
const model=document.querySelector('#model'),kind=document.querySelector('#kind'),ev=document.querySelector('#ev'),fade=document.querySelector('#fade'),zoom=document.querySelector('#zoom');
function size(){for(const id of ids){let im=document.getElementById(id),view=im.parentElement;if(!im.naturalWidth)continue;let k=zoom.value==='fit'?Math.min(view.clientWidth/im.naturalWidth,view.clientHeight/im.naturalHeight):Number(zoom.value);im.style.width=im.naturalWidth*k+'px';im.style.height=im.naturalHeight*k+'px';im.style.imageRendering=k>=1?'pixelated':'auto'}}
function update(){for(const id of ids){let label=id==='reduced'?fade.value:id,im=document.getElementById(id);im.onload=size;im.src=model.value+'/'+label+'/'+kind.value+'-ev'+ev.value+'.png';im.parentElement.scrollTo(0,0)}document.querySelector('#source').href=model.value+'/source/'+kind.value+'-ev'+ev.value+'.png'}
for(const control of [model,kind,ev,fade])control.onchange=update;zoom.onchange=size;window.onresize=size;
for(const view of document.querySelectorAll('.viewport'))view.addEventListener('scroll',()=>{if(syncing)return;syncing=true;for(const other of document.querySelectorAll('.viewport'))if(other!==view){other.scrollTop=view.scrollTop;other.scrollLeft=view.scrollLeft}requestAnimationFrame(()=>syncing=false)});update();</script></html>'''

if __name__ == '__main__':
    main()
