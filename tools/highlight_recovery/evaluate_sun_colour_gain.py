"""Compare trial-3-equivalent colour and freshly calculated sun luminance gains.

Diagnostic prototype v0.1.0. Frozen RAW-derived targets are not re-estimated.
All output is new; saturated core values are not claimed as measurements.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

from evaluate_highlight_masked_rgb import headroom_weight, masked_recovery
from evaluate_highlight_recovery import camera_to_srgb
from evaluate_luminance_detail import encode
from evaluate_sun_core_connection import mono, summary
from highlight_chroma_frame import refine_frame
from highlight_gate_trials import retain_green
from luminance_gain_application import apply_low_frequency_gain
from saturated_core_gain import repair_saturated_core_gain

VERSION = '0.1.0'
YCOEF = np.array([.2126, .7152, .0722])
EVS = (0, -2, -4, -6, -8)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_cpu(entry):
    """Reproduce trial-3 preparation with PV1 decoding explicitly on CPU."""
    import libraw_enhanced as lre
    from cores import decode_profile as D
    from evaluate_highlight_recovery import old_helpers, sensor_metadata
    import highlight_trial_native as native
    _, plateau, _, _ = old_helpers()
    import _decode_baseline_helper as H
    path = Path(entry['path'])
    kw = D.postprocess_kwargs(D.get_profile(D.PV1), lre)
    kw.update(output_color=lre.ColorSpace.Raw, defringe=False, defringe_green=False,
              axial_ca_correction=False, lateral_ca_correction=False,
              use_gpu_acceleration=False)
    with H.suppress_native_output(), lre.imread(str(path)) as decoder:
        size = decoder.sizes
        raw = np.asarray(decoder.raw_image).reshape(size.raw_height, size.raw_width).copy()
        v0 = decoder.postprocess(**{**kw, 'highlight_mode': 0})
        info = decoder.signal_metadata
        matrix = decoder.color_matrix_prophoto
    if info is None or info['black_levels'] is None or info['spatial_black_levels']:
        raise RuntimeError('Unsupported RAW black levels')
    os.environ['LIBRAW_ENHANCED_V10L'] = '0'  # v3 is replayed against the old recover_highlights
    with H.suppress_native_output(), lre.imread(str(path)) as decoder:
        v3 = decoder.postprocess(**{**kw, 'highlight_mode': 3})
    black = np.asarray(info['black_levels'][:3], np.float32)
    data = dict(path=path, mat=matrix, black=float(black.min()), black_levels=black,
                wb=info['white_balance'], maximum=info['normalization_maximum'],
                thr=info['saturation_threshold'])
    replay = native.recover(v0, data['thr'])
    if not np.allclose(replay, v3, atol=2e-6, rtol=1e-6):
        raise RuntimeError('CPU native recovery replay differs from PV1')
    del v0, v3, replay
    meta = sensor_metadata(path)
    pattern = np.asarray(meta['raw_pattern'], np.uint8)
    period = len(pattern)
    cfa_full = pattern[np.arange(raw.shape[0])[:, None] % period,
                       np.arange(raw.shape[1])[None, :] % period]
    clipped_full, _, _ = plateau.clip_map(raw, cfa_full, data['black'], meta['white'])
    visible = np.s_[meta['top_margin']:meta['top_margin']+meta['height'],
                    meta['left_margin']:meta['left_margin']+meta['width']]
    cfa, clipped = cfa_full[visible], clipped_full[visible]
    mosaic = (raw[visible].astype(np.float32)-black[cfa])/data['maximum']
    wb = np.asarray(data['wb'], np.float32)
    before = native.demosaic(mosaic, path, wb, data['maximum'])
    current = native.recover(before, data['thr'], white_average=False)
    return data, meta, cfa, clipped, mosaic, wb, before, current


def compare(rgb, transform, targets, data):
    """Recalculate the gain from colour RGB and fixed targets/support."""
    ref = np.asarray(rgb) @ (YCOEF @ transform)
    images, arrays, diagnostics = {'colour': rgb}, {'reference_y': ref}, {}
    for method in ('ratio', 'affine'):
        # Preserve the old RAW-derived applied support; reject any newly invalid reference.
        eligible = targets[method+'_applied'] & np.isfinite(ref) & (ref > 1e-6)
        current, use, gain_info = apply_low_frequency_gain(ref, targets[method], eligible)
        faded, core, fade_info = repair_saturated_core_gain(ref, current, use, data['valid'], data['cfa'], mode='fade', fade_width=64)
        for label, result in ((method, faded), (method+'-smooth', current)):
            image = rgb.copy()
            image[use] *= (result[use]/ref[use])[..., None]
            images[label] = image
        arrays.update({method+'_y': faded, method+'_smoothed_y': current,
                       method+'_applied': use, method+'_core': core})
        diagnostics[method] = {'gain': gain_info, 'fade': fade_info, 'boundary': summary(faded, core),
                               'support_lost_to_new_reference': int((targets[method+'_applied'] & ~use).sum()),
                               'outside_use_exact': bool(np.array_equal(image[~use], rgb[~use])),
                               'colour_boundary': summary(ref, core), 'smoothed_boundary': summary(current, core)}
    return images, arrays, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--targets', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(args.manifest.read_text())
    entry = next(e for e in manifest['added_samples']['raw'] if e['name'] == '_DSF3426')
    paths = [args.manifest, Path(entry['path']), args.input, args.targets]
    scripts = Path(__file__).parent
    paths += [scripts / n for n in ('evaluate_sun_colour_gain.py', 'analyze_highlight_hydrangea.py',
        'evaluate_highlight_masked_rgb.py', 'evaluate_highlight_recovery.py', 'highlight_gate_trials.py',
        'highlight_chroma_frame.py', 'highlight_chroma_field.py', 'luminance_gain_application.py',
        'saturated_core_gain.py', 'evaluate_luminance_detail.py', 'evaluate_sun_core_connection.py',
        'export_highlight_recovery_gallery.py', 'highlight_trial_native.py')]
    core = scripts.parent/'external/libraw_enhanced/core'
    paths += [core/n for n in ('libraw_wrapper.cpp', 'cpu_accelerator.cpp', 'camera_matrices.cpp',
                               'accelerator.h', 'cpu_accelerator.h', 'camera_matrices.h', 'metal/constants.h')]
    paths += [scripts.parent/'cores/decode_profile.py', scripts.parent/'scripts/highlight_sensor_metadata.cpp']
    hashes = {str(p): sha(p) for p in paths}
    if hashes[str(Path(entry['path']))] != entry['sha256']:
        raise ValueError('Source RAW does not match the manifest')
    cv2.setNumThreads(2)
    print('Decoding full frame', flush=True)
    data, meta, cfa, clipped, raw, wb, before, current = prepare_cpu(entry)
    with np.load(args.input, allow_pickle=False) as z:
        probe = {k: z[k].copy() for k in z.files}
    with np.load(args.targets, allow_pickle=False) as z:
        targets = {k: z[k].copy() for k in z.files}
    y, x, h, w = map(int, probe['box']); sl = np.s_[y:y+h, x:x+w]
    rgb_difference = np.abs(before[sl].astype(np.float64)-probe['before'])
    rgb_replay = {'max_abs': float(rgb_difference.max()), 'mean_abs': float(rgb_difference.mean()), 'p99_abs': float(np.quantile(rgb_difference, .99)),
                  'note': 'Previous unrecovered probe uses PV1; colour baseline uses trial-3 native bridge.'}
    if not np.array_equal(cfa[sl], probe['cfa']) or not np.array_equal(~clipped[sl], probe['valid']):
        raise ValueError('Frozen RAW CFA or saturation support differs')
    own = np.take_along_axis(before[sl], probe['cfa'][..., None], axis=-1)[..., 0]
    own_error = np.abs(own - probe['mosaic']*probe['wb'][probe['cfa']])
    rgb_replay['valid_measured_cfa_max_abs'] = float(own_error[probe['valid'] & (probe['mosaic'] >= 0)].max())
    rgb_replay['valid_measured_cfa_p99_abs'] = float(np.quantile(own_error[probe['valid'] & (probe['mosaic'] >= 0)], .99))
    if not np.allclose(wb[:3], probe['wb'], rtol=0, atol=1e-7):
        raise ValueError('Frozen white balance differs')
    if not np.allclose(raw[sl], probe['mosaic'], rtol=0, atol=1e-7):
        raise ValueError('Frozen normalized RAW mosaic differs')
    transform = camera_to_srgb(data['mat'])
    if not np.allclose(transform, probe['transform'], rtol=0, atol=1e-12) or int(meta['flip']) != int(probe['flip']):
        raise ValueError('Frozen transform or orientation differs')
    weight = headroom_weight(raw, cfa, clipped, (meta['white'] - data['black_levels']) / data['maximum'])
    del raw, cfa, clipped, wb; gc.collect()
    source = np.lib.format.open_memmap(args.output/'source-linear.npy', mode='w+', dtype=np.float32, shape=before.shape)
    changed = 0
    for row in range(0, len(weight), 128):
        block = np.s_[row:row+128]
        old = masked_recovery(before[block], current[block], weight[block])
        source[block], detail = retain_green(before[block], current[block], old, weight[block])
        changed += detail['direct_changed']
    source.flush()
    del before, current, data; gc.collect()
    destination = np.lib.format.open_memmap(args.output/'colour-linear.npy', mode='w+', dtype=np.float32, shape=source.shape)
    print('Refining full-frame colour field', flush=True)
    _, field_info = refine_frame(source, weight, transform, prior_weakening=0, out=destination,
        progress=lambda row, height: print(f'colour {row}/{height}', flush=True) if row % 2048 == 0 or row == height else None)
    destination.flush()
    colour = destination[sl].copy()
    del source, destination, weight; gc.collect()
    images, arrays, diagnostics = compare(colour, transform, targets, probe)
    np.savez_compressed(args.output/'comparison-linear.npz', colour=colour, **arrays)
    for label, image in images.items():
        folder = args.output/label; folder.mkdir()
        yy = (arrays['reference_y'] if label == 'colour' else
              arrays[label.removesuffix('-smooth')+('_smoothed_y' if label.endswith('-smooth') else '_y')])
        for ev in EVS:
            encode(image, probe, ev).crop((0, 2400, 192, 3000)).save(folder/f'color-ev{ev}.png')
            mono(yy, probe, ev).crop((0, 2400, 192, 3000)).save(folder/f'gray-ev{ev}.png')
    after = {str(p): sha(p) for p in paths}
    if hashes != after: raise RuntimeError('An input or script changed during processing')
    record = {'version': VERSION, 'execution': 'CPU; PV1 postprocess explicitly sets use_gpu_acceleration=False; native bridge CPUAccelerator', 'source': entry['path'], 'box': probe['box'].tolist(),
              'viewer_oriented_crop': [0, 2400, 192, 3000], 'flip': int(probe['flip']), 'exposure': float(probe['exposure']),
              'transform': transform.tolist(), 'direct_changed': changed, 'field': field_info,
              'methods': diagnostics, 'prior_pv1_rgb_difference': rgb_replay, 'input_and_code_sha256': hashes, 'inputs_unchanged': hashes == after,
              'note': 'Core luminance and detail are not measured or recovered. Normal uses display tone mapping; negative EV uses linear exposure then sRGB encoding.'}
    (args.output/'results.json').write_text(json.dumps(record, indent=2, ensure_ascii=False))
    (args.output/'index.html').write_text(PAGE)
    print(json.dumps(record, indent=2), flush=True)


PAGE = '''<!doctype html><html lang="ja"><meta charset="utf-8"><title>太陽の色と輝度の比較</title>
<style>body{background:#222;color:#eee;font:15px system-ui;margin:20px}select{padding:6px;margin:6px}.panels{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:15px}.viewport{height:75vh;overflow:auto;background:#111}img{display:block;margin:auto}h2{font-size:17px}</style>
<h1>太陽周辺：色補正のみと輝度補正の比較</h1><p>左右は同じ色基準。右はRAWからの既存推定値に対し、新しい基準でゲインを計算し、中心近傍64pxを抑制。飽和した中心の明るさや細部を実測復元したものではありません。通常表示はトーン圧縮あり、露出を下げた表示は圧縮なし。</p>
<select id="model"><option value="affine">一次式</option><option value="ratio">色比</option></select><select id="kind"><option value="color">カラー</option><option value="gray">輝度のみ</option></select><select id="ev"><option value="0">通常表示</option><option value="-2">−2EV</option><option value="-4" selected>−4EV</option><option value="-6">−6EV</option><option value="-8">−8EV</option></select><select id="zoom"><option value="fit">全体</option><option value="1">100%</option><option value="4">400%</option><option value="8">800%</option></select>
<div class="panels"><section><h2>色補正のみ</h2><div class="viewport"><img id="colour"></div></section><section><h2>色補正＋輝度・抑制なし</h2><div class="viewport"><img id="smooth"></div></section><section><h2>色補正＋輝度・周辺抑制64px</h2><div class="viewport"><img id="gain"></div></section></div>
<script>const ids=['colour','smooth','gain'],model=document.querySelector('#model'),kind=document.querySelector('#kind'),ev=document.querySelector('#ev'),zoom=document.querySelector('#zoom');let syncing=false;function size(){for(const id of ids){const im=document.getElementById(id),view=im.parentElement;if(!im.naturalWidth)continue;const k=zoom.value==='fit'?Math.min(view.clientWidth/im.naturalWidth,view.clientHeight/im.naturalHeight):Number(zoom.value);im.style.width=im.naturalWidth*k+'px';im.style.height=im.naturalHeight*k+'px';im.style.imageRendering=k>=1?'pixelated':'auto'}}function update(){for(const id of ids){const im=document.getElementById(id);im.onload=size;im.src=(id==='gain'?model.value:id==='smooth'?model.value+'-smooth':id)+'/'+kind.value+'-ev'+ev.value+'.png'}}for(const c of [model,kind,ev])c.onchange=update;zoom.onchange=()=>{size();for(const v of document.querySelectorAll('.viewport')){v.scrollLeft=(v.scrollWidth-v.clientWidth)/2;v.scrollTop=(v.scrollHeight-v.clientHeight)/2}};window.onresize=size;for(const v of document.querySelectorAll('.viewport'))v.addEventListener('scroll',()=>{if(syncing)return;syncing=true;for(const o of document.querySelectorAll('.viewport'))if(o!==v){o.scrollTop=v.scrollTop;o.scrollLeft=v.scrollLeft}requestAnimationFrame(()=>syncing=false)});update()</script></html>'''

if __name__ == '__main__':
    main()
