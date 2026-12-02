"""CPU-only causal diagnostic: restore the measured CFA channel of cached RGB arrays."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from evaluate_luminance_detail import encode
from evaluate_sun_core_connection import mono

YCOEF = np.array([.2126, .7152, .0722])
VERSION = '0.1.1'
SUN = Path('/private/tmp/shadewave-sun-no-rb/linear.npz')
PROBE = Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz')
PETALS = Path('/private/tmp/shadewave-no-rb-purple-control/petals/linear.npz')


def restore(rgb, mosaic, cfa, wb, valid):
    """Replace only the valid, measured CFA component; preserve signed HDR values."""
    rgb, mosaic, cfa, wb, valid = map(np.asarray, (rgb, mosaic, cfa, wb, valid))
    if (rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype.kind != 'f'
            or mosaic.shape != rgb.shape[:2] or cfa.shape != mosaic.shape
            or valid.shape != mosaic.shape or valid.dtype.kind != 'b'
            or cfa.dtype.kind not in 'iu' or np.any((cfa < 0) | (cfa > 2))
            or wb.shape != (3,) or not all(np.isfinite(v).all() for v in (rgb, mosaic, wb))):
        raise ValueError('Expected finite floating RGB, matching CFA/mosaic/boolean validity, and three WB gains')
    out = rgb.copy()
    y, x = np.nonzero(valid)
    out[y, x, cfa[y, x]] = (mosaic * wb[cfa])[y, x]
    return out


def stats(a):
    a = np.asarray(a)
    if not a.size:
        return {'count': 0}
    return {'count': int(a.size), 'mean_abs': float(np.mean(np.abs(a))),
            'p95_abs': float(np.quantile(np.abs(a), .95)), 'max_abs': float(np.max(np.abs(a)))}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(rgb, restored, data, region):
    valid, cfa = data['valid'], data['cfa']
    measured = data['mosaic'] * data['wb'][cfa]
    own = np.take_along_axis(rgb, cfa[..., None], -1)[..., 0]
    delta = restored - rgb
    dy = delta @ (YCOEF @ data['transform'])
    a, b = rgb @ data['transform'].T, restored @ data['transform'].T
    # Linear RGB direction angle, independent of display clipping; undefined at zero.
    norm = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    angle = np.zeros(norm.shape, dtype=np.float64)
    good = norm > 1e-12
    angle[good] = np.degrees(np.arccos(np.clip(np.sum(a * b, axis=-1)[good] / norm[good], -1, 1)))
    mask = region & valid
    phases = {}
    for y in range(6):
        for x in range(6):
            phase = np.zeros(mask.shape, bool); phase[y::6, x::6] = True
            phases[f'{y},{x}'] = stats(dy[mask & phase])
    return {'valid_residual_before': stats((own-measured)[mask]),
            'valid_residual_after': stats((np.take_along_axis(restored,cfa[...,None],-1)[...,0]-measured)[mask]),
            'Y_change': stats(dy[mask]), 'linear_rgb_direction_degrees': stats(angle[mask & good]),
            'Y_change_by_6x6_crop_phase': phases,
            'negative_measured_valid': int((mask & (measured < 0)).sum()),
            'negative_rgb_components_before': int((rgb[region] < 0).sum()),
            'negative_rgb_components_after': int((restored[region] < 0).sum())}, dy, angle


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sun', type=Path, default=SUN); p.add_argument('--probe', type=Path, default=PROBE)
    p.add_argument('--petals', type=Path, default=PETALS)
    p.add_argument('--output', type=Path, default=(_paths.SHADEWAVE / 'tests/results/no-rb-cfa-restore'))
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=False)
    paths = [a.sun, a.probe, a.petals]; hashes = {str(p): sha(p) for p in paths}
    report = {'version': VERSION, 'code_sha256': sha(Path(__file__)), 'purpose': 'Causal diagnostic only; no Y constraint, no reconstruction claim.', 'inputs_sha256': hashes, 'regions': {}}
    for label, path, names in [('sun', a.sun, ('old_colour','new_colour','old-affine','new-affine')), ('petals', a.petals, ('old','new'))]:
        with np.load(path) as z: data = {k:z[k].copy() for k in z.files}
        if label == 'sun':
            with np.load(a.probe) as z: probe = {k:z[k].copy() for k in ('wb','flip','exposure','mosaic','cfa','valid','transform')}
            for k in ('mosaic','cfa','valid','transform'):
                if not np.array_equal(data[k], probe[k]): raise ValueError(f'cached sun {k} differs from probe')
            data.update({k:probe[k] for k in ('wb','flip','exposure')})
            region = distance_transform_edt(~data['core']) <= 16
        else:
            # Petal crop is already aligned; use neutral display metadata only for visualization.
            data.update(exposure=1., flip=0); region = np.ones(data['valid'].shape, bool)
        d = a.output / label; d.mkdir(); arrays = {}; report['regions'][label] = {}
        for name in names:
            rgb = data[name]; result = restore(rgb, data['mosaic'], data['cfa'], data['wb'], data['valid'])
            record, dy, angle = measure(rgb, result, data, region)
            report['regions'][label][name] = record
            arrays[name+'_restored'] = result; arrays[name+'_delta_y'] = dy.astype(np.float32); arrays[name+'_angle_deg'] = angle.astype(np.float32)
            for variant, img in [('candidate',rgb),('restored',result)]:
                for ev in (0,-6,-8):
                    for mode in ('color','gray'):
                        image = encode(img, data, ev) if mode == 'color' else mono(img @ (YCOEF @ data['transform']), data, ev)
                        if label == 'sun': image = image.crop((0,2400,192,3000))
                        image.save(d / f'{name}-{variant}-{mode}-{ev}.png')
            # Signed Y and angle maps are stored unscaled in NPZ, with visual maps for inspection.
            for metric, values in [('delta-y',dy),('angle',angle)]:
                v = np.abs(values); scale = max(float(np.quantile(v[region], .99)), 1e-12)
                image = Image.fromarray(np.uint8(np.clip(v / scale, 0, 1) * 255))
                image.save(d / f'{name}-{metric}-map.png')
                record[metric+'_map_p99_scale'] = scale
        np.savez_compressed(d/'diagnostic.npz', **arrays, region=region)
    if hashes != {str(p):sha(p) for p in paths}: raise RuntimeError('Input changed')
    (a.output/'results.json').write_text(json.dumps(report, indent=2))
    (a.output/'index.html').write_text(PAGE)


PAGE = r"""<!doctype html><html lang="ja"><meta charset="utf-8"><title>実測成分を戻す対照</title>
<style>body{background:#222;color:#eee;font:15px system-ui;margin:18px}select{padding:6px;margin:4px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}.pane{height:70vh;overflow:auto}img{display:block;margin:auto}h2{font-size:16px}</style>
<h1>実測CFAの1成分だけを戻す対照</h1><p>左は候補、右は有効な実測成分だけを戻した画像。原因を調べる対照です。明るさ・色・画素間の連続性を保証する復元ではありません。花は診断用の共通露出です。</p>
<select id="choice"><option value="sun/new-affine">太陽：R/B混合なし＋一次式Y</option><option value="sun/old-affine">太陽：既存③＋一次式Y</option><option value="sun/new_colour">太陽：R/B混合なし・色のみ</option><option value="sun/old_colour">太陽：既存③・色のみ</option><option value="petals/new">花びら：R/B混合なし</option><option value="petals/old">花びら：既存③</option></select>
<select id="kind"><option value="color">カラー</option><option value="gray">輝度のみ</option></select><select id="ev"><option value="0">通常</option><option value="-6" selected>−6EV</option><option value="-8">−8EV</option></select><select id="zoom"><option value="fit">全体</option><option value="1">100%</option><option value="4" selected>400%</option><option value="8">800%</option></select>
<div class="pair"><section><h2>候補</h2><div class="pane"><img></div></section><section><h2>実測1成分を戻す</h2><div class="pane"><img></div></section></div>
<script>const C=document.querySelector('#choice'),K=document.querySelector('#kind'),E=document.querySelector('#ev'),Z=document.querySelector('#zoom'),I=[...document.images],V=[...document.querySelectorAll('.pane')];let syncing=false;function size(){I.forEach((im,i)=>{if(!im.naturalWidth)return;let k=Z.value==='fit'?Math.min(V[i].clientWidth/im.naturalWidth,V[i].clientHeight/im.naturalHeight):Number(Z.value);im.style.width=im.naturalWidth*k+'px';im.style.height=im.naturalHeight*k+'px';im.style.imageRendering=k>=1?'pixelated':'auto';V[i].scrollLeft=(V[i].scrollWidth-V[i].clientWidth)/2;V[i].scrollTop=(V[i].scrollHeight-V[i].clientHeight)/2})}function update(){I.forEach((im,i)=>{im.onload=size;im.src=C.value+'-'+(i?'restored':'candidate')+'-'+K.value+'-'+E.value+'.png'})}[C,K,E].forEach(c=>c.onchange=update);Z.onchange=size;window.onresize=size;V.forEach(v=>v.addEventListener('scroll',()=>{if(syncing)return;syncing=true;V.filter(o=>o!==v).forEach(o=>{o.scrollLeft=v.scrollLeft;o.scrollTop=v.scrollTop});requestAnimationFrame(()=>syncing=false)}));update();</script></html>"""

if __name__ == '__main__': main()
