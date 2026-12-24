"""Local image diagnostics for separate ratio/affine luminance branches.

RGB is scaled only to inspect the effect of replacing Y. This is not a complete
highlight recovery candidate: unsupported pixels retain the reference, and
changes outside clipping are intentionally visible rather than hidden by a mask.
"""
from __future__ import annotations

import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate_highlight_recovery import camera_to_srgb, display
from export_highlight_recovery_gallery import linear_display, orient
from highlight_luminance_colour import estimate_colour
from highlight_affine_luminance import estimate_affine, reconstruct_affine
from highlight_raw_luminance import reconstruct_luminance

ROOT = _paths.SHADEWAVE
BASE = Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-affine')
GREEN = Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/highlight-green-fullframe')
YCOEF = np.array([.2126, .7152, .0722])
VERSION = '0.1.1'


def old_probes():
    with np.load(BASE.parent/'raw-luminance-pilot/IMGP1858-real-strip.npz') as z:
        mosaic, cfa, valid, box = (z[k].copy() for k in ('raw', 'cfa', 'valid', 'box'))
    info = json.loads((GREEN/'IMGP1858/source.json').read_text())
    transform = np.array(info['transform'])
    y, x, h, w = map(int, box)
    rgb = np.load(GREEN/'IMGP1858/green-linear.npy', mmap_mode='r')[y:y+h, x:x+w].copy()
    coeff = (YCOEF @ transform)*[2.1171875, 1., 1.69140625]
    yield 'IMGP1858-sky', dict(mosaic=mosaic, cfa=cfa, valid=valid, coeff=coeff,
        transform=transform, before=rgb, exposure=info['exposure'], flip=0, box=box,
        wb=np.array([2.1171875, 1., 1.69140625]), reference_label='③', profile_axis=0)
    with np.load(ROOT/'tests/results/highlight_recovery_v3/cache/flower_petals.npz') as z:
        box = (3168, 6528, 300, 300)
        y, x, h, w = box
        oy, ox = map(int, z['origin'])
        sl = np.s_[y-oy:y-oy+h, x-ox:x-ox+w]
        cfa = z['cfa'][sl].copy()
        mosaic = (z['mosaic'][sl].astype(float)-z['black_levels'][cfa])/float(z['maximum'])
        valid = ~z['clipped'][sl]
        transform = camera_to_srgb(z['matrix'])
        wb = z['wb'].copy()
        coeff = (YCOEF @ transform)*wb
    info = json.loads((GREEN/'_DSF4124/source.json').read_text())
    rgb = np.load(GREEN/'_DSF4124/green-linear.npy', mmap_mode='r')[y:y+h, x:x+w].copy()
    yield '_DSF4124-petals', dict(mosaic=mosaic, cfa=cfa, valid=valid, coeff=coeff,
        transform=transform, before=rgb, exposure=info['exposure'], flip=info['flip'],
        wb=wb, box=box, reference_label='③', profile_axis=0)


def summarize(a):
    v = np.asarray(a)
    v = v[np.isfinite(v)]
    return dict(min=float(v.min()), median=float(np.median(v)), max=float(v.max())) if v.size else None


def evaluate(name, data, output):
    directory = output/name
    directory.mkdir(parents=True, exist_ok=False)
    m, cfa, valid, coeff = (data[k] for k in ('mosaic', 'cfa', 'valid', 'coeff'))
    base, transform = data['before'], data['transform']
    q, anchors, distance, rgb, qinfo = estimate_colour(m, cfa, valid, coeff)
    a, b, aanchors, adistance, ainfo = estimate_affine(rgb, anchors, coeff)
    reference_y = base @ (YCOEF @ transform)
    ys = dict(reference=reference_y)
    supports = {}
    details = {}
    if qinfo['available']:
        ys['ratio'], supports['ratio'], details['ratio'] = reconstruct_luminance(m, cfa, valid, q, coeff)
    if ainfo['available']:
        ys['affine'], supports['affine'], details['affine'] = reconstruct_affine(m, cfa, valid, a, b, coeff)
    record = dict(name=name, version=VERSION, box=np.asarray(data['box']).tolist(), flip=int(data['flip']),
        exposure=float(data['exposure']), reference_label=str(data['reference_label']),
        q=qinfo, affine=ainfo, raw_sites=int(m.size), clipped_sites=int((~valid).sum()), methods={})
    saved = dict(mosaic=m, cfa=cfa, valid=valid, q_anchors=anchors, q_distance=distance,
                 affine_anchors=aanchors, affine_distance=adistance, **ys)
    applied_profiles = dict(reference=reference_y)
    for method, y in ys.items():
        result = base.copy()
        if method != 'reference':
            use = supports[method] & np.isfinite(y) & (y > 0) & (reference_y > 1e-6)
            result[use] *= (y[use]/reference_y[use])[..., None]
            d = details[method]
            record['methods'][method] = dict(supported_fraction=float(supports[method].mean()),
                applied_fraction=float(use.mean()), negative_y=int((y < 0).sum()),
                y_change=summarize(y[use]-reference_y[use]),
                intercept_variance_factor=summarize(d['intercept_variance_factor'][supports[method]]))
            predicted = q*y[..., None] if method == 'ratio' else a*y[..., None]+b
            own_prediction = np.take_along_axis(predicted, cfa[..., None], -1)[..., 0]
            clipped_support = (~valid) & supports[method] & np.isfinite(own_prediction)
            lower_fail = clipped_support & (own_prediction < m-1e-6)
            actual_own = np.take_along_axis(result, cfa[..., None], -1)[..., 0]/data['wb'][cfa]
            changed_valid = valid & use
            record['methods'][method].update(
                model_negative_camera_rgb=int((supports[method] & (predicted.min(-1) < 0)).sum()),
                clipped_model_evaluated=int(clipped_support.sum()),
                clipped_model_below_recorded_level=int(lower_fail.sum()),
                displayed_rgb_measured_mae=float(np.mean(abs(actual_own[changed_valid]-m[changed_valid])))
                    if changed_valid.any() else None)
            saved[method+'_support'] = supports[method]
            saved[method+'_applied'] = use
            applied_profiles[method] = np.where(use, y, reference_y)
            saved[method+'_applied_y'] = applied_profiles[method]
            saved[method+'_variance_factor'] = d['intercept_variance_factor']
            saved[method+'_clipped_model_lower_failure'] = lower_fail
            status = np.full(m.shape+(3,), 70, np.uint8)
            status[~supports[method]] = [255, 80, 80]
            status[supports[method] & ~use] = [255, 190, 20]
            Image.fromarray(orient(status, int(data['flip']))).save(directory/f'{method}-status.png')
        for ev, gain in ((0, 1), (-2, .25), (-4, .0625)):
            encoded = (display(result, transform, data['exposure']) if ev == 0 else
                       linear_display(result, transform, data['exposure']*gain))
            picture = Image.fromarray(orient(encoded, int(data['flip'])))
            picture.save(directory/f'{method}-ev{ev}.png')
    np.savez_compressed(directory/'linear.npz', **saved)
    (directory/'result.json').write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4))
    axis = int(data['profile_axis'])
    for method, y in applied_profiles.items():
        ax.plot(np.nanmedian(y, axis=1-axis), label=method)
    ax.set(title=name+' — no ground-truth luminance', xlabel='Native crop coordinate', ylabel='Profile-linear Y')
    ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(directory/'profile.png', dpi=130); plt.close(fig)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=BASE/'real')
    parser.add_argument('--added-inputs', type=Path, default=BASE/'real-inputs')
    parser.add_argument('--sun-input', type=Path, help='Optional centered sun probe; preserves the first ROI')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    records = [evaluate(name, data, args.output) for name, data in old_probes()]
    for name in ('_DSF3426', '_DSF3258'):
        path = args.sun_input if name == '_DSF3426' and args.sun_input else args.added_inputs/f'{name}.npz'
        with np.load(path, allow_pickle=False) as z:
            data = {k: z[k].copy() for k in z.files}
        data['reference_label'] = '復元なし'
        data['profile_axis'] = 1 if data['mosaic'].shape[1] > data['mosaic'].shape[0] else 0
        records.append(evaluate(name, data, args.output))
    (args.output/'results.json').write_text(json.dumps(records, indent=2, ensure_ascii=False, allow_nan=False))
    print(json.dumps(records, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
