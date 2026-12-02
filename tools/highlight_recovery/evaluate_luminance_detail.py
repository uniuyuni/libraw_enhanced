"""Extend Y-only diagnostics to detail/edge locations with controlled context."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from evaluate_highlight_recovery import display
from export_highlight_recovery_gallery import linear_display, orient
from highlight_affine_luminance import estimate_affine, reconstruct_affine
from highlight_luminance_colour import estimate_colour
from highlight_raw_luminance import reconstruct_luminance
from luminance_detail_metrics import context_metrics, detail_metrics

VERSION = '0.1.0'
BASE = Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-detail')
YCOEF = np.array([.2126, .7152, .0722])
LABELS = {'flower_petals': '紫陽花・花びら', 'flower_leaves': '紫陽花・葉の反射',
          'flower_other': '紫陽花・別の花', 'sky_branches': '空と枝',
          'sky_tree': '空と木', 'sky_trees': '空と木', 'room_curtain': '室内・カーテン', 'room_wall': '室内・窓辺の枝'}


def section(box):
    y, x, h, w = map(int, box)
    return np.s_[y:y+h, x:x+w]


def solve(data):
    m, cfa, valid, coeff = (data[k] for k in ('mosaic', 'cfa', 'valid', 'coeff'))
    q, anchors, distance, rgb, qinfo = estimate_colour(m, cfa, valid, coeff)
    a, b, aanchors, adistance, ainfo = estimate_affine(rgb, anchors, coeff)
    results = {}
    for method, available in (('ratio', qinfo['available']), ('affine', ainfo['available'])):
        if available:
            y, support, diagnostics = (reconstruct_luminance(m, cfa, valid, q, coeff)
                                      if method == 'ratio' else
                                      reconstruct_affine(m, cfa, valid, a, b, coeff))
        else:
            y = np.full(m.shape, np.nan)
            support = np.zeros(m.shape, bool)
            diagnostics = {'intercept_variance_factor': np.full(m.shape, np.nan)}
        results[method] = (y, support, diagnostics['intercept_variance_factor'])
    return results, {'ratio': qinfo, 'affine': ainfo,
                     'ratio_max_anchor_distance': float(distance.max()) if qinfo['available'] else None,
                     'affine_max_anchor_distance': float(adistance.max()) if ainfo['available'] else None}


def encode(rgb, data, ev):
    result = (display(rgb, data['transform'], float(data['exposure'])) if ev == 0 else
              linear_display(rgb, data['transform'], float(data['exposure'])*2.**ev))
    return Image.fromarray(orient(result, int(data['flip'])))


def evaluate(name, data, output):
    target = section(data['inner_box'])
    reference = data['reference'][target]
    before = data['before'][target]
    reference_y = reference @ (YCOEF @ data['transform'])
    near_clip = cv2.dilate((~data['valid']).astype(np.uint8), np.ones((9, 9), np.uint8))[target] > 0
    variants, applied = {}, {}
    for mode in ('halo96', 'crop-only'):
        directory = output/mode/name
        directory.mkdir(parents=True, exist_ok=False)
        if mode == 'halo96':
            fields, model_info = solve(data)
            fields = {k: tuple(v[target] for v in values) for k, values in fields.items()}
        else:
            cropped = {k: data[k][target] for k in ('mosaic', 'cfa', 'valid')}
            cropped['coeff'] = data['coeff']
            fields, model_info = solve(cropped)
        record = dict(name=name, label=LABELS.get(name, name), version=VERSION,
            directory=mode+'/'+name, context_label='周辺96pxあり' if mode == 'halo96' else '切り出し内のみ',
            box=data['target_box'].tolist(), outer_box=data['outer_box'].tolist(),
            reference_label='③', flip=int(data['flip']), exposure=float(data['exposure']),
            models=model_info, has_unrecovered=True, methods={})
        arrays = dict(reference_y=reference_y, near_clip=near_clip)
        applied[mode] = {}
        images = {'reference': reference, 'unrecovered': before}
        for method, (y, support, variance) in fields.items():
            use = support & np.isfinite(y) & (y > 0) & (reference_y > 1e-6)
            candidate = reference.copy()
            candidate[use] *= (y[use]/reference_y[use])[..., None]
            applied_y = np.where(use, y, reference_y)
            applied[mode][method] = (applied_y, use)
            images[method] = candidate
            record['methods'][method] = dict(
                supported_fraction=float(support.mean()), applied_fraction=float(use.mean()),
                negative_y=int((support & (y < 0)).sum()),
                whole=detail_metrics(reference_y, applied_y, use),
                near_clip=detail_metrics(reference_y, applied_y, use & near_clip),
                away_from_clip=detail_metrics(reference_y, applied_y, use & ~near_clip))
            arrays.update({method+'_y': y, method+'_applied_y': applied_y,
                           method+'_support': support, method+'_applied': use,
                           method+'_conditional_variance_factor': variance})
            status = np.full(reference_y.shape+(3,), 70, np.uint8)
            status[~support] = [255, 80, 80]
            status[support & ~use] = [255, 190, 20]
            Image.fromarray(orient(status, int(data['flip']))).save(directory/f'{method}-status.png')
        for method, image in images.items():
            for ev in (0, -2, -4):
                encode(image, data, ev).save(directory/f'{method}-ev{ev}.png')
        np.savez_compressed(directory/'linear.npz', **arrays)
        (directory/'result.json').write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False))
        # A central row is a descriptive cross-section, not a ground-truth edge.
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 3))
        for method, image in images.items():
            yprofile = (image @ (YCOEF @ data['transform']))[len(image)//2]
            ax.plot(yprofile, label=method)
        ax.set(title=name+' / '+mode, xlabel='Native central-row coordinate', ylabel='Profile-linear Y')
        ax.legend(fontsize=8); ax.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(directory/'profile.png', dpi=120); plt.close(fig)
        variants[mode] = record
        print(name, mode, 'done', flush=True)
    comparison = {}
    for method in ('ratio', 'affine'):
        y1, s1 = applied['halo96'][method]
        y2, s2 = applied['crop-only'][method]
        comparison[method] = context_metrics(y1, y2, s1 & s2)
    return dict(name=name, label=LABELS.get(name, name), variants=variants, context_difference=comparison)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probes', type=Path, default=BASE/'probes')
    parser.add_argument('--output', type=Path, default=BASE/'comparison')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    for path in sorted(args.probes.glob('*.npz')):
        with np.load(path, allow_pickle=False) as z:
            data = {k: z[k].copy() for k in z.files}
        records.append(evaluate(path.stem, data, args.output))
    (args.output/'results.json').write_text(json.dumps(records, indent=2, ensure_ascii=False, allow_nan=False))
    print('Complete', len(records), 'locations', flush=True)


if __name__ == '__main__':
    main()
