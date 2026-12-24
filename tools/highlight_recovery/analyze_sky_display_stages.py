#!/usr/bin/env python3
"""Profile IMGP1858 sky in native coordinates; does not alter image sources."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from analyze_highlight_hydrangea import prepare
from evaluate_highlight_masked_rgb import masked_recovery
from evaluate_highlight_recovery import display_linear
from export_highlight_recovery_gallery import inventory

ROOT = Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs')
SRC = ROOT / 'highlight-green-fullframe/IMGP1858'
OUT = ROOT / 'IMGP1858-sky-analysis'
YCOEF = np.array([.2126, .7152, .0722], np.float32)
XS = (5400, 5580, 5720)
YS = (200, 600, 1000, 1400, 1700)


def decode(a):
    a = a.astype(np.float32) / 255
    return np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4)


def stages(rgb, transform, exposure):
    lin = (rgb @ transform.T) * exposure
    lum = np.maximum(lin @ YCOEF, 1e-8)
    low_scale = np.minimum(1, lum / np.maximum(lum - lin.min(-1), 1e-8))
    low = lum[..., None] + (lin - lum[..., None]) * low_scale[..., None]
    shoulder = low / (1 + lum[..., None])
    lum2 = lum / (1 + lum)
    high_scale = np.minimum(1, (1 - lum2) / np.maximum(shoulder.max(-1) - lum2, 1e-8))
    final = np.clip(lum2[..., None] + (shoulder - lum2[..., None]) * high_scale[..., None], 0, 1)
    return lin, low, shoulder, final, low_scale, high_scale


def values(rgb):
    y = rgb @ YCOEF
    return {'Y': y, 'R': rgb[..., 0], 'G': rgb[..., 1], 'B': rgb[..., 2],
            'log2_B_R': np.log2(np.maximum(rgb[..., 2], 1e-8) / np.maximum(rgb[..., 0], 1e-8)),
            'chroma': (rgb.max(-1) - rgb.min(-1)) / np.maximum(y, 1e-8)}


def plot_profiles(saved):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    y = np.arange(100, 1801)
    profile = lambda key: saved['x5580_' + key]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    series = [('before_linear', 'Before recovery', '.55', '--'),
              ('green_linear', 'After recovery, before display', '#407ab7', '--'),
              ('green_display', 'Trial 3 display', '#215590', '-'),
              ('lightroom_standard', 'Lightroom standard', '#d57b12', '-'),
              ('camera', 'Camera JPEG', '#ad4030', '-')]
    for ax, key, title in zip(axes, ['Y', 'log2_B_R'], ['Brightness', 'Blue-to-red ratio']):
        for prefix, label, color, style in series:
            # Display preserves the recovered colour ratio on this strip.
            if key == 'log2_B_R' and prefix == 'green_linear':
                continue
            ax.plot(y, profile(prefix + '_' + key), style, color=color, label=label)
        for channel, color in [('G', '#508055'), ('B', '#8855aa')]:
            hits = np.flatnonzero(profile('clip_' + channel) > .1)
            if hits.size:
                ax.axvline(y[hits[0]], color=color, linestyle=':', alpha=.8)
        ax.set(title=title, xlabel='Native image y (pixels)')
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Linear sRGB luminance Y')
    axes[1].set_ylabel('log2(B/R), linear sRGB')
    fig.suptitle('IMGP1858 sky: x = 5580 +/- 7 pixels\nDotted: first >10% G / B CFA clipping')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, bbox_to_anchor=(.5, .055))
    fig.text(.5, .015, 'Camera / Lightroom use independent rendering; exposures are not matched.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .19, 1, .91))
    fig.savefig(OUT / 'sky-profiles.png', dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    record = json.loads((SRC / 'result.json').read_text())
    transform = np.array(record['transform'], np.float32)
    exposure = record['exposure']
    print('Preparing native RAW once', flush=True)
    _, data, meta, cfa, clipped, mosaic, wb, before, current = prepare(next(e for e in inventory() if e['name'] == 'IMGP1858'))
    source = np.load(SRC / 'source-linear.npy', mmap_mode='r')
    green = np.load(SRC / 'green-linear.npy', mmap_mode='r')
    weight = np.load(SRC / 'weight.npy', mmap_mode='r')
    images = {}
    for key, path in [('camera', ROOT/'IMGP1858-highlight-display/camera.png'),
                      ('lightroom_standard', SRC/'lightroom-standard-ev0.png'),
                      ('green_png', SRC/'green-ev0.png')]:
        with Image.open(path) as im:
            images[key] = np.asarray(im.convert('RGB'))
    print('Computing strips', flush=True)
    summaries, rows, saved = {}, [], {}
    for x in XS:
        sl = np.s_[100:1801, x-7:x+8]
        w = np.asarray(weight[sl])
        native = {'before': before[sl], 'current': current[sl],
                  'old80': masked_recovery(before[sl], current[sl], w),
                  'gsafe': source[sl], 'green': green[sl]}
        arrays = {'weight': w}
        for c, label in enumerate('RGB'):
            own = cfa[sl] == c
            arrays['clip_'+label] = np.where(own, clipped[sl].astype(float), np.nan)
            arrays['raw_relative_'+label] = np.where(own, mosaic[sl] / ((meta['white'] - data['black_levels'][c]) / data['maximum']), np.nan)
        for key, rgb in native.items():
            lin, low, shoulder, final, low_scale, high_scale = stages(rgb, transform, exposure)
            arrays.update({f'{key}_camera_{k}': v for k,v in values(rgb).items()})
            for stage, image in [('linear',lin),('low',low),('shoulder',shoulder),('display',final)]:
                arrays.update({f'{key}_{stage}_{k}': v for k,v in values(image).items()})
            arrays[f'{key}_low_scale'] = low_scale
            arrays[f'{key}_high_scale'] = high_scale
            if key == 'green':
                assert np.allclose(final, display_linear(rgb, transform, exposure), atol=1e-6)
        for key, image in images.items():
            arrays.update({f'{key}_{k}': v for k,v in values(decode(image[sl])).items()})
        # Store row medians to preserve the complete vertical gradient.
        profile = {}
        for k, v in arrays.items():
            if k.startswith(('clip_', 'raw_relative_')):
                # CFA channels are absent on some individual Bayer rows.
                reducer = np.nanmean if k.startswith('clip_') else np.nanmedian
                profile[k] = np.array([reducer(v[max(0, i-1):i+2]) for i in range(len(v))])
            else:
                profile[k] = np.median(v, axis=1)
        saved.update({f'x{x}_{k}': v for k,v in profile.items()})
        summaries[str(x)] = {}
        for yy in YS:
            block = np.s_[yy-100-10:yy-100+11, :]
            metrics = {}
            for key,v in arrays.items():
                a = v[block]
                metrics[key] = float(np.nanmean(a) if key.startswith('clip_') else np.nanmedian(a))
                if key in ('green_display_Y','camera_Y','lightroom_standard_Y'):
                    metrics[key+'_iqr'] = float(np.nanpercentile(a,75)-np.nanpercentile(a,25))
                if key.endswith('_scale'):
                    metrics[key+'_active_fraction'] = float(np.mean(a < .999999))
            summaries[str(x)][str(yy)] = metrics
        for i, yy in enumerate(range(100,1801)):
            rows.append({'x':x, 'y':yy, **{k: float(v[i]) for k,v in profile.items()}})
    with (OUT/'profiles.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    np.savez_compressed(OUT/'profiles.npz', **saved)
    plot_profiles(saved)
    result = {'coordinates':'native visible RAW; x centers ±7 pixels; samples y ±10 pixels',
              'display':'linear sRGB, standard inverse sRGB gamma on 8-bit renders; no luminance matching',
              'camera_and_lightroom':'independently rendered tone curves; exposure not directly comparable',
              'exposure':exposure, 'transform':transform.tolist(), 'wb':wb.tolist(),
              'clip':'fraction of own CFA channel sites at detected RAW plateau',
              'raw_relative':'black-subtracted CFA / per-channel clipping ceiling',
              'points':summaries}
    (OUT/'metrics.json').write_text(json.dumps(result, indent=2))
    print('Saved', OUT, flush=True)


if __name__ == '__main__':
    main()
