#!/usr/bin/env python3
"""Diagnose the existing sun reconstruction without changing any trial data."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

ROOT = Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs')
OUT = ROOT / 'sun-halo-trials/analysis'
DIRECT = ROOT / 'raw-luminance-affine/real-center/_DSF3426/linear.npz'
GAIN = ROOT / 'raw-luminance-detail/comparison/overview-gain/_DSF3426/linear.npz'
INPUT = ROOT / 'raw-luminance-affine/real-inputs-center/_DSF3426.npz'


def stats(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    return {'count': int(len(values)), 'median': float(np.median(values)),
            'p05': float(np.quantile(values, .05)), 'p95': float(np.quantile(values, .95)),
            'min': float(values.min()), 'max': float(values.max())}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(DIRECT) as z:
        direct = {k: z[k].copy() for k in z.files}
    with np.load(GAIN) as z:
        gain = {k: z[k].copy() for k in z.files}
    with np.load(INPUT) as z:
        original = {k: z[k].copy() for k in z.files}
    ref = direct['reference']
    assert np.array_equal(ref, gain['reference_y'])
    assert np.array_equal(direct['valid'], original['valid'])
    assert np.array_equal(direct['cfa'], original['cfa'])
    labels, count = ndi.label(~direct['ratio_applied'])
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    core = labels == np.argmax(sizes)
    if count == 0 or not core.any():
        raise RuntimeError('No unsupported connected region')
    yy, xx = np.where(core)
    distance = ndi.distance_transform_edt(~core)
    inner_distance = ndi.distance_transform_edt(core)
    rings = {'core': core, 'core_inner_5plus': core & (inner_distance >= 5),
             'outside_0_1': (distance > 0) & (distance <= 1),
             'outside_1_3': (distance > 1) & (distance <= 3),
             'outside_3_9': (distance > 3) & (distance <= 9),
             'outside_9_20': (distance > 9) & (distance <= 20)}
    cfa, valid = direct['cfa'], direct['valid']
    # A 6x6 local occupancy check, not a claim about the latent scene value.
    available = [ndi.maximum_filter((valid & (cfa == i)).astype(np.uint8), size=6,
                                    mode='constant') > 0 for i in range(3)]
    no_valid_any = ~(available[0] | available[1] | available[2])
    report = {'box': original['box'].tolist(), 'flip': int(original['flip']),
              'core_description': 'largest connected component of ratio not-applied mask',
              'core_size': int(core.sum()),
              'core_bbox_crop_ymin_ymax_xmin_xmax': [int(yy.min()), int(yy.max()), int(xx.min()), int(xx.max())],
              'core_6x6_no_valid_photosite_fraction': float(no_valid_any[core].mean()),
              'reference_core': stats(ref[core]), 'methods': {}}
    for method in ['ratio', 'affine']:
        use = direct[method+'_applied']
        g_use = gain[method+'_applied']
        y = direct[method+'_applied_y']
        smooth = gain[method+'_applied_y']
        ratio = np.divide(y, ref, out=np.full_like(ref, np.nan), where=use & (ref > 0))
        smooth_ratio = np.divide(smooth, ref, out=np.full_like(ref, np.nan), where=g_use & (ref > 0))
        i, j = np.unravel_index(np.nanargmax(ratio), ratio.shape)
        si, sj = np.unravel_index(np.nanargmax(smooth_ratio), ratio.shape)
        method_result = {
            'support_equal_applied': bool(np.array_equal(direct[method+'_support'], use)),
            'smooth_mask_equals_direct': bool(np.array_equal(use, g_use)),
            'core_unchanged_direct_max_abs': float(np.max(np.abs(y[core]-ref[core]))),
            'core_unchanged_smoothed_max_abs': float(np.max(np.abs(smooth[core]-ref[core]))),
            'direct_peak': {'y': int(i), 'x': int(j), 'reference_y': float(ref[i,j]),
                            'result_y': float(y[i,j]), 'gain': float(ratio[i,j])},
            'smoothed_peak': {'y': int(si), 'x': int(sj), 'reference_y': float(ref[si,sj]),
                              'result_y': float(smooth[si,sj]), 'gain': float(smooth_ratio[si,sj])},
            'rings': {},
        }
        for key, mask in rings.items():
            method_result['rings'][key] = {
                'reference': stats(ref[mask]), 'direct': stats(y[mask]),
                'smoothed': stats(smooth[mask]), 'direct_gain_supported': stats(ratio[mask]),
                'smooth_gain_supported': stats(smooth_ratio[mask]),
                'applied_fraction': float(use[mask].mean()) if mask.any() else None,
            }
        report['methods'][method] = method_result
    (OUT/'metrics.json').write_text(json.dumps(report, indent=2)+'\n')
    # Profile along native x at the middle of the sun; median across 9 rows.
    center_y = int(np.median(yy))
    ysl = slice(center_y-4, center_y+5)
    xs = np.arange(780, 1001)
    columns = {'x': xs, 'reference_y': np.median(ref[ysl, xs], axis=0),
               'core_fraction': core[ysl, xs].mean(axis=0),
               'valid_fraction': valid[ysl, xs].mean(axis=0)}
    for method in ['ratio', 'affine']:
        columns[method+'_direct_y'] = np.median(direct[method+'_applied_y'][ysl, xs], axis=0)
        columns[method+'_smoothed_y'] = np.median(gain[method+'_applied_y'][ysl, xs], axis=0)
        columns[method+'_applied_fraction'] = direct[method+'_applied'][ysl, xs].mean(axis=0)
    with (OUT/'sun-horizontal-profile.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values()))
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(xs, columns['reference_y'], color='black', label='Unrecovered reference')
    for method, color in [('ratio', '#c44c36'), ('affine', '#4269ac')]:
        axes[0].plot(xs, columns[method+'_direct_y'], color=color, label=method+' direct')
        axes[1].plot(xs, columns[method+'_direct_y'], '--', color=color, label=method+' direct')
        axes[1].plot(xs, columns[method+'_smoothed_y'], color=color, label=method+' sigma=3')
    axes[1].plot(xs, columns['reference_y'], color='black', label='Unrecovered reference')
    axes[2].plot(xs, columns['core_fraction'], label='not-applied core fraction')
    axes[2].plot(xs, columns['valid_fraction'], label='valid CFA fraction')
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend(fontsize=8, ncol=3)
    axes[0].set_ylabel('linear Y')
    axes[1].set_ylabel('linear Y')
    axes[2].set_ylabel('fraction in 9 rows')
    axes[2].set_xlabel('native crop x (pixels)')
    fig.suptitle(f'Sun boundary: crop y={center_y} ±4; unrecovered reference / direct / smoothed')
    fig.tight_layout()
    fig.savefig(OUT/'sun-profile.png', dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(12, 5), sharex=True, sharey=True)
    sl = np.s_[:, 780:1001]
    for ax, image, title in zip(axes, [ref, direct['ratio_applied_y'], gain['ratio_applied_y']],
                                ['Unrecovered reference', 'Ratio direct', 'Ratio sigma=3']):
        ax.imshow(image[sl], cmap='inferno', vmin=0, vmax=5, aspect='auto', extent=[780,1001,192,0])
        ax.contour(core[sl], levels=[.5], colors='cyan', linewidths=.7,
                   extent=[780,1001,192,0])
        ax.set_title(title+'; cyan = unmodified core; color scale saturates at Y=5')
        ax.set_ylabel('crop y')
    axes[-1].set_xlabel('crop x')
    fig.tight_layout()
    fig.savefig(OUT/'sun-mask-overlay.png', dpi=150)
    plt.close(fig)
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
