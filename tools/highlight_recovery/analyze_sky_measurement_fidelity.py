#!/usr/bin/env python3
"""Audit own-CFA measurements through demosaic and highlight stages (read only)."""
import csv
import json
from pathlib import Path

import numpy as np

from analyze_highlight_hydrangea import prepare
from export_highlight_recovery_gallery import inventory
import highlight_trial_native as native

ROOT = Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs')
SRC = ROOT / 'highlight-green-fullframe/IMGP1858'
OUT = ROOT / 'sky-measurement-fidelity'
XS = (5400, 5580, 5720)
YS = (200, 600, 1000, 1200, 1400, 1500, 1600, 1700, 2000)


def summary(values):
    if not values.size:
        return None
    return dict(count=int(values.size), median=float(np.median(values)),
                p05=float(np.quantile(values, .05)), p95=float(np.quantile(values, .95)),
                max_abs=float(np.max(np.abs(values))))


def plot_profiles(rows, wb):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), sharey=True)
    for i, (c, ax) in enumerate(zip('RGB', axes)):
        sample = [r for r in rows if int(r['x']) == 5580 and r['channel'] == c and int(r['y']) <= 1800]
        y = [int(r['y']) for r in sample]
        ax.plot(y, [float(r['raw_relative']) for r in sample], color='.45', ls='--',
                label='RAW own CFA measurements', linewidth=2)
        for key, label, color in [('before', 'Before recovery', '#1a749b'),
                                  ('final', 'Trial 3', '#b94c35')]:
            ax.plot(y, np.array([float(r[key]) for r in sample])/wb[i], color=color, label=label)
        ax.axhline(1, color='.4', ls=':', linewidth=1)
        ax.axvspan(1300, 1450, color='#e6c77c', alpha=.2)
        ax.set(title=c, xlabel='Native image y')
        ax.grid(alpha=.15)
    axes[0].set_ylabel('Sensor-equivalent signal (WB gain removed)')
    fig.suptitle('Sky x=5580 +/-7 px: own-CFA signal vs recovery, before display')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=3)
    fig.tight_layout(rect=(0, .09, 1, .94))
    fig.savefig(OUT/'channel-fidelity.png', dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _, data, meta, cfa, clipped, mosaic, wb, before, current = prepare(
        next(e for e in inventory() if e['name'] == 'IMGP1858'))
    print('prepared', {k: data[k] for k in ('thr', 'maximum', 'black_levels')},
          'white', meta['white'], 'wb', wb, flush=True)
    ratio_only = native.recover(before, data['thr'], white_average=False,
                                green_compensation=False)
    r, g, b = np.moveaxis(before, -1, 0)
    seeds = ((r >= data['thr']) & (b >= data['thr']) & (r < .95) &
             (g >= data['thr']) & (g < .95) & (b < .95))
    # Sequential float32 accumulation mirrors the C++ loop rather than using
    # a float64 pairwise mean, whose rounding would slightly change the ratios.
    seed_count = int(seeds.sum())
    ratios = [float(np.cumsum(a[seeds]/g[seeds], dtype=np.float32)[-1]/np.float32(seed_count))
              if seed_count else 1. for a in (r, b)]
    del seeds
    source = np.load(SRC / 'source-linear.npy', mmap_mode='r')
    final = np.load(SRC / 'green-linear.npy', mmap_mode='r')
    weight = np.load(SRC / 'weight.npy', mmap_mode='r')
    ceiling = (meta['white'] - data['black_levels']) / data['maximum']
    meta_record = dict(threshold=float(data['thr']), maximum=float(data['maximum']),
                       black_levels=np.asarray(data['black_levels']).tolist(),
                       sensor_white=float(meta['white']), wb=wb.tolist(),
                       sensor_ceiling_pre_wb=ceiling.tolist(),
                       sensor_ceiling_after_wb=(ceiling*wb[:3]).tolist(),
                       threshold_as_fraction_of_sensor_ceiling=(data['thr']/(ceiling*wb[:3])).tolist(),
                       ratio_seed_count=seed_count, ratio_grf_gbf=ratios)
    print('global ratios', seed_count, ratios, flush=True)
    points, rows = {}, []
    arrays = dict(before=before, ratio_only=ratio_only, current=current,
                  source=source, final=final)
    for x in XS:
        points[str(x)] = {}
        for yy in YS:
            sl = np.s_[yy-10:yy+11, x-7:x+8]
            local_cfa = cfa[sl]
            clipped_local = clipped[sl]
            measured = mosaic[sl] * wb[local_cfa]
            record = dict(weight=summary(np.asarray(weight[sl])), channels={})
            for c, label in enumerate('RGB'):
                own = (local_cfa == c) | ((local_cfa == 3) if c == 1 else False)
                clean = own & ~clipped_local
                channel = dict(clipped_fraction=float(np.mean(clipped_local[own])),
                               measured_wb=summary(measured[own]),
                               relative_sensor=summary(mosaic[sl][own]/ceiling[c]),
                               stages={})
                for stage, array in arrays.items():
                    observed = array[sl][..., c]
                    delta = observed - measured
                    channel['stages'][stage] = dict(value=summary(observed[own]),
                        valid_measurement_delta=summary(delta[clean]),
                        valid_measurement_relative_delta=summary(delta[clean]/np.maximum(measured[clean], 1e-8)),
                        valid_changed_over_001_fraction=float(np.mean(np.abs(delta[clean]) > .001)) if clean.any() else None)
                record['channels'][label] = channel
            points[str(x)][str(yy)] = record
            if x == 5580:
                print('y', yy, 'w', record['weight']['median'],
                      {c: dict(raw=round(v['measured_wb']['median'], 4),
                               clip=round(v['clipped_fraction'], 4),
                               before=round(v['stages']['before']['value']['median'], 4),
                               ratio=round(v['stages']['ratio_only']['value']['median'], 4),
                               current=round(v['stages']['current']['value']['median'], 4),
                               final=round(v['stages']['final']['value']['median'], 4))
                       for c, v in record['channels'].items()}, flush=True)
        # Three rows make both Bayer row types available to each per-channel sample.
        for yy in range(100, 2201):
            sl = np.s_[yy-1:yy+2, x-7:x+8]
            local_cfa = cfa[sl]
            for c, label in enumerate('RGB'):
                own = (local_cfa == c) | ((local_cfa == 3) if c == 1 else False)
                measured = mosaic[sl]*wb[local_cfa]
                row = dict(x=x, y=yy, channel=label,
                           raw_wb=float(np.median(measured[own])),
                           raw_relative=float(np.median(mosaic[sl][own]/ceiling[c])),
                           clipped_fraction=float(np.mean(clipped[sl][own])),
                           weight=float(np.median(weight[sl])))
                row.update({stage: float(np.median(a[sl][..., c][own])) for stage, a in arrays.items()})
                rows.append(row)
    with (OUT/'profiles.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    result = dict(metadata=meta_record, points=points,
                  notes='Own CFA component only; clean means no plateau clipping detected. Does not assert true unmeasured channels.')
    (OUT/'metrics.json').write_text(json.dumps(result, indent=2))
    plot_profiles(rows, wb)
    print('Saved', OUT, flush=True)


if __name__ == '__main__':
    main()
