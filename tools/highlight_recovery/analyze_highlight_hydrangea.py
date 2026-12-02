#!/usr/bin/env python3
"""Measure what X-Trans demosaicing and current recovery each do on _DSF4124."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evaluate_highlight_recovery import load_native, old_helpers, sensor_metadata
from export_highlight_recovery_gallery import inventory, linear_display, orient
import highlight_trial_native as native


def percentiles(values):
    return [float(x) for x in np.quantile(values, (.05, .5, .95))] if values.size else []


def prepare(entry=None):
    if entry is None:
        entry = next(e for e in inventory() if e['name'] == '_DSF4124')
    name = entry['name']
    data = load_native(entry['path'])
    metadata = sensor_metadata(data['path'])
    decoded = data.pop('v0')
    current_with_average = data.pop('v3')
    replay = native.recover(decoded, data['thr'])
    if not np.allclose(replay, current_with_average, atol=2e-6, rtol=1e-6):
        raise RuntimeError('Native recovery replay did not match the decoded result')
    del decoded, current_with_average, replay
    h, w = metadata['height'], metadata['width']
    y, x = metadata['top_margin'], metadata['left_margin']
    raw = data.pop('raw')
    pattern = np.asarray(metadata['raw_pattern'], np.uint8)
    p = len(pattern)
    cfa_full = pattern[np.arange(raw.shape[0])[:, None] % p,
                       np.arange(raw.shape[1])[None, :] % p]
    _, plateau, _, _ = old_helpers()
    clipped_full, _, _ = plateau.clip_map(raw, cfa_full, data['black'], metadata['white'])
    visible = np.s_[y:y+h, x:x+w]
    cfa, clipped = cfa_full[visible], clipped_full[visible]
    mosaic = (raw[visible].astype(np.float32) - data['black_levels'][cfa]) / data['maximum']
    del raw
    wb = np.asarray(data['wb'], np.float32)
    demosaiced = native.demosaic(mosaic, data['path'], wb, data['maximum'])
    reference = native.recover(demosaiced, data['thr'], white_average=False)
    return name, data, metadata, cfa, clipped, mosaic, wb, demosaiced, reference


def analyze(output):
    name, data, metadata, cfa, clipped, mosaic, wb, demosaiced, reference = prepare()
    ratio_only = native.recover(demosaiced, data['thr'], white_average=False,
                                green_compensation=False)

    r, g, b = np.moveaxis(demosaiced, -1, 0)
    gate = (r >= data['thr']) & (b >= data['thr'])
    seeds = gate & (r < .95) & (g >= data['thr']) & (g < .95) & (b < .95)
    ratios = [float(np.mean(channel[seeds] / g[seeds], dtype=np.float64))
              if seeds.any() else 1. for channel in (r, b)]
    measured = mosaic * wb[cfa]
    measured_rgb = np.take_along_axis(demosaiced, cfa[..., None], -1)[..., 0]
    recovered_rgb = np.take_along_axis(reference, cfa[..., None], -1)[..., 0]
    unchanged = ~clipped & (np.abs(measured_rgb-measured) < 1e-6)
    changed = unchanged & (np.abs(recovered_rgb-measured_rgb) > .001)
    summary = dict(threshold=float(data['thr']), ratio_seed_count=int(seeds.sum()),
                   average_ratios=ratios, unclipped_count=int((~clipped).sum()),
                   demosaic_preserved_count=int(unchanged.sum()),
                   current_changed_measured_count=int(changed.sum()), regions=[])

    trial_dir = _paths.SHADEWAVE / 'tests/results/highlight_simple/highlight-simple-01' / name
    crops = [('花びら',3168,6528,300), ('葉の反射',4300,1850,600)]
    for i, (label, y, x, size) in enumerate(crops):
        roi = np.s_[y:y+size, x:x+size]
        with np.load(trial_dir / f'crop{i}.npz') as saved:
            images = [demosaiced[roi], ratio_only[roi], reference[roi], saved['trial']]
            if not np.array_equal(reference[roi], saved['baseline']):
                raise RuntimeError(f'Baseline differs from the prior comparison: {label}')
            transform, exposure = saved['transform'], float(saved['exposure']) / 16
            fixed = reference[roi].copy()
            own = cfa[roi]
            yi, xi = np.nonzero(unchanged[roi])
            fixed[yi, xi, own[yi, xi]] = measured_rgb[roi][yi, xi]
            display_images = images + [fixed]
            for j, rgb in enumerate(display_images):
                rendered = orient(linear_display(rgb, transform, exposure), metadata['flip'])
                Image.fromarray(rendered).save(output / f'crop{i}_{j}.png')

            affected = cv2.dilate(clipped[roi].astype(np.uint8), np.ones((7,7), np.uint8)) > 0
            selected = affected & gate[roi]
            green_sites = clipped[roi] & (own == 1)
            green_gain = saved['recovered'][green_sites] / saved['raw'][green_sites]
            stage_stats = []
            for rgb in display_images:
                rv, gv, bv = np.maximum(rgb[selected], 1e-6).T
                balance = np.log2(gv / np.sqrt(rv*bv))
                stage_stats.append(dict(green_balance_ev=percentiles(balance)))
            ratio_delta = np.abs(images[1]-images[0])[selected]
            green_delta = np.abs(images[2]-images[1])[selected]
            saturated_channels = []
            for channel in range(3):
                sites = clipped[roi] & (own == channel)
                original = measured[roi][sites]
                final = reference[roi][..., channel][sites]
                saturated_channels.append(dict(sites=int(sites.sum()),
                    current_gain=percentiles(final/original),
                    current_below_measurement=int((final < original-.001).sum())))
            summary['regions'].append(dict(label=label, pixels=int(selected.sum()),
                gate_without_nearby_detected_clip=int((gate[roi] & ~affected)[3:-3,3:-3].sum()),
                changed_measured_sites=int(changed[roi].sum()),
                changed_measured_green_sites=int((changed[roi] & (own==1)).sum()),
                average_ratio_stage_delta=float(ratio_delta.mean()),
                average_green_stage_delta=float(green_delta.mean()),
                trial_clipped_green_gain=percentiles(green_gain),
                saturated_channels=saturated_channels, stages=stage_stats))
    (output / 'measurements.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    labels = ('復元前', '現行の色比補正のみ', '現行・均しなし', '単純試作', '現行＋実測値の差し戻し')
    font = ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc', 17)
    tile = 300
    sheet = Image.new('RGB', (5*(tile+8)+8, 2*(tile+40)+8), (24,24,24))
    draw = ImageDraw.Draw(sheet)
    for i, (name, *_rest) in enumerate(crops):
        y = 8+i*(tile+40)
        for j, stage in enumerate(labels):
            x = 8+j*(tile+8)
            draw.text((x,y), f'{name} · {stage}', font=font, fill='white')
            with Image.open(output / f'crop{i}_{j}.png') as image:
                sheet.paste(image.resize((tile,tile), Image.Resampling.LANCZOS), (x,y+28))
    sheet.save(output / 'comparison.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    analyze(args.output)
