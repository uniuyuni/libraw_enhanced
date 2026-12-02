#!/usr/bin/env python3
"""Test the current WB-space estimate on clipped CFA sites before final demosaicing."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from analyze_highlight_hydrangea import prepare
from evaluate_highlight_simple import CASES
from export_highlight_recovery_gallery import linear_display, orient
import highlight_trial_native as native


def evaluate(output):
    name, data, metadata, cfa, clipped, mosaic, wb, before, reference = prepare()
    del before
    crops = CASES[name][1]
    trial_dir = native.ROOT / 'tests/results/highlight_simple/highlight-simple-01' / name
    positions = np.nonzero(clipped)
    channels = cfa[positions]
    proposal = reference[(*positions, channels)] / wb[channels]
    observed = mosaic[positions]
    if not np.isfinite(proposal).all() or np.any(proposal < 0):
        raise ValueError('Invalid CFA proposal')
    crop_data = []
    for i, (label, y, x, size) in enumerate(crops):
        region = np.s_[y:y+size, x:x+size]
        with np.load(trial_dir / f'crop{i}.npz') as saved:
            if not np.array_equal(saved['baseline'], reference[region]):
                raise RuntimeError('Reference differs from the previous trial')
            affected = cv2.dilate(clipped[region].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            crop_data.append((label, region, affected, saved['transform'], float(saved['exposure'])))

    summary = dict(clipped_sites=int(observed.size), variants={})
    tile = 340
    sheet = Image.new('RGB', (3*(tile+8)+8, 2*(tile+40)+8), (24,24,24))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc', 17)
    for column, (key, title) in enumerate((('current', '現行・均しなし'),
                                           ('bounded', 'CFAに反映・下限あり'),
                                           ('unbounded', 'CFAに反映・下限なし'))):
        if key == 'current':
            rgb = reference
            details = {}
        else:
            samples = np.maximum(proposal, observed) if key == 'bounded' else proposal
            corrected = mosaic.copy()
            corrected[positions] = samples
            if not np.array_equal(corrected[~clipped], mosaic[~clipped]):
                raise RuntimeError('Non-clipped CFA measurements changed')
            details = dict(edited_sites=int((samples != observed).sum()),
                           below_observation_sites=int((samples < observed-.001).sum()),
                           below_observation_by_channel=[int(((samples < observed-.001) & (channels == c)).sum())
                                                         for c in range(3)])
            rgb = native.demosaic(corrected, data['path'], wb, data['maximum'])
            if not np.isfinite(rgb).all():
                raise RuntimeError('Non-finite demosaic output')
            del corrected
        details['regions'] = []
        for row, (label, region, affected, transform, exposure) in enumerate(crop_data):
            crop = rgb[region]
            values = np.maximum(crop[affected], 1e-6)
            green_balance = values[:,1] / np.sqrt(values[:,0]*values[:,2])
            details['regions'].append(dict(name=label,
                median_green_balance=float(np.median(green_balance)),
                mean_absolute_delta=float(np.abs(crop[affected]-reference[region][affected]).mean())))
            rendered = orient(linear_display(crop, transform, exposure/16), metadata['flip'])
            image = Image.fromarray(rendered)
            image.save(output / f'crop{row}_{key}.png')
            x, y = 8+column*(tile+8), 8+row*(tile+40)
            draw.text((x,y), f'{label} · {title}', font=font, fill='white')
            sheet.paste(image.resize((tile,tile), Image.Resampling.LANCZOS), (x,y+28))
        summary['variants'][key] = details
        del rgb
    sheet.save(output / 'comparison.png')
    (output / 'measurements.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    evaluate(args.output)
