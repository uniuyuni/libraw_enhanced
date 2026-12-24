#!/usr/bin/env python3
"""Export full-frame, numerical saturation diagnostics for IMGP1858."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from analyze_highlight_hydrangea import prepare
from export_highlight_recovery_gallery import inventory

ROOT = Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs')
SOURCE = ROOT / 'highlight-green-fullframe/IMGP1858/green-ev0.png'
OUT = ROOT / 'IMGP1858-saturation-maps'
PALETTE = np.array([[48, 55, 65], [255, 220, 40], [255, 135, 35], [235, 45, 60]], np.uint8)


def raw_block_counts(cfa, clipped):
    """Count represented clipped colours per visible 2x2 Bayer block."""
    h, w = cfa.shape
    if h % 2 or w % 2 or clipped.shape != cfa.shape:
        raise ValueError('Expected matching even-sized Bayer arrays')
    block_cfa = cfa.reshape(h//2, 2, w//2, 2)
    block_clip = clipped.reshape(h//2, 2, w//2, 2)
    presence = np.stack([np.any(block_clip & (block_cfa == c), axis=(1, 3)) for c in range(3)])
    return np.repeat(np.repeat(presence.sum(axis=0).astype(np.uint8), 2, axis=0), 2, axis=1)


def camera_cutoffs(sensor_cutoffs, black_levels, maximum, wb):
    return ((np.asarray(sensor_cutoffs, np.float64) - np.asarray(black_levels)[:3]) / maximum * np.asarray(wb)[:3])


def rgb_masks(rgb, cutoffs):
    return rgb >= (np.asarray(cutoffs, dtype=rgb.dtype) - np.float32(1e-7))


def render(base, labels):
    if base.shape != labels.shape or np.max(labels) > 3:
        raise ValueError('Invalid label image')
    result = np.repeat(base[..., None], 3, axis=2)
    selected = labels > 0
    result[selected] = PALETTE[labels[selected]]
    return result


def save_map(path, base, labels):
    image = Image.fromarray(render(base, labels), 'RGB')
    image.save(path)
    image.thumbnail((1500, 1500), Image.Resampling.NEAREST)
    image.save(path.with_name(path.stem + '-preview.png'))


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    entry = next(e for e in inventory() if e['name'] == 'IMGP1858')
    name, data, metadata, cfa, clipped, mosaic, wb, before, recovered = prepare(entry)
    del recovered
    h, w = cfa.shape
    if metadata.get('flip', 0) != 0 or before.shape != (h, w, 3):
        raise ValueError('Unexpected image orientation or geometry')
    with Image.open(SOURCE) as src:
        if src.size != (w, h):
            raise ValueError('Reference dimensions do not match RAW')
        # Dim photographic context; saturation classes are exact opaque colours.
        base = (np.asarray(src.convert('L'), dtype=np.uint16) * 3 // 10).astype(np.uint8)
    shutil.copyfile(SOURCE, out / 'source.png')
    sensor_cutoffs = []
    for c in range(3):
        samples = mosaic[clipped & (cfa == c)]
        if not samples.size:
            raise ValueError(f'No clipped measurements for colour {c}')
        sensor_cutoffs.append(int(np.rint(samples.min() * data['maximum'] + data['black_levels'][c])))
    # This RAW has a single detector peak per colour. Validate against the detector
    # cache recorded at preparation time, avoiding a second full-frame RAW decode.
    cache = _paths.SHADEWAVE / 'tests/results/highlight_recovery_v3/cache/IMGP1858.json'
    peaks = json.loads(cache.read_text())['peaks']
    if any(peaks[str(c)] != [sensor_cutoffs[c]] for c in range(3)):
        raise ValueError('Detector peaks do not match minimum clipped sensor samples')
    thresholds = camera_cutoffs(sensor_cutoffs, data['black_levels'], data['maximum'], wb)
    raw_count = raw_block_counts(cfa, clipped)
    demosaic = rgb_masks(before, thresholds)
    demo_count = demosaic.sum(axis=2, dtype=np.uint8)
    np.save(out / 'raw-count-labels.npy', raw_count)
    np.save(out / 'demosaic-count-labels.npy', demo_count)
    save_map(out / 'raw-sites.png', base, clipped.astype(np.uint8) * 3)
    save_map(out / 'raw-count.png', base, raw_count)
    save_map(out / 'demosaic-count.png', base, demo_count)
    raw_channels, demo_channels = {}, {}
    for c, letter in enumerate('rgb'):
        raw_mask = clipped & (cfa == c)
        raw_channels[letter] = int(raw_mask.sum())
        demo_channels[letter] = int(demosaic[..., c].sum())
        save_map(out / f'raw-{letter}.png', base, raw_mask.astype(np.uint8) * 3)
        save_map(out / f'demosaic-{letter}.png', base, demosaic[..., c].astype(np.uint8) * 3)
    green = ((cfa == 1) & clipped).reshape(h//2, 2, w//2, 2).sum(axis=(1, 3))
    summary = dict(name=name, width=w, height=h, flip=metadata.get('flip', 0),
        raw_pattern=metadata['raw_pattern'], visible_origin=[metadata['top_margin'], metadata['left_margin']],
        sensor_cutoffs=sensor_cutoffs, detector_peaks=peaks, black_levels=data['black_levels'][:3].tolist(),
        sensor_normalization_maximum=float(data['maximum']), white_balance=wb[:3].tolist(),
        wb_camera_rgb_cutoffs=thresholds.tolist(), raw_clipped_sites=raw_channels,
        demosaic_threshold_pixels=demo_channels,
        raw_count_pixels=np.bincount(raw_count.ravel(), minlength=4).tolist(),
        demosaic_count_pixels=np.bincount(demo_count.ravel(), minlength=4).tolist(),
        green_blocks_one_site_clipped=int((green == 1).sum()), green_blocks_both_sites_clipped=int((green == 2).sum()),
        palette_rgb=PALETTE.tolist(),
        policy='RAW: actual own-CFA plateau detector with local 128x128 tile rules with neighbouring 3x3 tiles and exact peak matching. RGB: pre-recovery interpolated components >= per-colour sensor peak transformed using black, normalization maximum and WB, with 1e-7 WB-camera-unit numerical tolerance; a threshold-after-interpolation proxy, not the original missing information. RAW block count counts green once if either or both green sites are clipped. Palette is a diagnostic label, not the photograph colour.')
    (out / 'metadata.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, default=OUT)
    main(p.parse_args().output)
