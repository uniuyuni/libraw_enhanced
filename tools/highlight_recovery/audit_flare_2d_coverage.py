#!/usr/bin/env python3
"""Audit saved sun support using unpack-only CPU RAW data; no flare fit."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import hashlib
import json
import sys
from pathlib import Path

import libraw_enhanced as lre
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = _paths.SHADEWAVE
VERSION = '0.1.0'
sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]
from evaluate_highlight_recovery import old_helpers
from evaluate_luminance_detail import encode

BASE = Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw')
MANIFEST = BASE / 'inputs/raw-testset.json'
PROBE = BASE / 'outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz'
RGB = BASE / 'outputs/sun-colour-gain-comparison/colour-linear.npy'
STRIP = ROOT / 'tests/results/sun-neutralisation-ablation/linear.npz'
OUT = ROOT / 'tests/results/flare-2d-coverage-v1'
BANDS = [0, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1280, 1448]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def box_check(box, height, width):
    y, x, h, w = box
    if min(y, x) < 0 or min(h, w) <= 0 or y + h > height or x + w > width:
        raise ValueError('ROI exceeds active bounds')


def main():
    entry = next(x for x in json.loads(MANIFEST.read_text())['added_samples']['raw'] if x['name'] == '_DSF3426')
    raw_path = Path(entry['path'])
    _, plateau, _, _ = old_helpers()
    paths = [MANIFEST, raw_path, PROBE, STRIP, RGB, Path(__file__), Path(plateau.__file__)]
    hashes = {str(p): sha(p) for p in paths}
    if hashes[str(raw_path)] != entry['sha256']:
        raise ValueError('RAW does not match manifest')
    p = dict(np.load(PROBE, allow_pickle=False))
    s = dict(np.load(STRIP, allow_pickle=False))
    meta = lre.read_sensor_metadata(str(raw_path))
    g, sensor = meta['geometry'], meta['sensor']
    if g['flip'] != int(p['flip']) or sensor['maximum'] != 16383:
        raise ValueError('Unexpected geometry or white level')
    black = np.asarray(p['black_levels'], np.float32)
    if not np.all(black == 1022) or not np.all(np.array(sensor['black_cblack_full'][6:42]) == 1022):
        raise ValueError('Unsupported black calibration')
    if not np.allclose(np.array(meta['colour']['camera_wb_4'][:3]) / meta['colour']['camera_wb_4'][1], p['wb'], rtol=0, atol=1e-7):
        raise ValueError('WB mismatch')
    cy, cx = np.argwhere(s['core']).mean(axis=0) + np.array(p['box'][:2])
    box = (int(cy) - 1024, int(cx) - 1024, 2048, 2048)
    box_check(box, g['active_height'], g['active_width'])
    try:
        box_check((-1, 0, 1, 1), g['active_height'], g['active_width'])
        raise AssertionError('Out of bounds accepted')
    except ValueError:
        pass
    rawbox = (box[0] + g['top_margin'], box[1] + g['left_margin'], box[2], box[3])
    # The empirical peak candidates and tile levels depend on the full RAW.
    obs = lre.read_sensor_observation(str(raw_path), region=(0, 0, g['raw_height'], g['raw_width']))
    raw = obs['raw_dn']
    pattern = np.asarray(g['raw_origin_pattern'], np.uint8)
    rr = np.arange(raw.shape[0]); cc = np.arange(raw.shape[1])
    cfa_full = pattern[rr[:, None] % 6, cc[None, :] % 6]
    collapsed_full = np.where(cfa_full == 3, 1, cfa_full).astype(np.uint8)
    clipped, _, peaks = plateau.clip_map(raw, collapsed_full, float(black.min()), sensor['maximum'])
    y, x, h, w = rawbox
    raw_dn = raw[y:y+h, x:x+w].copy()
    cfa4 = cfa_full[y:y+h, x:x+w].copy()
    cfa = np.where(cfa4 == 3, 1, cfa4).astype(np.uint8)
    valid = (~clipped[y:y+h, x:x+w]).copy()
    del raw, cfa_full, collapsed_full, clipped, obs
    mosaic = (raw_dn.astype(np.float32) - black[cfa]) / p['maximum']
    sy, sx, sh, sw = map(int, p['box']); by, bx, _, _ = box
    y0, y1 = max(sy, by), min(sy+sh, by+h)
    x0, x1 = max(sx, bx), min(sx+sw, bx+w)
    roi = np.s_[y0-by:y1-by, x0-bx:x1-bx]
    old = np.s_[y0-sy:y1-sy, x0-sx:x1-sx]
    maxdiff = float(np.max(np.abs(mosaic[roi] - p['mosaic'][old])))
    checks = {'mosaic_max_abs': maxdiff, 'mosaic_exact': bool(np.array_equal(mosaic[roi], p['mosaic'][old])),
              'cfa_exact': bool(np.array_equal(cfa[roi], p['cfa'][old])),
              'valid_exact': bool(np.array_equal(valid[roi], p['valid'][old])),
              'strip_valid_exact': bool(np.array_equal(valid[roi], s['valid'][old])),
              'overlap_active_box': [y0, x0, y1-y0, x1-x0]}
    if maxdiff > 1e-7 or not all(checks[k] for k in ('cfa_exact', 'valid_exact', 'strip_valid_exact')):
        raise ValueError(f'Frozen strip mismatch: {checks}')
    core = np.zeros((h, w), bool)
    core[roi] = s['core'][old]
    if core.sum() != s['core'].sum():
        raise ValueError('ROI does not contain old core')
    rgb = np.load(RGB, mmap_mode='r')[by:by+h, bx:bx+w].copy()
    np.savez_compressed(OUT / 'linear.npz', raw_dn=raw_dn, mosaic=mosaic, cfa=cfa, cfa4=cfa4,
                        valid=valid, core=core, colour_rgb=rgb, active_box=box, raw_box=rawbox,
                        wb=p['wb'], transform=p['transform'], black_levels=black,
                        maximum=p['maximum'], exposure=p['exposure'], flip=p['flip'])
    # Expected counts include the full ideal annulus on the infinite CFA lattice,
    # separately from captured ROI and censored counts.
    rad = BANDS[-1]; ey, ex = np.mgrid[int(cy)-rad:int(cy)+rad+2, int(cx)-rad:int(cx)+rad+2]
    dy, dx = ey-cy, ex-cx
    radius = np.hypot(dy, dx)
    sector = np.floor((np.arctan2(dy, dx) + np.pi) * 8 / np.pi).astype(np.int8).clip(0, 15)
    ecfa4 = pattern[(ey+g['top_margin']) % 6, (ex+g['left_margin']) % 6]
    ecfa = np.where(ecfa4 == 3, 1, ecfa4).astype(np.uint8)
    inside = (ey >= by) & (ey < by+h) & (ex >= bx) & (ex < bx+w)
    band_index = np.searchsorted(BANDS, radius, side='right') - 1
    group = (band_index * 16 + sector) * 3 + ecfa
    usable = (band_index >= 0) & (band_index < len(BANDS)-1) & (ecfa < 3)
    n_groups = (len(BANDS)-1) * 16 * 3
    expected_counts = np.bincount(group[usable], minlength=n_groups)
    captured_counts = np.bincount(group[usable & inside], minlength=n_groups)
    ry, rx = ey[usable & inside]-by, ex[usable & inside]-bx
    indices = group[usable & inside]
    keep = valid[ry, rx]
    indices, values = indices[keep], mosaic[ry[keep], rx[keep]]
    valid_counts = np.bincount(indices, minlength=n_groups)
    order = np.argsort(indices, kind='stable')
    values = values[order]
    offsets = np.r_[0, np.cumsum(valid_counts)]
    rows = []
    for lo, hi in zip(BANDS[:-1], BANDS[1:]):
        for sec in range(16):
            for color in range(3):
                idx = (BANDS.index(lo) * 16 + sec) * 3 + color
                sample = values[offsets[idx]:offsets[idx+1]]
                rows.append({'r': [lo, hi], 'sector': sec, 'cfa': color,
                             'expected': int(expected_counts[idx]), 'captured': int(captured_counts[idx]),
                             'valid': int(valid_counts[idx]), 'censored_candidate': int(captured_counts[idx]-valid_counts[idx]),
                             'outside_roi_unknown': int(expected_counts[idx]-captured_counts[idx]),
                             'p10_p50_p90_no_wb': np.quantile(sample, [.1, .5, .9]).tolist() if len(sample) else None})
    del ey, ex, radius, sector, ecfa, inside
    image = encode(rgb, p, -4)
    image.save(OUT / 'context-ev-4.png')
    plt.rcParams['font.family'] = 'Hiragino Sans'
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(image); axes[0].set_title('基準RGB −4EV（構図用）')
    # flip 5 is 90 degrees counterclockwise, matching encode().
    axes[1].imshow(np.rot90(valid), cmap='gray', vmin=0, vmax=1)
    axes[1].set_title('既存valid（白）・候補censor（黒）')
    for ax in axes: ax.set_axis_off()
    fig.tight_layout(); fig.savefig(OUT / 'coverage.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for color, ax in enumerate(axes):
        vals = np.full((len(BANDS)-1, 16), np.nan)
        for j, row in enumerate(rows):
            if row['cfa'] == color and row['p10_p50_p90_no_wb']:
                vals[BANDS.index(row['r'][0]), row['sector']] = row['p10_p50_p90_no_wb'][1]
        im = ax.imshow(vals, aspect='auto', origin='lower', cmap='viridis')
        ax.set_title('RGB'[color] + ' CFA 中央値（WB前）'); ax.set_xlabel('native 扇形 0–15')
        ax.set_yticks(range(len(BANDS)-1), [f'{a}–{b}' for a, b in zip(BANDS[:-1], BANDS[1:])]); fig.colorbar(im, ax=ax)
    axes[0].set_ylabel('半径 px'); fig.tight_layout(); fig.savefig(OUT / 'sector-medians.png', dpi=150); plt.close(fig)
    after = {str(pth): sha(pth) for pth in paths}
    if hashes != after:
        raise RuntimeError('Input or script changed')
    record = {'version': VERSION, 'execution': 'LibRaw unpack-only CPU; no postprocess, GPU, or centre inference',
              'active_box': box, 'raw_box': rawbox, 'active_centroid_yx': [cy, cx],
              'geometry': g, 'metadata_black_repeat_6x6': sensor['black_cblack_full'][6:42],
              'wb': p['wb'].tolist(), 'transform': p['transform'].tolist(), 'normalization_maximum': float(p['maximum']),
              'sensor_white': sensor['maximum'], 'clip_peaks': {str(k): [int(x) for x in v] for k, v in peaks.items()},
              'observed_cfa4_values': np.unique(cfa4).tolist(), 'checks': checks,
              'negative_mosaic_count': int((mosaic < 0).sum()), 'mosaic_range': [float(mosaic.min()), float(mosaic.max())],
              'core_count': int(core.sum()), 'rows': rows, 'hashes_before_after_equal': True, 'sha256': hashes,
              'sector_convention': 'floor((atan2(native row delta, native column delta)+pi)*8/pi), 0..15',
              'warning': 'empirical valid is not calibrated censoring; outside ROI is unknown; CFA quantiles before WB; no flare attribution'}
    (OUT / 'results.json').write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False))
    print(json.dumps({k: record[k] for k in ('active_box','raw_box','active_centroid_yx','checks','mosaic_range','negative_mosaic_count','observed_cfa4_values')}, indent=2))


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    main()
