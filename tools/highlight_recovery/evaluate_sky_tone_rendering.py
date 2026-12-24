#!/usr/bin/env python3
"""Factorial diagnostic of display brightness and channel tone, not recovery.

Every variant starts from the same recovered linear image. This is a generic
whole-image experiment, not a sky mask or a proposed product rendering.
"""
from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

SOURCE = Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/highlight-green-fullframe')
OUTPUT = Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/sky-tone-rendering')
NAMES = ('IMGP1858', '_DSF4124')
VARIANTS = ('baseline', 'brightness', 'colour', 'combined')
YCOEF = np.array([.2126, .7152, .0722], np.float32)
GAIN = 2.5
BLOCK = 128


def render(rgb, transform, exposure, variant):
    """Return linear display RGB, target Y, pre-gamut RGB, and gamut scale."""
    if variant not in VARIANTS:
        raise ValueError(variant)
    lin = (rgb @ transform.T) * exposure
    lum = np.maximum(lin @ YCOEF, 1e-8)
    delta = lin - lum[..., None]
    minv = lin.min(-1)
    low_scale = np.minimum(1., lum / np.maximum(lum-minv, 1e-8))
    c0 = lum[..., None] + delta * low_scale[..., None]
    gain_y = GAIN if variant in ('brightness', 'combined') else 1.
    target = gain_y * lum / (1. + gain_y * lum)
    if variant in ('colour', 'combined'):
        q = (GAIN * c0) / (1. + GAIN * c0)
        qy = q @ YCOEF
        # Black has no chromatic direction; use neutral in this degenerate case.
        pre = q * (target / np.maximum(qy, 1e-20))[..., None]
    elif variant == 'baseline':
        # Preserve the official renderer's operation order exactly.
        pre = c0 / (1. + lum[..., None])
    else:
        pre = c0 * (GAIN / (1. + GAIN * lum))[..., None]
    mx = pre.max(-1)
    scale = np.minimum(1., (1. - target) / np.maximum(mx-target, 1e-8))
    out = target[..., None] + (pre-target[..., None]) * scale[..., None]
    return np.clip(out, 0, 1), target, pre, scale


def encode(lin):
    return np.round(np.where(lin <= .0031308, 12.92*lin, 1.055 * lin ** (1/2.4) - .055) * 255).astype(np.uint8)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def orient(image, flip):
    if flip == 3:
        return image.transpose(Image.Transpose.ROTATE_180)
    if flip == 5:
        return image.transpose(Image.Transpose.ROTATE_90)
    if flip == 6:
        return image.transpose(Image.Transpose.ROTATE_270)
    return image


def run_case(name):
    src = SOURCE / name
    dest = OUTPUT / name
    dest.mkdir(parents=True, exist_ok=True)
    sources = [src / p for p in ('green-linear.npy', 'result.json', 'green-ev0.png')]
    before = {p.name: sha256(p) for p in sources}
    info = json.loads((src / 'result.json').read_text())
    transform = np.asarray(info['transform'], np.float32)
    rgb = np.load(src / 'green-linear.npy', mmap_mode='r')
    h, w = rgb.shape[:2]
    stats = {}
    profile = []
    for variant in VARIANTS:
        start = time.perf_counter()
        encoded = np.empty((h, w, 3), dtype=np.uint8)
        finite = True
        max_error = 0.
        activated = 0
        for y in range(0, h, BLOCK):
            out, target, pre, scale = render(rgb[y:y+BLOCK], transform, info['exposure'], variant)
            finite &= bool(np.isfinite(out).all() and np.isfinite(pre).all())
            max_error = max(max_error, float(np.max(np.abs(out @ YCOEF - target))))
            activated += int(np.count_nonzero(scale < 1. - 1e-6))
            encoded[y:y+len(out)] = encode(out)
            if name == 'IMGP1858':
                sl = slice(5573, 5588)
                before_ratio = pre[:, sl, 2] / np.maximum(pre[:, sl, 0], 1e-20)
                after_ratio = out[:, sl, 2] / np.maximum(out[:, sl, 0], 1e-20)
                values = np.stack([np.median(before_ratio, axis=1), np.median(pre[:, sl] @ YCOEF, axis=1),
                                   np.median(after_ratio, axis=1), np.median(out[:, sl] @ YCOEF, axis=1),
                                   np.median(scale[:, sl], axis=1)], axis=1)
                profile.extend((variant, y+i, *map(float, row)) for i, row in enumerate(values))
        picture = orient(Image.fromarray(encoded), int(info['flip']))
        picture.save(dest / f'{variant}.png', compress_level=1)
        picture.thumbnail((1500, 1500), Image.Resampling.LANCZOS)
        picture.save(dest / f'{variant}-preview.png', compress_level=1)
        stats[variant] = dict(seconds=time.perf_counter()-start, finite=finite,
                              max_target_y_error=max_error, upper_gamut_fraction=activated/(h*w))
        if variant == 'baseline':
            with Image.open(src / 'green-ev0.png') as reference, Image.open(dest / 'baseline.png') as actual:
                # Compare in strips to bound extra memory.
                max_diff = 0
                for top in range(0, actual.height, BLOCK):
                    box = (0, top, actual.width, min(top+BLOCK, actual.height))
                    diff = np.abs(np.asarray(actual.crop(box), dtype=np.int16) - np.asarray(reference.crop(box), dtype=np.int16))
                    max_diff = max(max_diff, int(diff.max()))
                stats[variant]['baseline_max_code_difference'] = max_diff
                if max_diff > 1:
                    raise RuntimeError(f'{name}: baseline mismatch {max_diff}')
        print(name, variant, stats[variant], flush=True)
    if profile:
        with (dest / 'profile.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(('variant', 'y', 'before_b_over_r', 'before_y', 'after_b_over_r', 'after_y', 'upper_scale'))
            writer.writerows(profile)
    after = {p.name: sha256(p) for p in sources}
    if before != after:
        raise RuntimeError(f'{name}: input changed')
    # 15x15 samples centered on the specified profile positions.
    boxes = []
    if profile:
        for cy in (200, 600, 1000, 1400, 1700):
            for variant in VARIANTS:
                rows = np.array([r[2:] for r in profile if r[0] == variant and cy-7 <= r[1] <= cy+7])
                boxes.append(dict(variant=variant, box_xywh=[5573, cy-7, 15, 15],
                                  median_of_row_medians=dict(zip(('before_b_over_r','before_y','after_b_over_r','after_y','upper_scale'),
                                                                 map(float, np.median(rows, axis=0))))))
    return dict(width=info['width'], height=info['height'], source_sha256_before=before,
                source_sha256_after=after, variants=stats, sample_boxes=boxes)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result = dict(description='Whole-image display-only channel-tone diagnostic; no sky mask or recovery changes.',
                  gain=GAIN, profile_x=5580, profile_width=15, cases={})
    for name in NAMES:
        result['cases'][name] = run_case(name)
    (OUTPUT / 'variants.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
