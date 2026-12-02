#!/usr/bin/env python3
"""Prepare fixed, unrecovered native RAW/RGB probes for two added samples."""
import gc
import hashlib
import json
from pathlib import Path

import cv2
import libraw_enhanced as lre
import numpy as np
from PIL import Image, ImageDraw

from cores import decode_profile as D
from evaluate_highlight_recovery import camera_to_srgb, display, old_helpers, sensor_metadata
from export_highlight_recovery_gallery import orient

old_helpers()
import _decode_baseline_helper as H

ROOT = Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw')
OUT = ROOT / 'outputs/raw-luminance-affine/real-inputs'
BOXES = {
    '_DSF3426': (2490, 1200, 192, 3600),
    '_DSF3258': (400, 2800, 2100, 192),
}
YCOEF = np.array([.2126, .7152, .0722], np.float32)


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def run(entry):
    name = entry['name']
    path = Path(entry['path'])
    src_hash = sha(path)
    if src_hash != entry['sha256']:
        raise RuntimeError('Source hash mismatch: ' + str(path))

    meta = sensor_metadata(path)
    y, x, h, w = BOXES[name]
    top = meta['top_margin']
    left = meta['left_margin']
    kw = D.postprocess_kwargs(D.get_profile(D.PV1), lre)
    kw.update(
        output_color=lre.ColorSpace.Raw,
        defringe=False,
        defringe_green=False,
        axial_ca_correction=False,
        lateral_ca_correction=False,
        highlight_mode=0,
    )
    with H.suppress_native_output(), lre.imread(str(path)) as decoder:
        sz = decoder.sizes
        raw = np.asarray(decoder.raw_image).reshape(sz.raw_height, sz.raw_width).copy()
        rgb = decoder.postprocess(**kw)
        info = decoder.signal_metadata
        mat = decoder.color_matrix_prophoto

    if info is None or info['black_levels'] is None or info['spatial_black_levels']:
        raise RuntimeError('Missing scalar/per-channel black levels or spatial black table unsupported')
    if rgb.shape[:2] != (meta['height'], meta['width']) or y + h > rgb.shape[0] or x + w > rgb.shape[1]:
        raise RuntimeError('Geometry mismatch')

    black = np.asarray(info['black_levels'][:3], np.float32)
    wb = np.asarray(info['white_balance'][:3], np.float32)
    maximum = float(info['normalization_maximum'])
    pat = np.asarray(meta['raw_pattern'], np.uint8)
    period = len(pat)
    cfafull = pat[
        np.arange(raw.shape[0])[:, None] % period,
        np.arange(raw.shape[1])[None, :] % period,
    ]
    _, plateau, _, _ = old_helpers()
    clipped, levels, peaks = plateau.clip_map(raw, cfafull, float(black.min()), meta['white'])
    sl = np.s_[top + y:top + y + h, left + x:left + x + w]
    cfa = cfafull[sl].copy()
    valid = (~clipped[sl]).copy()
    mosaic = (raw[sl].astype(np.float32) - black[cfa]) / maximum
    before = np.ascontiguousarray(rgb[y:y + h, x:x + w])
    own = np.take_along_axis(before, cfa[..., None], axis=-1)[..., 0]

    expected = mosaic * wb[cfa]
    error = np.abs(own - expected)
    max_all = float(error.max())
    max_valid = float(error[valid].max()) if valid.any() else None
    positive = valid & (expected >= 0)
    negative = valid & (expected < 0)
    if not positive.any():
        raise RuntimeError('No nonnegative valid CFA samples')
    test = error[positive]
    worst = np.unravel_index(np.argmax(error), error.shape)
    check = {
        'all_max': max_all,
        'valid_max': max_valid,
        'valid_nonnegative_count': int(positive.sum()),
        'valid_nonnegative_max': float(test.max()),
        'valid_nonnegative_p95': float(np.quantile(test, .95)),
        'valid_nonnegative_p99': float(np.quantile(test, .99)),
        'valid_negative_count': int(negative.sum()),
        'valid_negative_max_error': float(error[negative].max()) if negative.any() else None,
        'worst': {
            'visible_y': int(y + worst[0]),
            'visible_x': int(x + worst[1]),
            'cfa': int(cfa[worst]),
            'mosaic': float(mosaic[worst]),
            'expected_wb': float(expected[worst]),
            'actual': float(own[worst]),
        },
    }
    print(json.dumps({'name': name, 'own_cfa_diagnostic': check}, indent=2), flush=True)
    if check['valid_nonnegative_max'] > 1e-5:
        raise RuntimeError(f'Own CFA mismatch at valid nonnegative sites {name}: {check}')

    transform = camera_to_srgb(mat)
    coeff = (YCOEF @ transform) * wb
    # Reproduce gallery's exact full-frame sampled green-linear channel percentile.
    lum = rgb[::8, ::8] @ transform[1, :]
    exposure = float(np.clip(.7 / max(float(np.percentile(lum, 95)), 1e-6), .05, 8.))
    scale = min(1., 1500 / max(rgb.shape[:2]))
    small = cv2.resize(
        rgb,
        (round(rgb.shape[1] * scale), round(rgb.shape[0] * scale)),
        interpolation=cv2.INTER_AREA,
    )
    preview = display(small, transform, exposure)
    im = Image.fromarray(preview)
    draw = ImageDraw.Draw(im)
    draw.rectangle(
        (round(x * scale), round(y * scale), round((x + w) * scale), round((y + h) * scale)),
        outline=(255, 40, 40),
        width=3,
    )
    im = Image.fromarray(orient(np.asarray(im), meta.get('flip', 0)))
    im.save(OUT / f'{name}-fullframe-roi.png')
    np.savez_compressed(
        OUT / f'{name}.npz',
        mosaic=mosaic,
        cfa=cfa,
        valid=valid,
        before=before,
        wb=wb,
        transform=transform,
        coeff=coeff,
        box=np.array([y, x, h, w]),
        flip=meta.get('flip', 0),
        maximum=maximum,
        black_levels=black,
        source=str(path),
        exposure=exposure,
    )
    counts = {
        c: {'sites': int((cfa == i).sum()), 'clipped': int(((cfa == i) & ~valid).sum())}
        for i, c in enumerate('RGB')
    }
    result = {
        'name': name,
        'source': str(path),
        'source_sha256': src_hash,
        'source_sha256_after': sha(path),
        'box_y_x_h_w': [y, x, h, w],
        'flip': meta.get('flip', 0),
        'metadata': meta,
        'exposure': exposure,
        'exposure_definition': 'gallery: .7 / p95((full before sampled [::8,::8]) @ transform[1,:]), clipped to .05..8',
        'black_levels': black.tolist(),
        'maximum': maximum,
        'wb': wb.tolist(),
        'coeff': coeff.tolist(),
        'plateau_peaks': {str(k): [int(p) for p in v] for k, v in peaks.items()},
        'counts': counts,
        'own_cfa_max_abs_error': max_all,
        'own_cfa_valid_max_abs_error': max_valid,
        'own_cfa_diagnostic': check,
        'clipping_method': 'existing plateau_map.clip_map, top 2% nominal white, hist peaks, 128px tiles; no knee correction',
    }
    if result['source_sha256_after'] != src_hash:
        raise RuntimeError('Source changed during processing')
    (OUT / f'{name}-audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
    del raw, cfafull, clipped, levels, rgb, small, lum, before, mosaic
    gc.collect()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    entries = json.loads((ROOT / 'inputs/raw-testset.json').read_text())['added_samples']['raw']
    for name in BOXES:
        entry = next(e for e in entries if e['name'] == name)
        run(entry)


if __name__ == '__main__':
    main()
