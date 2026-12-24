#!/usr/bin/env python3
"""Create haloed, fixed-input measurement crops; never modify RAW or reference."""
import gc
import hashlib
import json
from pathlib import Path

import libraw_enhanced as lre
import numpy as np
import highlight_trial_native as native

from cores import decode_profile as D
from evaluate_highlight_recovery import old_helpers, sensor_metadata, camera_to_srgb
old_helpers()
import _decode_baseline_helper as H

ROOT = Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw')
OUT = ROOT / 'outputs/raw-luminance-detail/probes'
OLD = Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs')
VERSION = '0.1.1'
HALO = 96
COEF = np.array([.2126, .7152, .0722], np.float32)
CASES = {
    '_DSF4124': [
        ('flower_petals', (3168, 6528, 300, 300)),
        ('flower_leaves', (4300, 1850, 300, 300)),
        ('flower_other', (3900, 300, 300, 300)),
    ],
    'IMGP1858': [
        ('sky_branches', (1750, 450, 300, 300)),
        ('sky_trees', (2400, 4608, 300, 300)),
    ],
    'X-T5 Room': [
        ('room_curtain', (900, 6300, 300, 300)),
        ('room_wall', (3600, 4600, 300, 300)),
    ],
}


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def process(entry, cases):
    name = entry['name']
    path = Path(entry['path'])
    raw_hash = sha(path)
    if raw_hash != entry['sha256']:
        raise RuntimeError(f'Input hash differs: {path}')
    prior = OLD / 'highlight-green-fullframe' / name
    reference_path = prior / 'green-linear.npy'
    reference_hash = sha(reference_path)
    record = json.loads((prior / 'result.json').read_text())
    meta = sensor_metadata(path)
    kw = D.postprocess_kwargs(D.get_profile(D.PV1), lre)
    kw.update(output_color=lre.ColorSpace.Raw, defringe=False, defringe_green=False,
              axial_ca_correction=False, lateral_ca_correction=False, highlight_mode=0)
    with H.suppress_native_output(), lre.imread(str(path)) as dec:
        sizes = dec.sizes
        raw = np.asarray(dec.raw_image).reshape(sizes.raw_height, sizes.raw_width).copy()
        rgb = dec.postprocess(**kw)
        info = dec.signal_metadata
        matrix = dec.color_matrix_prophoto
    if info is None or info['black_levels'] is None or info['spatial_black_levels']:
        raise RuntimeError(f'Unsupported black-level metadata: {name}')
    if rgb.shape[:2] != (meta['height'], meta['width']):
        raise RuntimeError(f'Geometry mismatch: {name}')
    reference = np.load(reference_path, mmap_mode='r')
    if reference.shape != rgb.shape:
        raise RuntimeError(f'Reference geometry mismatch: {name}')
    black = np.asarray(info['black_levels'][:3], np.float32)
    wb4 = np.asarray(info['white_balance'][:4], np.float32)
    wb = wb4[:3]
    maximum = float(info['normalization_maximum'])
    transform = camera_to_srgb(matrix)
    if not np.allclose(transform, record['transform'], rtol=0, atol=1e-6):
        raise RuntimeError(f'Transform differs from prior reference: {name}')
    coeff = (COEF @ transform) * wb
    pattern = np.asarray(meta['raw_pattern'], np.uint8)
    period = len(pattern)
    cfa_all = pattern[np.arange(raw.shape[0])[:, None] % period,
                      np.arange(raw.shape[1])[None, :] % period]
    _, plateau, _, _ = old_helpers()
    clipped, _, peaks = plateau.clip_map(raw, cfa_all, float(black.min()), meta['white'])
    native_rgb = None
    if name == 'IMGP1858':
        top, left = meta['top_margin'], meta['left_margin']
        visible = np.s_[top:top + meta['height'], left:left + meta['width']]
        mosaic_full = (raw[visible].astype(np.float32) - black[cfa_all[visible]]) / maximum
        native_rgb = native.demosaic(mosaic_full, path, wb4, maximum)
        del mosaic_full
    manifest_path = OUT / 'probes-manifest.json'
    old_cases = json.loads(manifest_path.read_text())['cases'] if manifest_path.exists() else []
    results = []
    for label, (y, x, h, w) in cases:
        oy, ox = max(0, y-HALO), max(0, x-HALO)
        end_y, end_x = min(rgb.shape[0], y+h+HALO), min(rgb.shape[1], x+w+HALO)
        oh, ow = end_y-oy, end_x-ox
        inner = [y-oy, x-ox, h, w]
        sl_raw = np.s_[meta['top_margin']+oy:meta['top_margin']+end_y,
                       meta['left_margin']+ox:meta['left_margin']+end_x]
        cfa = cfa_all[sl_raw].copy()
        valid = (~clipped[sl_raw]).copy()
        mosaic = (raw[sl_raw].astype(np.float32)-black[cfa])/maximum
        before_pv1 = np.ascontiguousarray(rgb[oy:end_y, ox:end_x])
        before = (np.ascontiguousarray(native_rgb[oy:end_y, ox:end_x])
                  if native_rgb is not None else before_pv1)
        ref = np.ascontiguousarray(reference[oy:end_y, ox:end_x])
        measured = mosaic*wb[cfa]
        own = np.take_along_axis(before, cfa[..., None], axis=-1)[..., 0]
        delta = np.abs(own-measured)
        positive = valid & (measured >= 0)
        negative = valid & (measured < 0)
        if not positive.any():
            raise RuntimeError(f'No valid nonnegative pixels: {name} {label}')
        idx = np.unravel_index(np.argmax(np.where(positive, delta, -1)), delta.shape)
        worst = {'visible_y':int(oy+idx[0]), 'visible_x':int(ox+idx[1]), 'cfa':int(cfa[idx]), 'mosaic':float(mosaic[idx]), 'expected_wb':float(measured[idx]), 'before':float(own[idx]), 'error':float(delta[idx])}
        if native_rgb is not None and delta[positive].max() > 1e-5:
            raise RuntimeError(f'Native bridge own-CFA mismatch: {name} {label}')
        counts = {c: int(((cfa == i) & ~valid).sum()) for i, c in enumerate('RGB')}
        output = OUT / f'{label}.npz'
        if native_rgb is not None and output.exists():
            with np.load(output) as previous:
                for key, arr in [('mosaic', mosaic), ('cfa', cfa), ('valid', valid),
                                 ('reference', ref), ('before', before_pv1)]:
                    prior = previous['before_pv1'] if key == 'before' and 'before_pv1' in previous else previous[key]
                    if not np.array_equal(prior, arr):
                        raise RuntimeError(f'Existing {key} changed for {label}')
        extra = {'before_pv1': before_pv1} if native_rgb is not None else {}
        np.savez_compressed(output, mosaic=mosaic, cfa=cfa, valid=valid, before=before,
                            reference=ref, wb=wb, transform=transform, coeff=coeff,
                            exposure=record['exposure'], flip=meta['flip'],
                            outer_box=[oy, ox, oh, ow], target_box=[y, x, h, w],
                            inner_box=inner, source=str(path), maximum=maximum,
                            black_levels=black, **extra)
        previous_audit = next((v for v in old_cases if v['name'] == label), None)
        pv1_delta = np.abs(np.take_along_axis(before_pv1, cfa[..., None], axis=-1)[..., 0] - measured)
        rgb_difference = np.abs(before_pv1 - before)
        results.append({
            'name': label, 'image': name, 'source': str(path), 'source_sha256': raw_hash,
            'reference': str(reference_path), 'reference_sha256': reference_hash,
            'output': str(output), 'outer_box': [oy, ox, oh, ow],
            'target_box': [y, x, h, w], 'inner_box': inner, 'halo_requested': HALO,
            'clip_counts_RGB': counts, 'positive_valid_count': int(positive.sum()),
            'positive_valid_max_error': float(delta[positive].max()),
            'positive_valid_p95_error': float(np.quantile(delta[positive], .95)),
            'positive_valid_p99_error': float(np.quantile(delta[positive], .99)),
            'positive_valid_above_1e5_count': int((delta[positive] > 1e-5).sum()),
            'positive_valid_worst': worst,
            'measurement_preservation_pass': bool(delta[positive].max() <= 1e-5),
            'script_version': VERSION,
            'source_rgb_route': 'native.demosaic bridge' if native_rgb is not None else 'PV1 postprocess mode 0',
            'before_provenance': 'native bridge, no green matching' if native_rgb is not None else 'PV1 postprocess highlight_mode=0',
            'vs_pv1greenchange': {'positive_valid_max_error': float(pv1_delta[positive].max()),
                                   'positive_valid_above_1e5_count': int((pv1_delta[positive] > 1e-5).sum()),
                                   'rgb_max_abs_difference': float(rgb_difference.max())},
            'prior_pv1_audit': (previous_audit.get('prior_pv1_audit', previous_audit)
                                if native_rgb is not None and previous_audit else None),
            'negative_valid_count': int(negative.sum()),
            'negative_valid_max_error': float(delta[negative].max()) if negative.any() else None,
            'plateau_peaks': {str(k): [int(p) for p in v] for k, v in peaks.items()},
            'maximum': maximum, 'black_levels': black.tolist(), 'wb': wb.tolist(),
            'flip': meta['flip'], 'exposure': record['exposure'],
        })
        print(label, counts, 'error', results[-1]['positive_valid_max_error'], flush=True)
    if sha(path) != raw_hash or sha(reference_path) != reference_hash:
        raise RuntimeError(f'Source changed while preparing: {name}')
    del raw, rgb, native_rgb, cfa_all, clipped, reference
    gc.collect()
    return results


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    entries = json.loads((ROOT / 'inputs/raw-testset.json').read_text())['existing_test_raws']
    results = []
    for name, cases in CASES.items():
        results.extend(process(next(e for e in entries if e['name'] == name), cases))
    (OUT / 'probes-manifest.json').write_text(json.dumps({'cases': results}, indent=2)+'\n')


if __name__ == '__main__':
    main()
