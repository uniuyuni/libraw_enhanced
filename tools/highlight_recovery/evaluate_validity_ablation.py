#!/usr/bin/env python3
"""Controlled ROI-only diagnostics using existing highlight validity audit packs."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter, uniform_filter, distance_transform_edt

from evaluate_highlight_recovery import display
from evaluate_highlight_masked_rgb import masked_recovery
from highlight_gate_trials import retain_green
from export_highlight_recovery_gallery import orient, linear_display

BASE = Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs')
INPUT = BASE / 'highlight-validity-audit'
OUTPUT = BASE / 'highlight-validity-ablation'
VARIANTS = ('final', 'before', 'restored', 'anchored', 'ratioonly', 'current', 'weighted', 'source', 'source_noloca')
CAVEAT = ('Conservative sensor-space footprint proxy, not proof that every demosaiced component is valid. '
          'Restored pixels are not ground truth. The anchored variant preserves final RGB ratios and tests intensity changes; '
          'it does not necessarily match every supported channel. Restoring valid red or blue while retaining green estimated from the old red/blue values can disrupt a coupled model; a poor restored appearance does not establish that rewriting valid values is indispensable. These interventions are not replacement algorithms. SDR clipping score describes the rendering only, not aesthetic quality.')


def footprint_size(cfa):
    # A Bayer tile repeats every two pixels; X-Trans is six-periodic.
    return 5 if (cfa.shape[0] > 2 and cfa.shape[1] > 2 and
                 np.array_equal(cfa[2:, :], cfa[:-2, :]) and
                 np.array_equal(cfa[:, 2:], cfa[:, :-2])) else 7


def restoration_amount(cfa, clipped, mosaic, ceiling, size=None):
    size = size or footprint_size(cfa)
    relative = mosaic / np.asarray(ceiling)[cfa]
    amounts = []
    for channel in range(3):
        own = cfa == channel
        bad = own & (clipped | ~np.isfinite(relative) | (relative >= .98) | (relative < 0))
        unsafe = maximum_filter(bad.astype(np.uint8), size=size, mode='constant', cval=1) > 0
        coverage = uniform_filter(own.astype(np.float32), size=size, mode='constant', cval=0) > 0
        safe = (~unsafe) & coverage
        # Expand the exclusion around invalid footprints before the distance-based fade.
        safe = minimum_filter(safe.astype(np.uint8), size=size, mode='constant', cval=0) > 0
        t = np.minimum(distance_transform_edt(safe) / 24., 1.)
        amounts.append((t*t*(3-2*t)).astype(np.float32))
    return np.stack(amounts, axis=-1)


def intervene(before, final, amount):
    finite = np.isfinite(before) & np.isfinite(final)
    amount = np.where(finite, amount, 0)
    restored = final + amount * np.where(finite, before-final, 0)
    a = np.where(finite & (before > 1e-6) & (final > 1e-6), amount, 0)
    numerator = np.sum(a * np.where(finite, before*final, 0), axis=-1)
    denominator = np.sum(a * np.where(finite, final*final, 0), axis=-1)
    scalar = np.divide(numerator, denominator, out=np.ones_like(numerator), where=denominator > 1e-12)
    scalar = 1 + np.max(a, axis=-1) * (scalar-1)
    anchored = final * scalar[..., None]
    return restored, anchored


def metrics(image, final, pack, encoded):
    h, w = image.shape[:2]
    interior = np.zeros((h, w), bool)
    if h > 64 and w > 64:
        interior[32:-32, 32:-32] = True
    cfa = pack['cfa']; mosaic = pack['mosaic']; ceiling = pack['ceiling']; wb = pack['wb']
    rel = mosaic / ceiling[cfa]
    valid = interior & ~pack['clipped'].astype(bool) & np.isfinite(rel) & (rel >= 0) & (rel < .98)
    own = np.take_along_axis(image, cfa[..., None], axis=-1)[..., 0]
    measured = mosaic * wb[cfa]
    valid &= np.isfinite(own) & np.isfinite(measured)
    residual = np.abs(own[valid]-measured[valid])
    clipped_valid = interior & pack['clipped'].astype(bool) & np.isfinite(own) & np.isfinite(measured)
    deficit = measured[clipped_valid] - own[clipped_valid]
    below = deficit > .001
    # Camera RGB log ratios and display-space Y are descriptive, not perceptual scores.
    finite = np.all(np.isfinite(image) & np.isfinite(final) & (image > 1e-6) & (final > 1e-6), axis=-1) & interior
    if np.any(finite):
        logdiff = np.log(image[finite]) - np.log(final[finite])
        logdiff -= logdiff.mean(axis=-1, keepdims=True)
        chroma = float(np.mean(np.abs(logdiff)))
    else: chroma = None
    coeff = np.array([.2126, .7152, .0722]) @ pack['transform']
    dy = (image-final) @ coeff
    ys = dy[interior & np.isfinite(dy)]
    return dict(clipped_bounds=dict(sites=int(clipped_valid.sum()), below_measured_gt_0_001=int(below.sum()), mean_negative_deficit=float(deficit[below].mean()) if np.any(below) else None), valid_own_sites=int(valid.sum()), own_residual_mae=float(residual.mean()) if residual.size else None,
                mean_linear_luminance_change=float(ys.mean()) if ys.size else None,
                mean_abs_linear_luminance_change=float(np.abs(ys).mean()) if ys.size else None,
                affected_pixels=int(np.count_nonzero(interior & np.any(np.abs(image-final) > 1e-6, axis=-1))),
                mean_abs_log_ratio_change=chroma,
                display_channel_at_254_fraction=float(np.mean(encoded >= 254)))


def process(path, output):
    fingerprint = hashlib.sha256(path.read_bytes() + Path(__file__).read_bytes()).hexdigest()
    dest = output / path.parent.name / path.stem
    marker = dest / 'metadata.json'
    if marker.exists():
        old = json.loads(marker.read_text())
        if old.get('fingerprint') == fingerprint and all((dest / f'{v}{s}.png').exists() for v in VARIANTS for s in ('', '-preview', '-evm2', '-evm2-preview', '-evm4', '-evm4-preview')) and (dest / 'contact.png').exists():
            return old
    dest.mkdir(parents=True, exist_ok=True)
    with np.load(path, allow_pickle=False) as p:
        pack = {k: p[k] for k in p.files}
    before, final = pack['before'], pack['final']
    amount = restoration_amount(pack['cfa'], pack['clipped'].astype(bool), pack['mosaic'], pack['ceiling'])
    restored, anchored = intervene(before, final, amount)
    images = {v: pack[v] for v in VARIANTS if v not in ('restored', 'anchored', 'source_noloca')}
    weighted_noloca = masked_recovery(before, pack['ratioonly'], pack['weight'])
    source_noloca, _ = retain_green(before, pack['ratioonly'], weighted_noloca, pack['weight'])
    images.update(restored=restored, anchored=anchored, source_noloca=source_noloca)
    results = {}
    for variant in VARIANTS:
        encoded = orient(display(images[variant], pack['transform'], float(pack['exposure'])), int(pack['flip']))
        cv2.imwrite(str(dest / f'{variant}.png'), cv2.cvtColor(encoded, cv2.COLOR_RGB2BGR))
        h, w = encoded.shape[:2]; scale = min(1., 900/max(h, w))
        preview = cv2.resize(encoded, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA) if scale < 1 else encoded
        cv2.imwrite(str(dest / f'{variant}-preview.png'), cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))
        evm2 = orient(linear_display(images[variant], pack['transform'], float(pack['exposure']) * .25), int(pack['flip']))
        cv2.imwrite(str(dest / f'{variant}-evm2.png'), cv2.cvtColor(evm2, cv2.COLOR_RGB2BGR))
        evm2_preview = cv2.resize(evm2, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA) if scale < 1 else evm2
        cv2.imwrite(str(dest / f'{variant}-evm2-preview.png'), cv2.cvtColor(evm2_preview, cv2.COLOR_RGB2BGR))
        results[variant] = metrics(images[variant], final, pack, encoded)
        results[variant]['evm2_channel_at_254_fraction'] = float(np.mean(evm2 >= 254))
        evm4 = orient(linear_display(images[variant], pack['transform'], float(pack['exposure']) * .0625), int(pack['flip']))
        cv2.imwrite(str(dest / f'{variant}-evm4.png'), cv2.cvtColor(evm4, cv2.COLOR_RGB2BGR))
        evm4_preview = cv2.resize(evm4, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA) if scale < 1 else evm4
        cv2.imwrite(str(dest / f'{variant}-evm4-preview.png'), cv2.cvtColor(evm4_preview, cv2.COLOR_RGB2BGR))
        results[variant]['evm4_channel_at_254_fraction'] = float(np.mean(evm4 >= 254))
    tiles = []
    for variant in ('final', 'before', 'restored', 'anchored'):
        tile = cv2.imread(str(dest / f'{variant}-preview.png'))
        header = np.full((34, tile.shape[1], 3), 245, dtype=np.uint8)
        cv2.putText(header, variant, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(np.vstack([header, tile]))
    cv2.imwrite(str(dest / 'contact.png'), np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
    pairs = {}
    coeff = np.array([.2126, .7152, .0722]) @ pack['transform']
    for label, a, b in (('field', 'final', 'source'), ('green_retain', 'source', 'weighted'), ('loca', 'current', 'ratioonly'), ('weighted_loca', 'source', 'source_noloca')):
        delta = images[a] - images[b]
        inside = delta[32:-32, 32:-32] if min(delta.shape[:2]) > 64 else delta[:0, :0]
        dy = inside @ coeff
        pairs[label] = dict(a=a, b=b, affected_pixels=int(np.count_nonzero(np.any(np.abs(inside) > 1e-6, axis=-1))),
                            mean_linear_luminance_change=float(np.mean(dy)) if dy.size else None,
                            mean_abs_linear_luminance_change=float(np.mean(np.abs(dy))) if dy.size else None)
    data = dict(image=path.parent.name, roi=path.stem, label=str(pack['label']), raw_box=pack['raw_box'].tolist(),
                native_size=[int(before.shape[1]), int(before.shape[0])], flip=int(pack['flip']),
                fingerprint=fingerprint, source_pack=str(path), footprint_size=footprint_size(pack['cfa']),
                mean_restoration_amount=float(amount.mean()), caveat=CAVEAT, stage_pairs=pairs, variants=results)
    tmp = marker.with_suffix('.tmp'); tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2)); tmp.replace(marker)
    print(path.parent.name, path.stem, flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--input', type=Path, default=INPUT); parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args(); cv2.setNumThreads(1); args.output.mkdir(parents=True, exist_ok=True)
    records = [process(path, args.output) for path in sorted(args.input.glob('*/roi*.npz'))]
    tmp = args.output / 'results.tmp'; tmp.write_text(json.dumps(records, ensure_ascii=False, indent=2)); tmp.replace(args.output / 'results.json')

if __name__ == '__main__': main()
