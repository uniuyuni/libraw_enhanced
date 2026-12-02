"""Fixed-support colour transition ablation for the archived petal crop."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter

ROOT = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path.insert(0, str(ROOT))
import review_common_blend as common
import review_factor_reachability as factor
from raw_first_real import encode, orient


def candidates(before, base, harmonic, coeff):
    existing, guards = factor.build(base, harmonic, coeff, before)
    support = np.any(harmonic != base, axis=-1)
    support &= (base > 0).all(-1) & (harmonic > 0).all(-1)
    base64 = base.astype(np.float64)
    proposal = harmonic.astype(np.float64)
    y = base64 @ coeff
    qbase = np.zeros_like(base64)
    qproposal = np.zeros_like(base64)
    qbase[support] = base64[support] / y[support, None]
    yp = proposal @ coeff
    qproposal[support] = proposal[support] / yp[support, None]
    delta = qproposal - qbase
    mass = gaussian_filter(support.astype(float), 3.)
    smooth = np.zeros_like(delta)
    for channel in range(3):
        filtered = gaussian_filter(delta[..., channel], 3.)
        smooth[..., channel] = np.divide(filtered, mass, out=np.zeros_like(mass), where=mass > 1e-8)
    distance = distance_transform_edt(support)
    t = np.clip(distance / 3., 0., 1.)
    taper = t * t * (3. - 2. * t)
    output = {'fusion': base, 'colour_only': existing['colour_only']}
    records = {'original_floor_count': guards['colour_only'],
               'support_pixels': int(support.sum())}
    for name, field, envelope in (
        ('taper', delta, taper),
        ('smooth', smooth, np.ones_like(taper)),
        ('both', smooth, taper),
    ):
        q = qbase[support] + envelope[support, None] * field[support]
        assert np.isfinite(q).all() and (q > 0).all()
        q /= (q @ coeff)[:, None]
        nominal_y = y[support]
        floor_y = before[..., 1][support] / q[:, 1]
        effective_y = np.maximum(nominal_y, floor_y)
        image = base64.copy()
        image[support] = effective_y[:, None] * q
        image[..., 1][support] = np.maximum(image[..., 1][support], before[..., 1][support])
        assert np.array_equal(image[~support], base64[~support])
        assert np.isfinite(image).all()
        output[name] = image
        records[name] = {
            'floor_count': int((floor_y > nominal_y + 1e-10).sum()),
            'floor_max_shortfall': float(np.maximum(before[..., 1][support] - image[..., 1][support], 0).max(initial=0)),
            'eligible_colour_positive': True,
            'outside_support_bit_equal': bool(np.array_equal(image[~support], base64[~support])),
            'taper_min': float(envelope[support].min()) if support.any() else None,
        }
    return output, support, distance, records


def edge_metrics(q, reference, support, mask):
    errors, qdiff = [], []
    for axis in (0, 1):
        a, b = [slice(None), slice(None)], [slice(None), slice(None)]
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        crossing = (support[a] != support[b]) & mask[a] & mask[b]
        if crossing.any():
            jump = q[b][crossing] - q[a][crossing]
            reference_jump = reference[b][crossing] - reference[a][crossing]
            errors.extend(np.abs(jump - reference_jump).mean(-1))
            qdiff.extend(np.abs(jump).mean(-1))
    return {'pairs': len(errors),
            'reference_jump_mae_p95': float(np.quantile(errors, .95)) if errors else None,
            'colour_jump_p95': float(np.quantile(qdiff, .95)) if qdiff else None}


def photo(destination):
    d, before, base, harmonic, valid, active = common.crop_data('flower_petals', (3168, 6528, 300))
    target, covered, alignment = common.align(Image.open(common.ROOT/'0-1.png'), encode(before, d, -3))
    options, support, distance, records = candidates(before, base, harmonic, d['y_coeff'])
    converted = {name: orient(image @ d['transform'].T, int(d['flip']))
                 for name, image in options.items()}
    support = orient(support, int(d['flip']))
    distance = orient(distance, int(d['flip']))
    y_target = target @ common.Y
    y_base = converted['fusion'] @ common.Y
    halo = orient(binary_dilation(~valid | active, iterations=6), int(d['flip']))
    anchors = covered & ~halo & (y_target > .02) & (y_target < .85) & (y_base > 0)
    anchors &= (converted['fusion'] >= 0).all(-1)
    assert anchors.sum() >= 50
    gain = float(np.median(y_target[anchors] / y_base[anchors]))
    expected = json.loads((ROOT/'flower-targets-1129/flower-targets.json').read_text())['cases']['petals']
    assert abs(gain - expected['calibration']['gain']) < 1e-12
    region = covered & orient(binary_dilation(~valid, iterations=4), int(d['flip']))
    region &= (y_target > .01) & (y_target < .95)
    mask = region.copy()
    for image in converted.values():
        mask &= (image >= 0).all(-1) & ((image @ common.Y) > 0)
    assert mask.any()
    qtarget = np.zeros_like(target)
    qtarget[mask] = target[mask] / y_target[mask, None]
    high_target = y_target - gaussian_filter(y_target, 1.5)
    target_high_colour = np.stack([qtarget[..., k] - gaussian_filter(qtarget[..., k], 1.5) for k in range(3)], axis=-1)
    # Erode the valid score domain for high-frequency colour: no cross-mask zeros.
    from scipy.ndimage import binary_erosion
    high_mask = binary_erosion(mask, iterations=5)
    interior = mask & support & (distance > 3.)
    metrics = {}
    panels = [('target', factor.srgb_encode(target))]
    for name, image in converted.items():
        yi = image @ common.Y
        q = np.zeros_like(image)
        q[mask] = image[mask] / yi[mask, None]
        high_q = np.stack([q[..., k] - gaussian_filter(q[..., k], 1.5) for k in range(3)], axis=-1)
        high_y = gain * yi - gaussian_filter(gain * yi, 1.5)
        row = {'colour_mae': float(np.abs(q[mask]-qtarget[mask]).mean()),
               'colour_interior_mae': float(np.abs(q[interior]-qtarget[interior]).mean()) if interior.any() else None,
               'high_colour_mae': float(np.abs(high_q[high_mask]-target_high_colour[high_mask]).mean()) if high_mask.any() else None,
               'high_luma_mae': float(np.abs(high_y[region]-high_target[region]).mean()),
               'fixed_boundary': edge_metrics(q, qtarget, support, mask)}
        metrics[name] = row
        panels.append((name, factor.srgb_encode(image * gain)))
    canvas = Image.new('RGB', (780, 568), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    for i, (name, array) in enumerate(panels):
        x, y = (i % 3) * 260, (i // 3) * 284
        draw.text((x + 5, y + 5), name, fill='white')
        canvas.paste(Image.fromarray(array).resize((260, 260), Image.Resampling.LANCZOS), (x, y + 24))
    canvas.save(destination/'petal-blotch.png')
    return {'alignment': alignment, 'gain': gain, 'anchor_count': int(anchors.sum()),
            'fixed_score_count': int(mask.sum()), 'high_score_count': int(high_mask.sum()),
            'interior_score_count': int(interior.sum()),
            'colour_constraint': records, 'metrics': metrics,
            'note': 'Fixed internal automatic RAW recovery prototype (0-1.png), used as an appearance reference. 3px taper and sigma3 colour-delta smooth on unchanged support.'}


if __name__ == '__main__':
    destination = Path(sys.argv[1])
    if not destination.is_dir():
        raise ValueError('Output directory must exist')
    result = photo(destination)
    result['script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (destination/'petal-blotch.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
