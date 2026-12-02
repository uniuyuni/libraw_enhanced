"""Fuse RAW colour and appearance evidence before applying the edit weight."""

import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path('/Users/uniuyuni/PythonProjects/ShadeWave/scripts')
RATIO_PROTOTYPE = Path(__file__).resolve().parents[1] / 'raw-ratio-propagation-20261117'
sys.path[:0] = [str(RATIO_PROTOTYPE), str(SCRIPTS)]

from local_highlight_fill import implement_local_fill
from ratio_evidence import propagate as raw_colour


def propagate(mosaic, cfa, valid, wb, before, base, weight, core, *, y_coeff=None):
    """Blend over a base that already satisfies the active positive-G floor.

    CFA codes are 0 (R), 1 (G) and 2 (B). With a four-entry white balance,
    only the first three entries are used.
    """
    mosaic, cfa, valid, wb, before, base, weight, core = (
        np.asarray(value) for value in (mosaic, cfa, valid, wb, before, base, weight, core)
    )
    coeff = np.asarray([.2126, .7152, .0722] if y_coeff is None else y_coeff)
    shape = base.shape[:2]
    if (base.ndim != 3 or base.shape[2] != 3 or not all(shape)
            or before.shape != base.shape
            or any(value.shape != shape for value in (mosaic, cfa, valid, weight, core))
            or valid.dtype.kind != 'b' or core.dtype.kind != 'b'):
        raise ValueError('expected matching nonempty RGB, RAW, CFA, weight and boolean masks')
    if cfa.dtype.kind not in 'iu' or np.any((cfa < 0) | (cfa > 2)):
        raise ValueError('CFA codes must be 0 (R), 1 (G) or 2 (B)')
    if (any(rgb.dtype.kind != 'f' or rgb.dtype.itemsize > 8
            or not np.isfinite(rgb).all() for rgb in (base, before))
            or mosaic.dtype.kind not in 'fiu' or not np.isfinite(mosaic[valid]).all()):
        raise ValueError('expected finite float RGB (up to float64) and finite observed RAW')
    if (weight.dtype.kind not in 'bifu' or not np.isfinite(weight).all()
            or np.any((weight < 0) | (weight > 1))):
        raise ValueError('weight must be finite and lie in [0, 1]')
    if (wb.ndim != 1 or wb.size not in (3, 4) or wb.dtype.kind not in 'fiu'
            or not np.isfinite(wb[:3]).all() or np.any(wb[:3] <= 0)
            or coeff.shape != (3,) or coeff.dtype.kind not in 'fiu'
            or not np.isfinite(coeff).all()):
        raise ValueError('expected finite positive white balance and three finite Y coefficients')
    wb = wb[:3]
    coeff = coeff.astype(np.float64)

    active = (weight > 0) & ~core
    out = base.copy()
    if not active.any():
        return out, {'editable': 0, 'changed': 0}, [valid] * 3
    before_green = before[..., 1]
    if np.any(active & (before_green > 0) & (base[..., 1] < before_green)):
        raise ValueError('base must satisfy the positive-G floor on the active region')

    # RAW fitting, guide and anchors do not depend on weight magnitude.
    # Request the full proposal and apply the soft weight after fusion.
    raw, raw_info, evidence = raw_colour(
        mosaic, cfa, valid, wb, before, base, active.astype(float), core
    )
    colour, filled, _, fill_info = implement_local_fill(
        base, before, valid, cfa, coeff, radius=3, preserve_mask=core
    )
    source_y = base @ coeff
    raw_y = raw @ coeff
    fill_y = filled @ coeff
    colour_y = colour @ coeff
    mask = (active & (base >= 0).all(axis=-1)
            & np.isfinite(raw).all(axis=-1) & np.isfinite(colour).all(axis=-1)
            & (raw[..., 1] > 0) & (colour[..., 1] > 0) & (before_green > 0))
    for luminance in (source_y, raw_y, fill_y, colour_y):
        mask &= np.isfinite(luminance) & (luminance > 0)

    green = evidence['coverage'][1]
    texture = np.zeros_like(source_y)
    finfo = np.finfo(np.float64)
    for channel in range(3):
        info = evidence['fit_infos'][channel]
        scale = np.maximum(
            info['count'] * before[..., channel].astype(float)**2, finfo.tiny
        )
        flat = ((abs(info['sst']) <= 64 * finfo.eps * scale)
                & (info['press'] <= 64 * finfo.eps * scale))
        lack = np.where(flat, 0., 1 - evidence['adequacy'][channel])
        supported_texture = np.where(
            evidence['geometry'][channel], lack * evidence['coverage'][channel], 0.
        )
        texture = np.maximum(texture, supported_texture)

    g = green[mask]
    t = texture[mask]
    q_raw = raw[mask] / raw_y[mask, None]
    q_prior = colour[mask] / colour_y[mask, None]
    q = g[:, None] * q_raw + (1 - g[:, None]) * q_prior
    prior_log_y = t * np.log(source_y[mask]) + (1 - t) * np.log(fill_y[mask])
    log_y = g * np.log(raw_y[mask]) + (1 - g) * prior_log_y

    y = np.exp(log_y)
    lower = before_green[mask].astype(float) / q[:, 1]
    floor = y < lower
    y = np.maximum(y, np.nextafter(lower, np.inf))
    candidate = q * y[:, None]
    if (not np.isfinite(candidate).all()
            or np.any(abs(candidate) > np.finfo(base.dtype).max)):
        raise ValueError('unrepresentable inferred HDR output')

    original = base[mask].astype(float)
    w = weight[mask].astype(float)
    blended = original + w[:, None] * (candidate - original)
    blended[w == 1] = candidate[w == 1]
    if not np.isfinite(blended).all():
        raise ValueError('unrepresentable blended HDR output')
    blended = blended.astype(base.dtype)

    # Both endpoints satisfy the floor in real arithmetic. Correct a possible
    # rounding loss, including when the original green has greater precision.
    floor_green = before_green[mask]
    bad = blended[:, 1] < floor_green
    if bad.any():
        rounded_floor = floor_green[bad].astype(base.dtype)
        below = rounded_floor < floor_green[bad]
        rounded_floor[below] = np.nextafter(
            rounded_floor[below], np.asarray(np.inf, dtype=base.dtype)
        )
        blended[bad, 1] = rounded_floor
    out[mask] = blended

    return out, {
        'raw_colour': raw_info,
        'appearance_prior': fill_info,
        'editable': int(mask.sum()),
        'changed': int(np.any(out != base, axis=-1).sum()),
        'G_luminance_floor_count': int(floor.sum()),
        'G_rounding_fix': int(bad.sum()),
        'texture_weight_mean': float(t.mean()) if t.size else None,
        'state': 'Green coverage and PRESS nonplanarity are different relative evidence fields, not calibrated confidence',
    }, evidence['geometry']
