"""Pre-demosaic CFA observation maps. No estimated confidence is invented."""
from __future__ import annotations

import numpy as np


def build_sensor_maps(raw_dn, metadata, raw_origin, *, levels_domain_verified=False):
    """Build ROI maps in raw-origin coordinates from an unpack-time snapshot.

    Black/white levels are LibRaw-reported candidates. Only caller-confirmed
    agreement with the returned RAW DN domain and applicability of the reported
    white threshold to every CFA slot enable classification against that declared
    threshold. This does not guarantee detection of physical saturation: a
    channel plateau can occur below the global maximum. The default preserves
    saturation as unknown. Variance is never fabricated.
    """
    raw = np.asarray(raw_dn)
    if raw.ndim != 2 or raw.dtype != np.uint16 or not raw.size:
        raise ValueError('raw_dn must be a nonempty 2D uint16 CFA observation')
    if not isinstance(levels_domain_verified, (bool, np.bool_)):
        raise ValueError('levels_domain_verified must be boolean')
    if len(raw_origin) != 2 or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in raw_origin):
        raise ValueError('raw_origin must contain integer top and left')
    top, left = (int(v) for v in raw_origin)
    if metadata.get('stage') != 'unpack_snapshot':
        raise ValueError('metadata must be an unpack-time sensor snapshot')
    geo, sensor = metadata['geometry'], metadata['sensor']
    h, w = raw.shape
    if top < 0 or left < 0 or top+h > geo['raw_height'] or left+w > geo['raw_width']:
        raise ValueError('ROI falls outside RAW bounds')
    pattern = np.asarray(geo['raw_origin_pattern'])
    if pattern.ndim != 2 or not pattern.size or pattern.dtype.kind not in 'iu' or np.any((pattern < 0) | (pattern > 3)):
        raise ValueError('four-slot raw-origin CFA pattern is unavailable')
    ry = np.arange(top, top+h, dtype=np.int64)[:, None]
    rx = np.arange(left, left+w, dtype=np.int64)[None, :]
    cfa = pattern[ry % pattern.shape[0], rx % pattern.shape[1]].astype(np.uint8)
    mt, ml = int(geo['top_margin']), int(geo['left_margin'])
    active = ((ry >= mt) & (ry < mt+int(geo['active_height'])) &
              (rx >= ml) & (rx < ml+int(geo['active_width'])))
    optical_mask = np.zeros(raw.shape, dtype=bool)
    rectangles = geo.get('masked_areas_tlbr')
    optical_mask_known = rectangles is not None
    if rectangles is not None:
        for rect in rectangles:
            if len(rect) != 4 or any(not isinstance(v, (int, np.integer)) for v in rect):
                raise ValueError('invalid optical mask rectangle')
            t, l, b, r = map(int, rect)
            if (t, l, b, r) == (0, 0, 0, 0):
                continue
            if t < 0 or l < 0 or b <= t or r <= l or b > geo['raw_height'] or r > geo['raw_width']:
                raise ValueError('invalid optical mask rectangle')
            optical_mask |= (ry >= t) & (ry < b) & (rx >= l) & (rx < r)
    finite = np.isfinite(raw)
    measured = active & finite
    eligible = measured & ~optical_mask & optical_mask_known
    black = None
    black_reason = None
    try:
        cblack = np.asarray(sensor['black_cblack_full'], dtype=np.float64)
        base = float(sensor['black_base'])
        rows, cols = int(sensor['black_repeat_rows']), int(sensor['black_repeat_cols'])
        if cblack.ndim != 1 or cblack.size < 6 or not np.isfinite(cblack).all() or not np.isfinite(base) or rows < 0 or cols < 0 or ((rows == 0) != (cols == 0)) or 6+rows*cols > cblack.size:
            raise ValueError('invalid black repeat metadata')
        black = base+cblack[cfa]
        if rows and cols:
            indices = 6+((ry-mt) % rows)*cols+(rx-ml) % cols
            black = black+cblack[indices]
        black = np.where(active, black, np.nan)
    except (KeyError, TypeError, ValueError, OverflowError):
        black_reason = 'black levels missing or invalid'
    white = sensor.get('maximum')
    white_ok = isinstance(white, (int, float, np.integer, np.floating)) and np.isfinite(white) and white > 0
    white_level = np.where(active, float(white), np.nan) if white_ok else None
    candidate = eligible & (raw >= white) if white_ok else np.zeros(raw.shape, bool)
    domain_ok = bool(levels_domain_verified and white_ok and black is not None and
                     np.all(black[active] < float(white)))
    saturation_known = eligible & domain_ok
    saturated = candidate & saturation_known
    valid = measured & saturation_known & ~saturated
    reason = ('caller confirmed same-domain LibRaw levels' if domain_ok else
              black_reason or ('white level missing or invalid' if not white_ok else
                               'RAW/level domain not independently verified'))
    return {'raw_dn': raw, 'raw_origin': (top, left), 'cfa': cfa,
            'active': active, 'optically_masked': optical_mask, 'optical_mask_known': optical_mask_known, 'finite': finite, 'measured': measured,
            'black_level': black, 'white_level': white_level,
            'reported_saturation_candidate': candidate,
            'saturated': saturated, 'saturation_known': saturation_known,
            'observation_valid': valid, 'relative_weight': valid.astype(np.float32),
            'relative_weight_state': 'unit proxy on eligible sites, not a probability',
            'variance': None, 'noise_state': 'unknown',
            'level_state': 'caller_verified' if domain_ok else 'unknown',
            'level_reason': reason,
            'black_level_semantics': 'LibRaw reported base + slot + active-origin repeat; DN, not postprocess black',
            'white_level_semantics': 'LibRaw reported maximum candidate, not full-well or linear_max'}


def combine_censor_candidates(candidates, shape):
    """Combine known censor candidates; unknown is not a negative observation.

    Known refers to the candidate classification, not physical saturation.
    This is evidence union, not a physical saturation guarantee or a noise model.
    """
    if (not isinstance(shape, (tuple, list)) or len(shape) != 2 or
            any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v <= 0 for v in shape)):
        raise ValueError('shape must contain two positive integers')
    shape = tuple(int(v) for v in shape)
    if not isinstance(candidates, (tuple, list)) or not candidates:
        raise ValueError('at least one candidate is required')
    any_true = np.zeros(shape, dtype=bool)
    any_false = np.zeros(shape, dtype=bool)
    all_known = np.ones(shape, dtype=bool)
    sources = []
    names = set()
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError('candidate must be a dictionary')
        name, source, state = (candidate.get(k) for k in ('name', 'source', 'state'))
        if (not isinstance(name, str) or not name.strip() or
                not isinstance(source, str) or not source.strip() or
                state not in ('unknown', 'relative', 'empirical', 'sensor_calibrated')):
            raise ValueError('candidate needs a name, source and valid state')
        if name in names:
            raise ValueError('candidate names must be unique')
        names.add(name)
        known = np.asarray(candidate.get('known'))
        if known.shape != shape or known.dtype.kind != 'b':
            raise ValueError('known must be a matching boolean mask')
        if state == 'unknown' and known.any():
            raise ValueError('unknown candidate cannot have known classifications')
        mask = candidate.get('mask')
        if mask is None:
            if known.any():
                raise ValueError('a missing mask cannot have known values')
            mask = np.zeros(shape, dtype=bool)
        else:
            mask = np.asarray(mask)
            if mask.shape != shape or mask.dtype.kind != 'b':
                raise ValueError('candidate mask must be matching and boolean')
        any_true |= mask & known
        any_false |= ~mask & known
        all_known &= known
        sources.append({'name': name, 'source': source, 'state': state})
    return {'candidate_union': any_true, 'censor_known': any_true | all_known,
            'disagreement': any_true & any_false, 'sources': sources,
            'semantics': 'candidate evidence only; not a physical saturation guarantee or calibrated variance'}
