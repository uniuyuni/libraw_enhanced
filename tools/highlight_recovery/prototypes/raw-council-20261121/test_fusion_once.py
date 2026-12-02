"""Reproduce the 32×32 CPU regression probe for one-time fusion weighting."""

import argparse
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np

from ratio_fusion_once import propagate, RATIO_PROTOTYPE
from ratio_fusion import propagate as legacy


def require_value_error(probe, message):
    try:
        probe()
    except ValueError as error:
        if message not in str(error):
            raise
    else:
        raise AssertionError(f'expected ValueError containing {message!r}')


def run_probe():
    yy, xx = np.indices((32, 32))
    cfa = (yy % 2 + xx % 2).astype(np.uint8)
    roi = (yy >= 10) & (yy < 22) & (xx >= 10) & (xx < 22)
    valid = ~(roi & (cfa == 1))
    before = np.full((32, 32, 3), .5, np.float64)
    base = before.copy()
    base[roi, 1] = .8
    mosaic = np.full(roi.shape, .5)
    wb = np.ones(3)
    core = np.zeros_like(roi)
    full, _, _ = propagate(mosaic, cfa, valid, wb, before, base, roi, core)

    records = []
    for strength in (0., 1e-8, 1e-4, .5, 1.):
        weight = strength * roi
        old, _, _ = legacy(mosaic, cfa, valid, wb, before, base, weight, core)
        out, _, _ = propagate(mosaic, cfa, valid, wb, before, base, weight, core)
        expected = base + weight[..., None] * (full - base)
        np.testing.assert_allclose(out, expected, rtol=0, atol=np.finfo(base.dtype).eps)
        assert np.array_equal(out[~roi], base[~roi])
        assert (out[roi, 1] >= before[roi, 1]).all()
        records.append({
            'weight': strength,
            'legacy_max_rgb_delta': float(np.max(abs(old - base))),
            'once_max_rgb_delta': float(np.max(abs(out - base))),
        })
    np.testing.assert_array_equal(old, full)
    assert np.isclose(records[1]['legacy_max_rgb_delta'], .3)
    assert np.isclose(records[1]['once_max_rgb_delta'], 3e-9, rtol=1e-6, atol=0)
    hdr, _, _ = propagate(4 * mosaic, cfa, valid, wb, 4 * before, 4 * base, roi, core)
    np.testing.assert_allclose(hdr, 4 * full, rtol=1e-12, atol=1e-14)
    assert (hdr[roi] > 1).all()

    base32, before32 = base.astype(np.float32), before.astype(np.float32)
    core32 = core.copy()
    core32[14, 14] = True
    base32[14, 14] = [1.5, 1.75, -.125]
    base32[10, 10, 2] = -.2
    base32[0, 0] = [-0., -.25, 2.25]
    before32[16:19, 16:19, 1] = .68
    negatives = (base32 < 0).any(axis=-1)
    protected = core32 | ~roi | negatives
    for strength in (0., 1e-8, .4, 1.):
        out, meta, _ = propagate(mosaic, cfa, valid, wb, before32, base32, strength * roi, core32)
        np.testing.assert_array_equal(out[protected].view(np.uint32),
                                      base32[protected].view(np.uint32))
        assert out.dtype == base32.dtype and np.isfinite(out).all()
        assert (out[roi & ~core32, 1] >= before32[roi & ~core32, 1]).all()
        assert (out > 1).sum() == (base32 > 1).sum() > 0
        if strength == 0:
            np.testing.assert_array_equal(out.view(np.uint32), base32.view(np.uint32))
            assert meta['changed'] == 0

    old_negative, _, _ = legacy(mosaic, cfa, valid, wb, before32, base32, roi, core32)
    negative_active = negatives & roi & ~core32
    legacy_negative_delta = float(np.max(abs(old_negative[negative_active] - base32[negative_active])))
    once_negative_delta = float(np.max(abs(out[negative_active] - base32[negative_active])))
    assert legacy_negative_delta > 0 and once_negative_delta == 0

    for value in (-.01, 1.01, np.nan, np.inf):
        invalid_weight = np.where(roi, value, 0)
        require_value_error(
            lambda: propagate(mosaic, cfa, valid, wb, before, base, invalid_weight, core),
            'weight',
        )
    require_value_error(
        lambda: propagate(mosaic, cfa, valid, wb, before, np.zeros_like(base), roi, core),
        'positive-G floor',
    )
    require_value_error(
        lambda: propagate(mosaic, cfa, valid, wb, before, base.astype(int), roi, core),
        'float RGB',
    )
    cfa_with_green_slot_3 = cfa.copy()
    cfa_with_green_slot_3[roi & (cfa == 1)] = 3
    require_value_error(
        lambda: propagate(mosaic, cfa_with_green_slot_3, valid, wb, before, base, roi, core),
        'CFA codes',
    )
    four_entry_wb = np.append(wb, np.nan)
    using_four_wb, _, _ = propagate(mosaic, cfa, valid, four_entry_wb, before, base, roi, core)
    np.testing.assert_array_equal(using_four_wb, full)

    return {
        'status': 'passed',
        'numpy': np.__version__,
        'input': {
            'shape': [32, 32],
            'cfa': 'RGGB',
            'missing': 'G sites only, within the central 12×12 square',
            'mosaic': .5,
            'before_rgb': [.5, .5, .5],
            'base_green_in_square': .8,
        },
        'continuity': records,
        'binary_weight_legacy_max_rgb_delta': float(np.max(abs(old - full))),
        'active_hdr_peak': float(hdr[roi].max()),
        'float32_verified': {
            'core_outside_negative_pixels_bitwise_unchanged': True,
            'finite_and_dtype_preserved': True,
            'hdr_values_preserved': True,
            'active_green_floor': True,
            'zero_weight_bitwise_noop': True,
            'legacy_active_negative_pixel_max_rgb_delta': legacy_negative_delta,
            'once_active_negative_pixel_max_rgb_delta': once_negative_delta,
        },
        'validation': {
            'invalid_weights_rejected': ['negative', 'above_one', 'NaN', 'inf'],
            'active_base_below_green_floor_rejected': True,
            'integer_rgb_rejected': True,
            'cfa_3_rejected': True,
            'four_entry_wb_fourth_unused': True,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='write the JSON result to this path')
    args = parser.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        result = run_probe()
    here = Path(__file__).resolve()
    sources = (here, here.with_name('ratio_fusion_once.py'), RATIO_PROTOTYPE / 'ratio_fusion.py')
    result['sha256'] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in sources}
    data = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    if args.output is not None:
        args.output.write_text(data, encoding='utf-8')
    else:
        print(data, end='')


if __name__ == '__main__':
    main()
