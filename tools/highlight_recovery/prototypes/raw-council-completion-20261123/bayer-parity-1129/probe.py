"""CPU no-edit full-active Bayer parity probe. Run CASE=1299 or roof.

pixi run python /private/tmp/shadewave_bayer_parity_1129.py 1299 OUTPUT.json
Run from the ShadeWave workspace.
"""
from pathlib import Path
import json
import sys
import numpy as np
import libraw_enhanced as lre

ROOT = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path[:0] = [str(ROOT), str(ROOT/'red-independent-1129')]
import shadewave_red_first as red
import shadewave_red_independent_1129 as independent
import shadewave_green_fullframe_confined as stage
from shadewave_bridge_native_dn_1124 import demosaic
from cores import decode_profile as dp


def stats(a, b, border=16):
    counts = {'components': 0, 'pixels': 0, 'interior_pixels': 0, 'border_pixels': 0}
    # Quantile sample is deterministic, bounded, and covers the full frame.
    sample = []
    maximum = 0.0
    for y in range(0, a.shape[0], 128):
        aa, bb = a[y:y+128], b[y:y+128]
        changed = aa.view(np.uint32) != bb.view(np.uint32)
        pixels = changed.any(axis=-1)
        counts['components'] += int(changed.sum())
        counts['pixels'] += int(pixels.sum())
        for i in range(len(pixels)):
            row = pixels[i]
            if border <= y+i < a.shape[0]-border:
                counts['interior_pixels'] += int(row[border:-border].sum())
        delta = np.abs(aa-bb)
        maximum = max(maximum, float(delta.max()))
        sample.append(delta[::8, ::8].ravel())
    counts['border_pixels'] = counts['pixels']-counts['interior_pixels']
    counts['max_abs'] = maximum
    counts['abs_quantiles_sample_stride8'] = np.quantile(np.concatenate(sample), [0.5, .9, .99, .999, 1]).tolist()
    return counts


def main(case, output):
    path = red.path if case == '1299' else independent.header if case == 'roof' else None
    if path is None:
        raise ValueError('CASE must be 1299 or roof')
    base, info, _ = stage.native(path, 0)
    h, w = base.shape[:2]
    metadata = lre.read_sensor_metadata(str(path))
    sensor = metadata['sensor']
    geo = metadata['geometry']
    bits = int(sensor.get('raw_bits_per_sample', 0))
    denominator = float((1 << bits)-1 if bits > 0 else sensor['maximum'] if sensor['maximum'] > 0 else 16383)
    dn, cfa, _, _, _ = stage.sensor(path)
    top, left = geo['top_margin'], geo['left_margin']
    active = np.s_[top:top+h, left:left+w]
    cf = cfa[active]
    assert not info['spatial_black_levels']
    orig = dn[active].astype(np.float32)-np.asarray(info['black_levels'][:3], np.float32)[cf]
    del dn, cfa
    opts = dp.postprocess_kwargs(dp.get_profile(dp.PV1), lre)
    opts.update(output_color=lre.ColorSpace.Raw, highlight_mode=0, defringe=False,
                defringe_green=False, axial_ca_correction=False, lateral_ca_correction=False,
                use_gpu_acceleration=False, preprocess=True, no_auto_scale=True,
                use_camera_wb=False, output_bps=32)
    with lre.imread(str(path)) as raw:
        sparse = raw.postprocess(**opts)
    assert sparse.shape == (h, w, 3) and sparse.dtype == np.float32
    # Each sparse pixel has at most one populated channel; channel zero can
    # legitimately equal zero. Gather its declared CFA channel explicitly.
    selected = np.take_along_axis(sparse, cf[..., None], axis=-1)[..., 0]
    assert np.count_nonzero(sparse) == np.count_nonzero(selected)
    rounded = np.rint(selected * np.float32(denominator)).astype(np.float32)
    grid_error = float(np.max(np.abs(selected - rounded / np.float32(denominator))))
    # Exact forward float32 division validates recovered integer representation.
    grid_mismatches = int(np.count_nonzero(selected.view(np.uint32) != (rounded / np.float32(denominator)).view(np.uint32)))
    rawpat = np.asarray(geo['raw_origin_pattern'])
    phases = {}
    for py in range(2):
        for px in range(2):
            sl = np.s_[py::2, px::2]
            delta = rounded[sl]-orig[sl]
            phases[f'{py},{px}'] = {'raw_color_code': int(rawpat[(top+py)%rawpat.shape[0], (left+px)%rawpat.shape[1]]),
                'rgb_channel': int(cf[py,px]), 'changed': int(np.count_nonzero(delta)),
                'min_delta': float(delta.min()), 'max_delta': float(delta.max())}
    # Differences in R/B help distinguish integer clamping from G2 matching.
    # Replay is allowed only when every sparse value lies on the float32 DN grid.
    rb_mismatches = sum(v['changed'] for v in phases.values() if v['rgb_channel'] in (0, 2))
    report = {'case': case, 'path': str(path), 'shape': [h, w], 'raw_bits_per_sample': bits,
              'denominator': denominator, 'grid_max_abs': grid_error,
              'grid_bit_mismatches': grid_mismatches, 'red_blue_dn_mismatches': rb_mismatches,
              'preprocess_vs_original_phases': phases, 'white_balance': info['white_balance'],
              'normalization_maximum': info['normalization_maximum']}
    def save():
        output.write_text(json.dumps(report, indent=2, default=lambda x: x.tolist(), allow_nan=False)+'\n')

    if grid_mismatches:
        save()
        raise RuntimeError('Sparse DN grid not verified; bridge replay refused')
    del sparse, selected
    wb = np.asarray(info['white_balance'], np.float32)
    assert wb.shape == (4,)
    normalizer = float(info['normalization_maximum'])
    bridge_original = demosaic(orig, path, wb, normalizer)
    report['original_bridge_vs_baseline'] = stats(base, bridge_original)
    del bridge_original, orig
    bridge_preprocessed = demosaic(rounded, path, wb, normalizer)
    report['preprocessed_bridge_vs_baseline'] = stats(base, bridge_preprocessed)
    save()


if __name__ == '__main__':
    main(sys.argv[1], Path(sys.argv[2]))
