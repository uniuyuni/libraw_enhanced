"""Audit bounded CPU RAW-site evidence through the existing colour/Y consumer."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = _paths.SHADEWAVE
sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]
import libraw_enhanced as lre
from cores import sensor_evidence
from evaluate_highlight_recovery import camera_to_srgb
from export_sensor_confidence_maps import combine_candidates, K70, XT5, SKY, SUN, XMETA
from highlight_evidence_consumer import estimate_from_observation
from highlight_luminance_colour import estimate_colour
from highlight_raw_luminance import reconstruct_luminance

PREVIOUS = ROOT / 'tests/results/sensor-confidence-maps-v2'
OUT = ROOT / 'tests/results/sensor-map-pipeline'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def run(name, path, region, old_valid, old_cfa, old_mosaic, maximum, coeff):
    data = lre.read_sensor_observation(str(path), region=tuple(map(int, region)))
    maps = lre.build_sensor_maps(data['raw_dn'], data['metadata'], data['raw_origin'])
    measured = np.asarray(maps['measured'], bool)
    combined = combine_candidates(np.asarray(maps['reported_saturation_candidate'], bool),
                                  ~old_valid, measured & np.isfinite(maps['white_level']), measured)
    args = dict(slot_to_rgb=(0, 1, 2, 1), response_gain=np.ones(4), response_state='relative',
                response_source='assumed equal G1 and G2; no calibration',
                response_domain='black-subtracted normalized pre-WB RAW',
                model_domain='black-subtracted normalized pre-WB RAW')
    strict = sensor_evidence.observation_from_sensor_maps(maps, maximum, censor_evidence=combined,
                                                          use_relative_candidates=False, slot_count=4)
    relative = sensor_evidence.observation_from_sensor_maps(maps, maximum, censor_evidence=combined,
                                                            use_relative_candidates=True, slot_count=4)
    so, ro = strict['observation'], relative['observation']
    strict_result = estimate_from_observation(so, coeff, **args)
    result = estimate_from_observation(ro, coeff, **args)
    if so.valid.any() or strict_result.colour.support.any() or strict_result.ratio_y.support.any() or strict_result.colour.anchors.any():
        raise AssertionError('strict policy unexpectedly reported support')
    if not np.array_equal(ro.valid, old_valid):
        raise AssertionError('relative candidate validity differs from cache')
    if not np.array_equal(np.array([0, 1, 2, 1], dtype=np.uint8)[ro.cfa], old_cfa):
        raise AssertionError('CFA phase differs from cache')
    if not np.allclose(ro.mosaic, old_mosaic, rtol=0, atol=1e-6):
        raise AssertionError('normalized RAW differs from cache')
    # Direct comparison uses the identical normalized sensor samples and old mask.
    q, anchors, distance, _, info = estimate_colour(ro.mosaic, old_cfa, old_valid, coeff)
    if not info['available']:
        raise AssertionError('direct colour estimate unavailable')
    y, support, diag = reconstruct_luminance(ro.mosaic, old_cfa, old_valid, q, coeff)
    eq = lambda a, b: bool(np.array_equal(a, b, equal_nan=True))
    checks = {'q': eq(q, result.q), 'anchors': eq(anchors, result.colour.anchors),
              'anchor_distance': eq(distance, result.colour.anchor_distance),
              'luminance': eq(y, result.luminance), 'support': eq(support, result.ratio_y.support),
              'variance_factor': eq(diag['intercept_variance_factor'], result.ratio_y.variance_factor)}
    if not all(checks.values()):
        raise AssertionError(f'direct estimator mismatch: {checks}')
    if any(o.variance is not None or o.variance_state != 'unknown' for o in (so, ro)) or result.ratio_y.conditional_variance is not None:
        raise AssertionError('unknown variance was promoted')
    return {'raw_origin': list(map(int, data['raw_origin'])), 'shape': list(ro.mosaic.shape),
            'strict_valid_count': int(so.valid.sum()), 'strict_colour_support': int(strict_result.colour.support.sum()),
            'strict_y_support': int(strict_result.ratio_y.support.sum()), 'strict_anchor_count': int(strict_result.colour.anchors.sum()), 'relative_valid_count': int(ro.valid.sum()),
            'old_valid_exact': True, 'cfa_exact': True,
            'candidate_classification_unknown_count': int((~combined['censor_known']).sum()),
            'comparison_input': 'both direct and consumer use identical new float64 normalized RAW with old cache valid mask; this does not compare saved Y', 'normalized_cache_max_abs_diff': float(np.max(np.abs(ro.mosaic-old_mosaic))),
            'direct_exact': checks, 'unknown_variance_preserved': True,
            'strict_provenance': strict['provenance'], 'relative_provenance': relative['provenance'],
            'consumer_provenance': result.provenance}


def main():
    paths = [K70, XT5, SKY, SUN, XMETA, PREVIOUS/'results.json', PREVIOUS/'k70.npz', PREVIOUS/'xt5.npz',
             Path(__file__), ROOT/'cores/sensor_evidence.py', ROOT/'scripts/highlight_evidence_consumer.py',
             ROOT/'scripts/highlight_evidence.py', ROOT/'scripts/highlight_luminance_colour.py',
             ROOT/'scripts/highlight_raw_luminance.py', Path(lre._core.__file__),
             ROOT/'external/libraw_enhanced/libraw_enhanced/sensor_maps.py']
    before = {str(p): sha(p) for p in paths}
    with np.load(SKY) as z:
        sl = np.s_[:128, :128]; origin = z['origin'] + z['alignment']; region = (*origin, 128, 128)
        cfa = z['cfa'][sl].copy(); valid = ~z['clipped'][sl].copy(); maximum = float(z['maximum'])
        mosaic = (z['mosaic'][sl].astype(float) - z['black_levels'][cfa]) / maximum
        coeff = (np.array([.2126, .7152, .0722]) @ camera_to_srgb(z['matrix'])) * z['wb']
        k = run('k70', K70, region, valid, cfa, mosaic, maximum, coeff)
    crop = json.loads((PREVIOUS/'results.json').read_text())['cases']['xt5']['sun_detail_crop']
    top, left = crop['roi_offset']; h, w = crop['shape']; sl = np.s_[top:top+h, left:left+w]
    with np.load(SUN) as z:
        box = z['box']; g = json.loads(XMETA.read_text())['native']['geometry']
        region = (box[0]+g['top_margin']+top, box[1]+g['left_margin']+left, h, w)
        x = run('xt5', XT5, region, z['valid'][sl].copy(), z['cfa'][sl].copy(), z['mosaic'][sl].copy(),
                float(z['maximum']), z['coeff'].copy())
    if before != {str(p): sha(p) for p in paths}:
        raise RuntimeError('source changed during audit')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'results.json').write_text(json.dumps({'source_sha256': before, 'source_hashes_unchanged': True,
        'library_version': lre.__version__, 'cases': {'k70': k, 'xt5': x}}, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
