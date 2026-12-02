"""Compare four-slot evidence consumer with the direct K-70 cache path on CPU."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = _paths.SHADEWAVE
sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]
sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]
from cores.sensor_evidence import cfa_crop_pattern, to_highlight_observation
from evaluate_highlight_recovery import camera_to_srgb
from highlight_evidence_consumer import estimate_from_observation
from highlight_luminance_colour import estimate_colour
from highlight_raw_luminance import reconstruct_luminance

CACHE = ROOT / 'tests/results/highlight_recovery_v3/cache/sky.npz'
META = ROOT / 'tests/results/sensor-evidence/bayer-metadata.json'
OUT = ROOT / 'tests/results/evidence-consumer-v2'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    sources = [CACHE, META, Path(__file__), ROOT / 'cores/sensor_evidence.py',
               ROOT / 'scripts/highlight_evidence.py', ROOT / 'scripts/highlight_evidence_consumer.py',
               ROOT / 'scripts/highlight_luminance_colour.py', ROOT / 'scripts/highlight_raw_luminance.py',
               ROOT / 'scripts/evaluate_highlight_recovery.py']
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in sources}
    geometry = json.loads(META.read_text())['native']['geometry']
    with np.load(CACHE) as z:
        raw, cfa3, clipped = (z[k][:128, :128].copy() for k in ('mosaic', 'cfa', 'clipped'))
        origin, alignment = z['origin'].tolist(), z['alignment'].tolist()
        black, maximum, wb, matrix = (z[k].copy() for k in ('black_levels', 'maximum', 'wb', 'matrix'))
    if alignment != [geometry['top_margin'], geometry['left_margin']]:
        raise ValueError('cache alignment disagrees with native geometry')
    cfa4 = cfa_crop_pattern(np.asarray(geometry['active_origin_pattern'], dtype=np.uint8), *origin, 128, 128)
    mapping = np.array([0, 1, 2, 1], dtype=np.uint8)
    if not np.array_equal(mapping[cfa4], cfa3):
        raise ValueError('CFA phase disagrees with cached three-colour CFA')
    if matrix.shape != (3, 4) or black.shape != (3,) or wb.shape != (3,):
        raise ValueError('unexpected cached colour metadata shape')
    if not np.all(black == 64) or float(maximum) <= 0:
        raise ValueError('unexpected cache normalization')
    black4 = black[mapping]
    mosaic = (raw.astype(float) - black4[cfa4]) / float(maximum)
    valid = ~clipped
    obs = to_highlight_observation(mosaic, cfa4, valid, valid.astype(np.float32), slot_count=4)
    coeff = (np.array([.2126, .7152, .0722]) @ camera_to_srgb(matrix)) * wb
    q, anchors, distance, _, info = estimate_colour(mosaic, cfa3, valid, coeff)
    if not info['available']:
        raise ValueError('direct colour estimate unavailable')
    y, support, diag = reconstruct_luminance(mosaic, cfa3, valid, q, coeff)
    result = estimate_from_observation(obs, coeff, slot_to_rgb=(0, 1, 2, 1),
        response_gain=np.ones(4), response_state='relative',
        response_source='explicit equal G1/G2 response assumption; not calibration',
        response_domain='black-subtracted normalized pre-WB cache',
        model_domain='black-subtracted normalized pre-WB cache')
    equal = lambda a, b: bool(np.array_equal(a, b, equal_nan=True))
    comparisons = {'q': equal(q, result.q), 'anchors': equal(anchors, result.colour.anchors),
                   'anchor_distance': equal(distance, result.colour.anchor_distance),
                   'luminance': equal(y, result.luminance), 'support': equal(support, result.ratio_y.support),
                   'variance_factor': equal(diag['intercept_variance_factor'], result.ratio_y.variance_factor)}
    if not all(comparisons.values()):
        raise AssertionError(f'consumer mismatch: {comparisons}')
    unknown = obs.variance is None and obs.variance_state == 'unknown' and result.ratio_y.conditional_variance is None and result.ratio_y.calibration_state == 'unknown'
    if not unknown:
        raise AssertionError('unknown variance was promoted')
    if hashes != {str(p.relative_to(ROOT)): sha(p) for p in sources}:
        raise RuntimeError('input or code changed during audit')
    record = {'source': 'K-70 cached CFA; no RAW decode or GPU', 'sha256': hashes,
              'source_hashes_unchanged': True, 'origin_active': origin, 'alignment_raw': alignment,
              'shape': [128, 128], 'cfa_phase_matches_cache': True,
              'slot_counts': [int((cfa4 == i).sum()) for i in range(4)],
              'normalization': {'black_levels3': black.tolist(), 'black_levels4': black4.tolist(),
                  'maximum': float(maximum), 'meaning': 'cache black values all 64; mapped by slot; uncalibrated'},
              'matrix_shape': list(matrix.shape), 'y_coeff': coeff.tolist(),
              'y_coeff_source': '(sRGB Y coefficients @ camera_to_srgb(cache matrix)) * cache WB; existing diagnostic formula',
              'response_assumption': result.provenance, 'exact_equal': comparisons,
              'unknown_variance_preserved': unknown, 'valid_count': int(valid.sum()),
              'colour_anchor_count': int(anchors.sum()), 'luminance_support_count': int(support.sum())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'results.json').write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
