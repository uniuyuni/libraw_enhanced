"""Validate candidate selection by agreement on retained blue CFA sites."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label, maximum_filter

P = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path[:0] = [str(P/'sun-outer-arc-1129'), str(P)]
import shadewave_sun_anchor_split as split
from appearance_local_curvature import scene
from appearance_second_sun import saved_input, RAW, R


def block_vote(gain, yy, xx, shift):
    blocks = np.column_stack(((yy+shift)//12, (xx+shift)//12))
    _, inverse = np.unique(blocks, axis=0, return_inverse=True)
    counts = np.bincount(inverse)
    means = np.bincount(inverse, weights=gain)[counts>=4]/counts[counts>=4]
    return {'n': means.size, 'favour_outer': int((means>1e-7).sum()),
            'favour_both': int((means < -1e-7).sum()),
            'median_gain': float(np.median(means)) if means.size else None}


def evaluate(d, dn, valid, decode, white, reference, area, line=None):
    pred, use, editable, fraction, both, *_ = split.separate(d, dn, valid, decode, white)
    mixed = editable.copy()
    mixed[editable] = both
    mixed &= use
    observed = dn.astype(float)/d['maximum']*d['wb'][d['cfa']]
    loss = {key: abs(pred[key][..., 2]-observed) for key in ('harmonic', 'outer')}
    region, _ = label(maximum_filter(~valid, size=7), structure=np.ones((3,3), bool))
    pred['blue_pooled'] = pred['harmonic'].copy()
    pred['blue_blocks'] = pred['harmonic'].copy()
    stats = []
    for component in np.unique(region[mixed]):
        changed = mixed & (region==component)
        witness = changed & valid & (d['cfa']==2)
        gain = (loss['harmonic']-loss['outer'])[witness]
        mean_gain = float(gain.mean()) if gain.size else None
        yy, xx = np.nonzero(witness)
        votes = [block_vote(gain, yy, xx, shift) for shift in (0, 6)]
        pooled = gain.size > 0 and mean_gain > 1e-7
        majority = all(v['n'] >= 3 and v['favour_outer']*2 > v['n'] for v in votes)
        for key, switch in (('blue_pooled', pooled), ('blue_blocks', majority)):
            if switch:
                pred[key][changed] = pred['outer'][changed]
        stats.append({'pixels': int(changed.sum()), 'blue_sites': int(gain.size),
                      'pooled_gain': mean_gain, 'votes': votes,
                      'pooled_switch': bool(pooled), 'block_switch': bool(majority),
                      'where_inner': float(np.median(fraction[changed[editable]]))})
    for key in ('blue_pooled', 'blue_blocks'):
        assert np.array_equal(pred[key][~mixed].view(np.uint64),
                              pred['harmonic'][~mixed].view(np.uint64))
    result = {'components': stats}
    if reference is not None:
        boundary = split.replay.distance(valid, d['cfa'])<=2.
        result['scores'] = {}
        for key in ('clip', 'fusion', 'harmonic', 'outer', 'blue_pooled', 'blue_blocks'):
            im = pred[key]
            row = split.replay.seam_metrics(im, reference, d['y_coeff'], area, boundary)
            if line is not None:
                row['line_y_mae'] = float(abs((im-reference) @ d['y_coeff'])[line].mean())
            result['scores'][key] = row
    return result


def original_sun():
    d, path = split.replay.read_case('sun')
    decode = split.replay.decoder(d, path)
    dn = np.rint(d['mosaic']*d['maximum']).astype(np.float32)
    valid = d['valid']
    known = d['roi'] & ~binary_dilation(~valid, iterations=4)
    white = int(np.floor(np.quantile(dn[known], .97)))
    hold = valid & (dn > white)
    m = dn.copy()
    m[hold] = white
    area = known & binary_dilation(hold & known, iterations=2)
    return {'original': evaluate(d, dn, valid, decode, d['maximum'], d['target'],
                                 d['target_area']),
            'holdout': evaluate(d, m, valid & ~hold, decode, white, decode(dn), area)}


def second_sun():
    d, box = saved_input()
    source = R/'tests/results/highlight_recovery_v4/source/DSF5366'
    d['maximum'] = float(np.load(source/'maximum.npy'))
    path = RAW['_DSF5366']
    decode = split.replay.decoder(d, path)
    dn = np.rint(d['mosaic']*d['maximum']).astype(np.float32)
    valid = d['valid']
    distance = distance_transform_edt(valid)
    known = (distance > 4.) & (distance <= 24.)
    white = int(np.floor(np.quantile(dn[known], .97)))
    hold = valid & (dn > white)
    censored = dn.copy()
    censored[hold] = white
    area = known & binary_dilation(hold & known, iterations=2)
    original = evaluate(d, dn, valid, decode, d['maximum'], None, None)
    held = evaluate(d, censored, valid & ~hold, decode, white, decode(dn), area)
    return {'box': box, 'artificial_white_dn': white, 'scored_pixels': int(area.sum()),
            'original': original, 'holdout': held}


def reflect(sensor, phase):
    d, _, truth, area, line = scene(sensor, phase, 'reflection')
    path = RAW['_DSF4124' if sensor == 'xtrans' else 'IMGP1858']
    d['maximum'] = 16383.
    dn = np.rint(d['mosaic']*d['maximum']).astype(np.float32)
    decode = split.replay.decoder(d, path)
    return evaluate(d, dn, d['valid'], decode, d['maximum'], truth, area, line)


def main():
    result = {'_DSF3426': original_sun()}
    for sensor in ('xtrans', 'bayer'):
        for phase in (0, 1):
            result[f'reflection_{sensor}_{phase}'] = reflect(sensor, phase)
    print('Starting independent solar RAW', flush=True)
    result['_DSF5366'] = second_sun()
    Path(sys.argv[1]).write_text(json.dumps({
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'split_sha256': hashlib.sha256(Path(split.__file__).read_bytes()).hexdigest(),
        'cases': result,
    }, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
