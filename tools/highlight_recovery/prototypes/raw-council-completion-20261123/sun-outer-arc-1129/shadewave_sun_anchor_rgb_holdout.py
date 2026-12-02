"""Use artificially censored RAW blocks to score harmonic candidates."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt

P = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path[:0] = [str(P/'sun-outer-arc-1129'), str(P)]
import shadewave_sun_anchor_split as split
from appearance_local_curvature import scene
from appearance_second_sun import RAW


def evaluate(d, dn, valid, decode, white, reference, area, line=None, *, fixed_geometry):
    pred, use, *_ = split.separate(d, dn, valid, decode, white)
    cfa = d['cfa']
    yy, xx = np.indices(valid.shape)
    scores = []
    # Fixed spatial checkerboard. For each fold, all selected bright sites
    # above the known artificial ceiling are replaced before any RAW decode.
    near = binary_dilation(~valid, iterations=6) & valid
    ceiling = np.floor(.80*white)
    possible = near & (dn > ceiling)
    for shift in (0, 3):
        tile = ((yy+shift)//6, (xx+shift)//6)
        for parity in (0, 1):
            hidden = possible & ((tile[0]+tile[1]) % 2 == parity)
            clipped = dn.copy()
            state = valid & ~hidden
            if fixed_geometry:
                for channel in range(3):
                    target = hidden & (cfa == channel)
                    donors = state & (cfa == channel)
                    assert donors.any()
                    closest = distance_transform_edt(~donors, return_distances=False,
                                                     return_indices=True)
                    source = tuple(closest[:, target])
                    assert donors[source].all()
                    clipped[target] = dn[source]
                state = valid
            else:
                clipped[hidden] = ceiling
            assert np.array_equal(clipped[~hidden], dn[~hidden])
            fresh, fresh_use, *_ = split.separate(d, clipped, state, decode, white)
            eligible = hidden & use & fresh_use
            truth = dn.astype(float)/d['maximum']*d['wb'][cfa]
            delta = {}
            for key in ('harmonic', 'outer'):
                own = np.take_along_axis(fresh[key], cfa[..., None], -1)[..., 0]
                delta[key] = abs(own-truth)
            gain = delta['harmonic']-delta['outer']
            channels = [gain[eligible & (cfa==k)] for k in range(3)]
            block_gains = []
            cells = np.column_stack((tile[0][eligible], tile[1][eligible]))
            _, block = np.unique(cells, axis=0, return_inverse=True)
            colours = cfa[eligible]
            gains = gain[eligible]
            for i in np.unique(block):
                sels = [(block==i) & (colours==k) for k in range(3)]
                if all(a.any() for a in sels):
                    block_gains.append(float(np.mean([gains[a].mean() for a in sels])))
            count = [len(group) for group in channels]
            means = [float(group.mean()) if group.size else None for group in channels]
            scores.append({
                'shift': shift, 'parity': parity, 'censored': int(hidden.sum()),
                'eligible_per_colour': count, 'gain_by_colour': means,
                'equal_colour_gain': float(np.mean(means)) if min(count)>=4 else None,
                'blocks_with_all_colours': len(block_gains),
                'blocks_outer_wins': sum(value>1e-7 for value in block_gains),
            })
    pooled = all(row['equal_colour_gain'] is not None and row['equal_colour_gain']>1e-7
                 for row in scores)
    block = all(row['blocks_with_all_colours']>=3 and
                row['blocks_outer_wins']*2>row['blocks_with_all_colours'] for row in scores)
    pred['rgb_pooled'] = pred['outer'] if pooled else pred['harmonic']
    pred['rgb_blocks'] = pred['outer'] if block else pred['harmonic']
    boundary = split.replay.distance(valid, cfa)<=2.
    report = {}
    for key in ('clip', 'fusion', 'harmonic', 'outer', 'rgb_pooled', 'rgb_blocks'):
        img = pred[key]
        row = split.replay.seam_metrics(img, reference, d['y_coeff'], area, boundary)
        if line is not None:
            row['line_y_mae'] = float(abs((img-reference) @ d['y_coeff'])[line].mean())
        report[key] = row
    return {'folds':scores, 'pooled_switch':pooled, 'block_switch':block, 'scores':report}


def original_sun(fixed_geometry):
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
                                 d['target_area'], fixed_geometry=fixed_geometry),
            'holdout': evaluate(d, m, valid & ~hold, decode, white, decode(dn), area,
                                fixed_geometry=fixed_geometry)}


def reflect(sensor, phase, fixed_geometry):
    d, _, truth, area, line = scene(sensor, phase, 'reflection')
    path = RAW['_DSF4124' if sensor == 'xtrans' else 'IMGP1858']
    d['maximum'] = 16383.
    dn = np.rint(d['mosaic']*d['maximum']).astype(np.float32)
    decode = split.replay.decoder(d, path)
    return evaluate(d, dn, d['valid'], decode, d['maximum'], truth, area, line,
                    fixed_geometry=fixed_geometry)


def main():
    target = split.replay.WORKTREE/'tests/results/local-highlight-fill-v2/linear.npz'
    assert hashlib.sha256(target.read_bytes()).hexdigest() == 'f0eb010bd462001f9b6d669ed4c94aa74782b66a89c452f26d211b40df98387a'
    result = {}
    for fixed_geometry in (False, True):
        cases = {'sun': original_sun(fixed_geometry)}
        for sensor in ('xtrans', 'bayer'):
            for phase in (0, 1):
                cases[f'reflection_{sensor}_{phase}'] = reflect(sensor, phase, fixed_geometry)
        result['fixed_geometry' if fixed_geometry else 'block_clipping'] = cases
    Path(sys.argv[1]).write_text(json.dumps({
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'split_sha256': hashlib.sha256(Path(split.__file__).read_bytes()).hexdigest(),
        'cases': result,
    }, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
