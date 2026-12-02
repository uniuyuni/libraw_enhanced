"""Locate reversal between measured CFA fidelity and known RGB fidelity."""
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter

P = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path[:0] = [str(P/'sun-outer-arc-1129'), str(P)]
import shadewave_sun_anchor_split as split
from appearance_local_curvature import scene
from appearance_second_sun import RAW


def masked_error(pred, truth, mask):
    return {key: float(abs(image[mask]-truth[mask]).mean()) if mask.any() else None
            for key, image in pred.items() if key != 'masked_native'}


def support_count(d, valid):
    cfa = d['cfa']
    dist = np.stack([distance_transform_edt(~(valid & (cfa==k))) for k in range(3)])
    return (dist<=3.).sum(0)


def support_rule_scores(d, valid, pred, truth, area):
    counts = support_count(d, valid)[area]
    error = abs(pred['harmonic'][area]-truth[area]).mean(-1)
    gain = error - abs(pred['outer'][area]-truth[area]).mean(-1)
    by_support = np.bincount(counts, weights=gain, minlength=4)/counts.size
    return {'harmonic_mae': float(error.mean()),
            'gains_by_support_count': by_support.tolist(),
            'counts': np.bincount(counts, minlength=4).tolist()}


def solar_scores():
    d, path = split.replay.read_case('sun')
    decoder = split.replay.decoder(d, path)
    dn = np.rint(d['mosaic']*d['maximum']).astype(np.float32)
    valid = d['valid']
    known = d['roi'] & ~binary_dilation(~valid, iterations=4)
    pred_original, *_ = split.separate(d, dn, valid, decoder, d['maximum'])
    white = int(np.floor(np.quantile(dn[known], .97)))
    hold = valid & (dn > white)
    clipped = dn.copy()
    clipped[hold] = white
    pred_held, *_ = split.separate(d, clipped, valid & ~hold, decoder, white)
    area = known & binary_dilation(hold & known, iterations=2)
    return {
        'approved': support_rule_scores(d, valid, pred_original, d['target'], d['target_area']),
        'holdout': support_rule_scores(d, valid & ~hold, pred_held, decoder(dn), area),
    }


def enumerate_rules(stats):
    # For any one rule, each support count selects the same method for all scenes.
    rules = []
    for bits in product((0,1), repeat=4):
        rule = {'outer_preferred_support_counts': [i for i,v in enumerate(bits) if v],
                'rgb_mae': {k: float(v['harmonic_mae']-np.dot(bits,v['gains_by_support_count']))
                            for k,v in stats.items()}}
        rules.append(rule)
    return rules


def analyse(d, pred, editable, use, fraction, truth, area, line):
    cfa, valid = d['cfa'], d['valid']
    coef = d['y_coeff']
    # This edge comes from known synthetic reflectance, for scoring only.
    ratio = truth[..., 2]/truth[..., 1]
    high = ratio > np.median(np.unique(np.round(ratio, 8)))
    # Synthetic colour changes abruptly across the two reflectances.
    boundary_dist = np.where(high, distance_transform_edt(high),
                             distance_transform_edt(~high))
    supported = support_count(d, valid)
    site_support = {f'{n}_colours_within_3px': supported==n for n in range(4)}
    comparison = use & editable
    domains = {'scored': area & comparison, 'all_applied': comparison,
               'truth_all_channels_above_white': comparison & (truth.min(-1)>=1.)}
    labels = {'near_colour_boundary': boundary_dist<=6.,
              'away_colour_boundary': boundary_dist>6.,
              'thin_line': line, 'valid_site': valid, 'invalid_site': ~valid,
              **site_support}
    inner = np.zeros(valid.shape)
    inner[editable] = fraction
    y_error = {k: (pred[k]-truth) @ coef for k in ('harmonic','outer')}
    detail = {k: y-gaussian_filter(y,1.5) for k,y in y_error.items()}
    rgb_gain = (abs(pred['harmonic']-truth)-abs(pred['outer']-truth)).mean(-1)
    cfa_gain = np.take_along_axis(abs(pred['harmonic']-truth)-abs(pred['outer']-truth),
                                  cfa[..., None], -1)[..., 0]

    def summary(mask, normalization):
        measured = mask & valid
        return {
            'n': int(mask.sum()), 'inner_median': float(np.median(inner[mask])) if mask.any() else None,
            'rgb': masked_error(pred, truth, mask),
            'gains_total': float(rgb_gain[mask].sum()),
            'gains_per_evaluation_pixel': float(rgb_gain[mask].sum()/normalization),
            'detail_y': {k: float(abs(y[mask]).mean()) if mask.any() else None
                         for k, y in detail.items()},
            'measured_cfa_improvement': float(cfa_gain[measured].mean()) if measured.any() else None,
        }

    out = {}
    for key, domain in domains.items():
        n = max(int(domain.sum()), 1)
        sub = {k: summary(domain & v,n) for k,v in labels.items()}
        sub['all'] = summary(domain,n)
        for a in ('near_colour_boundary','away_colour_boundary'):
            for b in site_support:
                k = f'{a}/{b}'
                sub[k] = summary(domain & labels[a] & site_support[b],n)
        assert np.isclose(sum(sub[k]['gains_total'] for k in site_support),sub['all']['gains_total'])
        out[key] = sub
    return out


def run(sensor, phase):
    d, _, truth, area, line = scene(sensor, phase, 'reflection')
    path = RAW['_DSF4124' if sensor == 'xtrans' else 'IMGP1858']
    d['maximum'] = 16383.
    dn = np.rint(d['mosaic']*d['maximum']).astype(np.float32)
    decode = split.replay.decoder(d, path)
    pred,use,editable,fraction,*_ = split.separate(d,dn,d['valid'],decode,d['maximum'])
    return {'regions': analyse(d,pred,editable,use,fraction,truth,area,line),
            'support_rule_scores': support_rule_scores(d,d['valid'],pred,truth,area)}


if __name__ == '__main__':
    report = {f'{s}_{p}': run(s,p) for s in ('bayer','xtrans') for p in (0,1)}
    solar = solar_scores()
    stats = {**solar, **{k:v['support_rule_scores'] for k,v in report.items()}}
    rules = enumerate_rules(stats)
    Path(sys.argv[1]).write_text(json.dumps({
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'split_sha256': hashlib.sha256(Path(split.__file__).read_bytes()).hexdigest(),
        'cases': report,
        'solar_support_scores': solar,
        'shared_support_rules': rules,
    }, indent=2, allow_nan=False)+'\n')
