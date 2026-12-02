"""Separate fixed inner/outer Dirichlet contributions in the existing fill."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_dilation

PROTOTYPE = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path[:0] = [str(PROTOTYPE/'sun-outer-arc-1129'), str(PROTOTYPE)]
import shadewave_sun_trend_fill as replay


def rgb_from_fields(values, coef):
    ratios = np.column_stack((np.exp(values[:, 0]), np.ones(len(values)),
                              np.exp(values[:, 1])))
    return ratios * (np.exp(values[:, 2])/(ratios @ coef))[:, None]


def separate(d, dn, valid, decode, white):
    pred, use = replay.candidates(d, dn, valid, decode, white)
    core = replay.derive_preserve_mask(valid, d['cfa'])
    weight = replay.headroom_weight(dn/d['maximum'], d['cfa'], ~valid,
                                    np.full(3, white/d['maximum']))
    base = pred['masked_native'].astype(float)
    ycoef = d['y_coeff']
    _, proposal, maps, _ = replay.implement_local_fill(base, pred['clip'], valid, d['cfa'],
                                                       ycoef, preserve_mask=core)
    editable = maps['affected']
    inner, outer = maps['display_held_boundary'], maps['outer_boundary']
    assert not (inner & outer).any() and not (editable & (inner | outer)).any()
    total = np.zeros(base.shape)
    for mask in (inner, outer):
        color = base[mask]
        total[mask] = np.column_stack((np.log(color[:, 0])-np.log(color[:, 1]),
                                       np.log(color[:, 2])-np.log(color[:, 1]),
                                       np.log(color @ ycoef)))
    anchors = np.zeros(editable.shape+(7,))
    anchors[inner, :3] = total[inner]
    anchors[outer, 3:6] = total[outer]
    anchors[inner, 6] = 1.
    values, _, result = replay.extend_fields(anchors, ~editable)
    assert result['available']
    values = values[editable]
    prior = values[:, :3]+values[:, 3:6]
    fraction = np.clip(values[:, 6], 0., 1.)
    assert np.allclose(rgb_from_fields(prior, ycoef), proposal[editable], atol=1e-10, rtol=0)
    both = (fraction > 1e-9) & (fraction < 1.-1e-9)
    inner_values, outer_values = prior.copy(), prior.copy()
    inner_values[both] = values[both, :3]/fraction[both, None]
    outer_values[both] = values[both, 3:6]/(1.-fraction[both, None])
    assert np.allclose(prior, fraction[:, None]*inner_values +
                       (1.-fraction[:, None])*outer_values, atol=1e-9, rtol=0)
    for key, fields in {
        'inner': inner_values, 'outer': outer_values,
        'outer_colour': np.column_stack((outer_values[:, :2], prior[:, 2])),
        'outer_luminance': np.column_stack((prior[:, :2], outer_values[:, 2])),
    }.items():
        candidate = proposal.copy()
        candidate[editable] = rgb_from_fields(fields, ycoef)
        out = replay.blend(candidate, pred['harmonic'].copy(), pred, use, weight)
        assert np.array_equal(out[~use].view(np.uint64), pred['harmonic'][~use].view(np.uint64))
        pred[key] = out
    return pred, use, editable, fraction, both, inner_values, outer_values, weight


def bound(d, pred, use, editable, weight, inner, outer, reference, scoring):
    """Optimistic RGB interval from independent per-pixel log field choices."""
    extremes = np.stack([np.minimum(inner, outer), np.maximum(inner, outer)])
    corners = np.stack([rgb_from_fields(extremes[[r, b, y], :, [0, 1, 2]].T,
                                        d['y_coeff'])
                        for r in (0, 1) for b in (0, 1) for y in (0, 1)])
    # Each unfloored RGB component is separately monotone in each log field.
    # Floor multiplies the R/G and B/G endpoint ratios by the observed G floor.
    limits = (corners.min(0), corners.max(0))
    lower_ratio = np.column_stack((np.exp(extremes[0, :, 0]), np.ones(len(inner)),
                                   np.exp(extremes[0, :, 1])))
    upper_ratio = np.column_stack((np.exp(extremes[1, :, 0]), np.ones(len(inner)),
                                   np.exp(extremes[1, :, 1])))
    green = pred['clip'][editable, 1, None]
    bounds = []
    for limit, ratio in zip(limits, (lower_ratio, upper_ratio)):
        rgb = np.maximum(limit, green*ratio)
        out = pred['harmonic'].copy()
        base = pred['masked_native'][use].astype(float)
        out[use] = base + weight[use, None]*(rgb[use[editable]]-base)
        bounds.append(out)
    low, high = bounds
    for key in ('harmonic', 'inner', 'outer', 'outer_colour', 'outer_luminance'):
        assert (low <= pred[key]+2e-7).all() and (pred[key] <= high+2e-7).all()
    excess = np.maximum(low[scoring]-reference[scoring], 0) + np.maximum(
        reference[scoring]-high[scoring], 0)
    return dict(rgb_mae_lower_bound=float(excess.mean()),
                per_colour=excess.mean(0).tolist(),
                outside_rgb_interval=int((excess>1e-8).any(-1).sum()))



def measured_residuals(d, dn, valid, use, pred):
    """Agreement on available CFA values, which also informed demosaicing."""
    cfa = d['cfa']
    measure = dn.astype(float)/d['maximum']*d['wb'][cfa]
    report = {}
    for key in ('harmonic', 'inner', 'outer', 'outer_colour', 'outer_luminance'):
        own = np.take_along_axis(pred[key], cfa[..., None], -1)[..., 0]
        delta = abs(own-measure)
        report[key] = []
        for colour in range(3):
            error = delta[valid & use & (cfa == colour)]
            report[key].append({'count': int(error.size), 'mae': float(error.mean())
                                if error.size else None})
    return report

def score(d, dn, valid, decode, white, reference, area, boundary):
    pred, use, editable, fraction, both, inner, outer, weight = separate(
        d, dn, valid, decode, white)
    f = fraction[(use & area)[editable]]
    return {
        'scores': {k: replay.seam_metrics(im, reference, d['y_coeff'], area, boundary)
                   for k, im in pred.items() if k != 'masked_native'},
        'inner_contribution_p10_p50_p90': np.quantile(f, [.1, .5, .9]).tolist()
        if f.size else None,
        'available_cfa_residuals': measured_residuals(d, dn, valid, use, pred),
        'both_scored_pixels': int((both & (use & area)[editable]).sum()),
        'attainable_diagnostic': bound(d, pred, use, editable, weight, inner, outer,
                                        reference, area),
    }


def run(scene):
    d, path = replay.read_case(scene)
    decode = replay.decoder(d, path)
    dn = np.rint(d['mosaic']*d['maximum']).astype(np.float32)
    valid = d['valid']
    report = {}
    if scene == 'sun':
        report['approved'] = score(d, dn, valid, decode, d['maximum'], d['target'],
                                   d['target_area'], valid)
    known = d['roi'] & ~binary_dilation(~valid, iterations=4)
    white = int(np.floor(np.quantile(dn[known], .97)))
    held = valid & (dn > white)
    clipped = dn.copy()
    clipped[held] = white
    current_valid = valid & ~held
    area = known & binary_dilation(held & known, iterations=2)
    report['holdout_97'] = score(d, clipped, current_valid, decode, white, decode(dn),
                                 area, replay.distance(current_valid, d['cfa'])<=2.)
    return report


def main():
    target = replay.WORKTREE/'tests/results/local-highlight-fill-v2/linear.npz'
    assert hashlib.sha256(target.read_bytes()).hexdigest() == 'f0eb010bd462001f9b6d669ed4c94aa74782b66a89c452f26d211b40df98387a'
    cases = {name: run(name) for name in ('sun', 'magenta')}
    Path(sys.argv[1]).write_text(json.dumps({
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'cases': cases,
    }, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
