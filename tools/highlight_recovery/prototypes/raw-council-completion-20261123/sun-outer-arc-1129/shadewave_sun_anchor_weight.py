"""Test measured support as the conductance of harmonic boundary edges."""
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_dilation, label, uniform_filter
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

PROTOTYPE = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
WORKTREE = PROTOTYPE.parent.parent/'PythonProjects/ShadeWave'
sys.path[:0] = [str(PROTOTYPE/'sun-outer-arc-1129'), str(PROTOTYPE), str(WORKTREE/'scripts')]
import shadewave_sun_trend_fill as replay


def solve(fields, editable, strength):
    index = np.full(editable.shape, -1, np.int64)
    n = int(editable.sum())
    index[editable] = np.arange(n)
    degree = np.zeros(n)
    rhs = np.zeros((n, 3))
    rows, cols = [], []
    for left, right in ((np.s_[:, :-1], np.s_[:, 1:]),
                        (np.s_[:-1, :], np.s_[1:, :])):
        for a, b in ((left, right), (right, left)):
            ia, ib = index[a], index[b]
            interior = (ia >= 0) & (ib >= 0)
            rows.append(ia[interior])
            cols.append(ib[interior])
            boundary = (ia >= 0) & (ib < 0)
            weights = strength[b][boundary]
            np.add.at(degree, ia[interior], 1.)
            np.add.at(degree, ia[boundary], weights)
            np.add.at(rhs, ia[boundary], weights[:, None]*fields[b][boundary])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    diag = np.arange(n)
    matrix = coo_matrix((np.r_[-np.ones(len(rows)), degree],
                         (np.r_[rows, diag], np.r_[cols, diag])),
                        shape=(n, n)).tocsc()
    value = spsolve(matrix, rhs)
    assert np.allclose(matrix @ value, rhs, atol=1e-9, rtol=0)
    return value


def relative_support(valid, cfa, core):
    fractions = []
    for k in range(3):
        sites = cfa == k
        possible = uniform_filter(sites.astype(float), size=13, mode='constant')
        measured = uniform_filter((sites & valid).astype(float), size=13, mode='constant')
        fractions.append(np.clip(np.divide(measured, possible, where=possible>0,
                                            out=np.zeros_like(measured)), 0., 1.))
    density = np.minimum.reduce(fractions)
    return np.where(core, 0., density)


def outputs(d, dn, valid, decode, white):
    pred, use = replay.candidates(d, dn, valid, decode, white)
    weight = replay.headroom_weight(dn/d['maximum'], d['cfa'], ~valid,
                                    np.full(3, white/d['maximum']))
    core = replay.derive_preserve_mask(valid, d['cfa'])
    ycoef = d['y_coeff']
    _, proposal, maps, _ = replay.implement_local_fill(pred['masked_native'], pred['clip'],
                                                       valid, d['cfa'], ycoef,
                                                       preserve_mask=core)
    reconstructed = replay.blend(proposal, pred['fusion'].astype(float), pred, use, weight)
    assert np.array_equal(reconstructed, pred['harmonic'])
    editable = maps['affected']
    anchors = maps['outer_boundary'] | maps['display_held_boundary']
    support = relative_support(valid, d['cfa'], core)
    fields = np.zeros_like(proposal)
    rgb = pred['masked_native'][anchors].astype(float)
    fields[anchors] = np.column_stack((np.log(rgb[:, 0])-np.log(rgb[:, 1]),
                                       np.log(rgb[:, 2])-np.log(rgb[:, 1]),
                                       np.log(rgb @ ycoef)))
    rows = {}
    outer = maps['outer_boundary']
    mean = float(support[outer].mean()) if outer.any() else 0.
    for name, strength in (('outer_uniform', 1.+3.*outer),
                           ('outer_equal_mean', 1.+3.*mean*outer),
                           ('outer_observed', 1.+3.*support)):
        revised = proposal.copy()
        if editable.any():
            recovered = solve(fields, editable, strength)
            # Weighted Laplacian retains the maximum principle for the fields.
            assert (recovered >= fields[anchors].min(0)-1e-9).all()
            assert (recovered <= fields[anchors].max(0)+1e-9).all()
            flat = solve(fields, editable, np.ones_like(strength))
            ratios = np.column_stack((np.exp(flat[:, 0]), np.ones(len(flat)),
                                      np.exp(flat[:, 1])))
            control = ratios * (np.exp(flat[:, 2])/(ratios @ ycoef))[:, None]
            assert np.allclose(control, proposal[editable], atol=1e-10, rtol=0)

            ratios = np.column_stack((np.exp(recovered[:, 0]), np.ones(len(flat)),
                                      np.exp(recovered[:, 1])))
            revised[editable] = ratios * (np.exp(recovered[:, 2])/(ratios @ ycoef))[:, None]
        variant = replay.blend(revised, pred['harmonic'].copy(), pred, use, weight)
        assert np.array_equal(variant[~use].view(np.uint64),
                              pred['harmonic'][~use].view(np.uint64))
        assert np.isfinite(variant).all()
        pred[name] = variant
        rows[name] = {'applied': int(use.sum()),
                      'changed': int(np.any(variant != pred['harmonic'], axis=-1).sum()),
                      'outer_mean_strength': float(strength[maps['outer_boundary']].mean())
                      if maps['outer_boundary'].any() else None}
    return {k: v for k, v in pred.items() if k != 'masked_native'}, rows



def anchor_box_bound(d, observed, valid, decode, white, reference, score):
    """Optimistic error bound over any positive reweighting of fixed anchors."""
    pred, use = replay.candidates(d, observed, valid, decode, white)
    weight = replay.headroom_weight(observed/d['maximum'], d['cfa'], ~valid,
                                    np.full(3, white/d['maximum']))
    core = replay.derive_preserve_mask(valid, d['cfa'])
    base = pred['masked_native'].astype(float)
    _, _, maps, _ = replay.implement_local_fill(base, pred['clip'], valid, d['cfa'],
                                                d['y_coeff'], preserve_mask=core)
    labels, _ = label(maps['expanded_invalid'], structure=np.ones((3, 3), bool))
    low = pred['harmonic'].copy()
    high = low.copy()
    for component in np.unique(labels[use]):
        editable = maps['affected'] & (labels == component)
        ring = binary_dilation(editable) & ~editable
        support = base[ring]
        limit_r = np.array([np.min(support[:, 0]/support[:, 1]),
                            np.max(support[:, 0]/support[:, 1])])
        limit_b = np.array([np.min(support[:, 2]/support[:, 1]),
                            np.max(support[:, 2]/support[:, 1])])
        anchor_y = support @ d['y_coeff']
        corners = np.asarray(list(product(limit_r, [1.], limit_b)))
        denominator = corners @ d['y_coeff']
        assert (denominator > 0).all()
        chroma = corners / denominator[:, None]
        m = use & editable
        green_floor = pred['clip'][m, 1, None]
        # RGB/Y is separately monotone in either ratio on this rectangle.
        # The old green floor takes max(RGB, green_floor * ratios).
        rgb_min = np.maximum(chroma.min(0)*anchor_y.min(), green_floor*corners.min(0))
        rgb_max = np.maximum(chroma.max(0)*anchor_y.max(), green_floor*corners.max(0))
        low[m] = base[m] + weight[m, None]*(rgb_min-base[m])
        high[m] = base[m] + weight[m, None]*(rgb_max-base[m])
    assert (low <= high+1e-12).all()
    assert (low <= pred['harmonic']+2e-7).all() and (high >= pred['harmonic']-2e-7).all()
    truth = reference[score]
    below = np.maximum(low[score]-truth, 0.)
    above = np.maximum(truth-high[score], 0.)
    return dict(rgb_mae_lower_bound=float((below+above).mean()),
                lower_bound_by_channel=(below+above).mean(0).tolist(),
                rgb_outside_interval=int((below+above > 1e-9).any(-1).sum()),
                scored_pixels=int(score.sum()),
                editable_scored_pixels=int((score & use).sum()))


def diagnose_sun_bound():
    d, path = replay.read_case('sun')
    decode = replay.decoder(d, path)
    dn = np.rint(d['mosaic']*d['maximum']).astype(np.float32)
    valid = d['valid']
    known = d['roi'] & ~binary_dilation(~valid, iterations=4)
    white = int(np.floor(np.quantile(dn[known], .97)))
    hidden = valid & (dn > white)
    censored = dn.copy()
    censored[hidden] = white
    area = known & binary_dilation(hidden & known, iterations=2)
    return {
        'approved': anchor_box_bound(d, dn, valid, decode, d['maximum'],
                                     d['target'], d['target_area']),
        'holdout_97': anchor_box_bound(d, censored, valid & ~hidden, decode, white,
                                       decode(dn), area),
    }


def main():
    target = WORKTREE/'tests/results/local-highlight-fill-v2/linear.npz'
    assert hashlib.sha256(target.read_bytes()).hexdigest() == 'f0eb010bd462001f9b6d669ed4c94aa74782b66a89c452f26d211b40df98387a'
    replay.outputs = outputs
    data = {name: replay.run(name) for name in ('sun', 'magenta')}
    Path(sys.argv[1]).write_text(json.dumps({
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'replay_sha256': hashlib.sha256(Path(replay.__file__).read_bytes()).hexdigest(),
        'cases': data,
        'fixed_anchor_bounds_sun': diagnose_sun_bound(),
    }, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
