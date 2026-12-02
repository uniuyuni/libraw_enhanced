"""Harmonic extension of residuals around fitted outer RAW trends."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label

ROOT = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
WORKTREE = ROOT.parent.parent/'PythonProjects/ShadeWave'
sys.path[:0] = [str(ROOT), str(WORKTREE/'scripts')]
from highlight_luminance_colour import extend_fields
from review_local_holdout_1128 import candidates, decoder, errors, implement_local_fill, read_case
from review_support_transition import distance, seam_metrics
from appearance_core_majority import derive_preserve_mask, headroom_weight


def fields_from_outer_raw(d, dn, valid, island, needed, *, with_angle):
    """Fit log cameraRGB outside, continuing the boundary slope inside."""
    yy, xx = np.indices(valid.shape)
    cy, cx = np.argwhere(island).mean(axis=0)
    theta = np.arctan2(yy-cy, xx-cx)
    outside = distance_transform_edt(~island)
    inside = distance_transform_edt(island)
    # Tangent continuation is bounded to the measured 12 px span.
    u = (outside - np.minimum(inside, 12)) / 12
    columns = [np.ones_like(u), u, np.maximum(u, 0)**2]
    if with_angle:
        c, s = np.cos(theta), np.sin(theta)
        columns.extend([c, s, np.cos(2*theta), np.sin(2*theta), u*c, u*s])
    design = np.stack(columns, axis=-1)
    band = (outside > 0) & (outside <= 12) & valid & (dn > 0)
    log_rgb = np.empty((int(needed.sum()), 3))
    for colour in range(3):
        use = band & (d['cfa'] == colour)
        value = dn[use] / d['maximum'] * d['wb'][colour]
        if value.size < 4*design.shape[-1]:
            return None
        target = np.log(value)
        beta, _, rank, _ = np.linalg.lstsq(design[use], target, rcond=.01)
        if rank != design.shape[-1]:
            return None
        # Keep continuation at most one stop beyond either measured extreme.
        log_rgb[:, colour] = np.clip(design[needed] @ beta, target.min()-np.log(2),
                                     target.max()+np.log(2))
    y = np.exp(log_rgb) @ d['y_coeff']
    if not (y > 0).all():
        return None
    fields = np.zeros(dn.shape + (3,))
    fields[needed] = np.stack((log_rgb[:, 0]-log_rgb[:, 1],
                               log_rgb[:, 2]-log_rgb[:, 1], np.log(y)), axis=-1)
    return fields


def blend(proposal, out, pred, mask, weight):
    rgb = proposal[mask]
    floor = pred['clip'][mask, 1]
    rgb = rgb * np.maximum(1., floor / rgb[:, 1])[:, None]
    base = pred['masked_native'][mask]
    out[mask] = base + weight[mask, None]*(rgb-base)
    return out


def outputs(d, dn, valid, decode, white):
    pred, use = candidates(d, dn, valid, decode, white)
    weight = headroom_weight(dn/d['maximum'], d['cfa'], ~valid,
                             np.full(3, white/d['maximum']))
    core = derive_preserve_mask(valid, d['cfa'])
    _, proposal, maps, _ = implement_local_fill(pred['masked_native'], pred['clip'],
                                               valid, d['cfa'], d['y_coeff'],
                                               preserve_mask=core)
    reconstructed = blend(proposal, pred['fusion'].astype(float), pred, use, weight)
    assert np.array_equal(reconstructed, pred['harmonic'])
    components, _ = label(maps['expanded_invalid'], structure=np.ones((3, 3), bool))
    eligible = np.unique(components[use])
    assert (eligible > 0).all()
    fitted = {}
    for component in eligible:
        island = components == component
        editable = island & maps['affected']
        needed = binary_dilation(editable)
        pair = [fields_from_outer_raw(d, dn, valid, island, needed, with_angle=flag)
                for flag in (False, True)]
        if all(trend is not None for trend in pair):
            fitted[component] = (editable, pair)
    rows = {}
    for with_angle in (False, True):
        corrections = {}
        for component, (editable, pair) in fitted.items():
            trend = pair[int(with_angle)]
            extension, _, info = extend_fields(trend, ~editable)
            assert info['available']
            corrections[component] = (editable, trend[editable] - extension[editable])

        mode = 'angular_trend' if with_angle else 'distance_trend'
        variants = [(mode, np.array([1., 1., 1.]))]
        if with_angle:
            variants.extend([('angular_colour', np.array([1., 1., 0.])),
                             ('angular_luminance', np.array([0., 0., 1.]))])
        for name, keep in variants:
            revised = proposal.copy()
            increments = []
            update = np.zeros_like(use)
            for editable, correction in corrections.values():
                increment = correction * keep
                increments.append(increment)
                update |= editable & use
                # H(anchor - trend) + trend = H(anchor) + trend - H(trend).
                rgb = proposal[editable]
                ratios = np.empty_like(rgb)
                ratios[:, 0] = rgb[:, 0] / rgb[:, 1] * np.exp(increment[:, 0])
                ratios[:, 1] = 1.
                ratios[:, 2] = rgb[:, 2] / rgb[:, 1] * np.exp(increment[:, 1])
                luminance = (rgb @ d['y_coeff']) * np.exp(increment[:, 2])
                normalized = ratios / (ratios @ d['y_coeff'])[:, None]
                revised[editable] = normalized * luminance[:, None]
            result = blend(revised, pred['harmonic'].copy(), pred, update, weight)
            assert np.array_equal(result[~update].view(np.uint64),
                                  pred['harmonic'][~update].view(np.uint64))
            assert np.isfinite(result).all() and (result[update]>0).all()
            assert np.all(result[update, 1] >=
                          np.minimum(pred['clip'][update, 1], pred['masked_native'][update, 1])-1e-7)
            pred[name] = result
            rows[name] = dict(update=int(update.sum()), supported_components=len(increments),
                              eligible_components=len(eligible), delta_abs_p95=(
                                  float(np.quantile(abs(np.concatenate(increments)), .95))
                                  if increments else None))
    return {k: v for k, v in pred.items() if k != 'masked_native'}, rows


def run(name):
    d, path = read_case(name)
    decode = decoder(d, path)
    dn = np.rint(d['mosaic']*d['maximum']).astype(np.float32)
    original_valid = d['valid']
    reference = decode(dn)
    known = d['roi'] & ~binary_dilation(~original_valid, iterations=4)
    report = {}
    if name == 'sun':
        pred, changes = outputs(d, dn, original_valid, decode, d['maximum'])
        area = d['target_area']
        report['approved'] = {
            k: {**seam_metrics(im, d['target'], d['y_coeff'], area, original_valid),
                **changes.get(k, {})} for k, im in pred.items()}
    for pct in (.90, .97):
        white = int(np.floor(np.quantile(dn[known], pct)))
        held = original_valid & (dn > white)
        clipped = dn.copy()
        clipped[held] = white
        valid = original_valid & ~held
        area = known & binary_dilation(held & known, iterations=2)
        pred, changes = outputs(d, clipped, valid, decode, white)
        scored = errors(d, pred, reference, held & known, area)
        boundary = distance(valid, d['cfa']) <= 2.
        report[str(pct)] = {
            k: {**scored[k], **seam_metrics(im, reference, d['y_coeff'], area, boundary),
                **changes.get(k, {})} for k, im in pred.items()}
    return report


def main():
    target = WORKTREE/'tests/results/local-highlight-fill-v2/linear.npz'
    assert hashlib.sha256(target.read_bytes()).hexdigest() == 'f0eb010bd462001f9b6d669ed4c94aa74782b66a89c452f26d211b40df98387a'
    cases = {}
    for name in ('sun', 'magenta'):
        cases[name] = run(name)
        print(name, flush=True)
    Path(sys.argv[1]).write_text(json.dumps({
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'cases': cases,
    }, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
