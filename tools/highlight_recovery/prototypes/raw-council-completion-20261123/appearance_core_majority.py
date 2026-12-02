"""Test a majority-censored centre as a trigger for appearance rendering."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label, maximum_filter

from raw_first_attribution import read, score
from raw_first_real import C, EXE, O, R, RAW, native
from local_highlight_fill import derive_preserve_mask, implement_local_fill
from evaluate_highlight_masked_rgb import headroom_weight, masked_recovery
from evaluate_loca_ratio_control import load
from evaluate_sun_no_rb import apply
from highlight_gate_trials import retain_green

sys.path.insert(0, str(O.parent / 'raw-ratio-propagation-20261117'))
from ratio_fusion import propagate


def measure_ring(d, own):
    """Robust angular colour variation in the fully sampled exterior ring."""
    c = d['cfa']
    distance = distance_transform_edt(~own)
    yy, xx = np.indices(own.shape)
    cy, cx = np.argwhere(own).mean(axis=0)
    angle = np.arctan2(yy - cy, xx - cx)
    ring = (distance >= 1) & (distance <= 8) & d['valid'] & (d['mosaic'] > 0)
    sample = d['mosaic'] * d['wb'][c]
    steps, spreads = [], []
    for phase in (0., .25, .5, .75):
        sector = np.floor((angle + np.pi) * (16 / (2*np.pi)) + phase).astype(int) % 16
        colors = []
        for i in range(16):
            measures = [sample[ring & (sector == i) & (c == k)] for k in range(3)]
            if min(map(len, measures)) < 8:
                return None
            logs = np.log([np.median(ch) for ch in measures])
            colors.append(logs[[0, 2]] - logs[1])
        colors = np.asarray(colors)
        steps.append(np.max(abs(colors - np.roll(colors, 1, axis=0)), axis=0))
        spreads.append(np.ptp(colors, axis=0))
    return dict(step=steps[0].tolist(), step_max=np.max(steps, axis=0).tolist(),
                step_min=np.min(steps, axis=0).tolist(), spread=spreads[0].tolist())


def render(d, current):
    b, before, v, c, coeff, core, w = (d[k] for k in
                                       ('base','before','valid','cfa','y_coeff','core','weight'))
    components, n = label(maximum_filter(~v, size=7), structure=np.ones((3,3), bool))
    size = np.bincount(components.ravel(), minlength=n+1)
    n_core = np.bincount(components[core], minlength=n+1)
    eligible = n_core * 2 > size
    eligible[0] = False
    if not eligible.any():
        return current.copy(), dict(majority=[], changed=0, component_core_fractions=[])
    _, fill, info, _ = implement_local_fill(b, before, v, c, coeff, preserve_mask=core)
    use = eligible[components] & info['affected'] & (w > 0) & ~core
    use &= (b > 0).all(-1) & (current >= 0).all(-1)
    out = current.astype(float).copy()
    proposal = fill[use] * np.maximum(1., before[use, 1] / fill[use, 1])[:, None]
    out[use] = b[use] + w[use, None] * (proposal - b[use])
    out[use, 1] = np.maximum(out[use, 1], before[use, 1])
    assert np.isfinite(out).all() and np.array_equal(out[~use], current[~use])
    assert (out[use, 1] >= before[use, 1] - 1e-12).all()
    rings = [measure_ring(d, components == i) for i in np.flatnonzero(eligible)]
    return out, dict(outer_ring=rings, majority=np.flatnonzero(eligible).tolist(),
                     changed=int(np.any(out != current, axis=-1).sum()),
                     component_core_fractions=(n_core[eligible] / size[eligible]).tolist())


def challenge(sensor):
    path = RAW['_DSF4124' if sensor == 'xtrans' else 'IMGP1858']
    pattern = np.array([int(v) for v in subprocess.check_output(
        [str(EXE), str(path)], text=True).split()]).reshape(6, 6)
    yy, xx = np.indices((240, 240))
    x, y = xx - 120, yy - 120
    # Bright spatially extended highlight spanning two reflectances, with a stripe.
    brightness = .20 + 6. * np.exp(-((x / 42)**2 + (y / 37)**2))
    ridge_distance = x - (.30 * y + 50)
    stripe = .19 * np.exp(-(ridge_distance / 1.2)**2)
    intensity = brightness + stripe
    colour = np.where((y > 0)[..., None], [1.12, .72, .94], [1.14, .96, .53])
    truth = intensity[..., None] * colour
    cfa = pattern[yy % 6, xx % 6].astype(np.uint8)
    raw = np.take_along_axis(truth, cfa[..., None], -1)[..., 0]
    m = np.minimum(raw, 1.).astype(np.float32)
    v = raw < 1.
    before = native.demosaic(m, path, np.ones(4, np.float32), 1.)
    coeff, wb = np.array([.2126, .7152, .0722]), np.ones(3)
    core = derive_preserve_mask(v, cfa)
    w = headroom_weight(m, cfa, ~v, wb)
    bridge = load(R/'tests/results/rb-blend-support-v1/bridge/no-rb.dylib')
    stage = apply(bridge, before, .5, 3)
    base, _ = retain_green(before, stage, masked_recovery(before, stage, w), w)
    current, _, _ = propagate(m, cfa, v, wb, before, base, w, core, y_coeff=coeff)
    d = dict(base=base, before=before, valid=v, cfa=cfa, y_coeff=coeff, core=core, weight=w, mosaic=m, wb=wb)
    out, metrics = render(d, current)
    mask = binary_dilation(~v, iterations=8) & ~core & (truth.min(-1) < 1.)
    line = mask & (abs(ridge_distance) <= 1.5)
    assert line.any() and mask.any()
    metrics['fusion'] = score(current, truth, mask, line, coeff)
    metrics['candidate'] = score(out, truth, mask, line, coeff)
    metrics['score_pixels'], metrics['line_pixels'] = int(mask.sum()), int(line.sum())
    return metrics


if __name__ == '__main__':
    cases = {}
    for path in sorted(C.glob('*/inputs.npz')):
        name = path.parent.name
        d, current = read(path), read(path.with_name('result.npz'))['ratio']
        out, metrics = render(d, current)
        if name == 'sun':
            with np.load(R/'tests/results/local-highlight-fill-v2/linear.npz') as z:
                target, region = z['colour-y'], z['affected']
            metrics['fusion_rgb_mae'] = float(abs(current[region] - target[region]).mean())
            metrics['candidate_rgb_mae'] = float(abs(out[region] - target[region]).mean())
        cases[name] = metrics
    for path in sorted((O/'holdout-padded').glob('*-inputs.npz')):
        name = path.name.removesuffix('-inputs.npz')
        _, cases[name] = render(read(path), read(path.with_name(name+'-current.npz'))['current'])
    for name in ('warm_to_neutral', 'true_magenta', 'colour_boundary', 'no_op'):
        old = C.parent
        d = read(old/(name+'-colour-pair-inputs.npz'))
        current = read(old/(name+'-colour-pair.npz'))['current']
        out, cases[name] = render(d, current)
        truth = read(R/'tests/results/no-rb-synthetic'/(name+'.npz'))['truth']
        mask = binary_dilation(~d['valid'], iterations=8) & (truth.min(-1) < 1.)
        if mask.any():
            coeff = d['y_coeff']
            ty = truth[mask] @ coeff
            for variant, im in [('fusion', current), ('candidate', out)]:
                v = im[mask]
                cases[name][variant] = dict(rgb=float(abs(v - truth[mask]).mean()),
                    q=float(abs(v/(v @ coeff)[:, None] - truth[mask]/ty[:, None]).mean()))
    for name in ('bayer', 'xtrans'):
        cases['reflective_challenge_' + name] = challenge(name)
    Path(sys.argv[1]).write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cases=cases), indent=2, allow_nan=False) + '\n')

