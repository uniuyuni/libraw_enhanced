"""Fixed CPU comparison: ratio-anchor guard near missing same-colour sites.

Inputs, decoding, scoring and the synthetic fixtures come from the 11/29
boundary replay. Output directory must already exist. The native reference is
only a diagnostic because the original saturated samples have no known truth.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_cdt, distance_transform_edt, gaussian_filter
from PIL import Image, ImageDraw

SOURCE = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123/magenta-boundary-1129/shadewave_magenta_boundary_1129.py')
spec = importlib.util.spec_from_file_location('boundary', SOURCE)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)


def candidate(before, dn, maximum, valid, cfa, decode, guard):
    """Reproduce both_smooth_delta, guarding only the colour-ratio anchors."""
    raw = dn / maximum
    blue = valid & (cfa == 2) & (raw > 0)
    count = gaussian_filter(blue.astype(float), 1.2)
    values = gaussian_filter(np.where(blue, raw, 0.).astype(float), 1.2)
    b = np.divide(values, count, out=np.zeros_like(values), where=count > 1e-8)
    supporting = (count > .07) & (b > .02)
    log_b = np.log(np.maximum(b, .02))
    blue_detail = old.high(log_b)
    slow = log_b - blue_detail
    amended = dn.copy()
    use_by_colour, stats = {}, {}
    for k in (0, 1):
        same = valid & (cfa == k) & (raw > 0) & supporting
        anchors = same.copy()
        missing = (~valid) & (cfa == k)
        if guard and missing.any():
            anchors &= distance_transform_edt(~missing) > 2.
        ratio = np.zeros(raw.shape)
        ratio[anchors] = np.log(raw[anchors]) - slow[anchors]
        support = gaussian_filter(anchors.astype(float), 3.)
        field = gaussian_filter(ratio, 3.)
        q = np.divide(field, support, out=np.zeros_like(field), where=support > .02)
        use = missing & supporting & (support > .04) & (dn >= 0)
        use_by_colour[k] = use
        # The detail fit deliberately uses the original unguarded support.
        slope = 0.
        if same.any():
            fill = gaussian_filter(np.where(same, np.log(np.maximum(raw, 1e-8)), 0.), 1.2)
            local_count = gaussian_filter(same.astype(float), 1.2)
            own_log = np.divide(fill, local_count, out=slow.copy(), where=local_count > .08)
            own_detail = old.high(own_log)
            # Keep the original, unguarded support in the slope fit as well.
            fit_support = gaussian_filter(same.astype(float), 3.)
            fit = same & (local_count > .12) & (fit_support > .04)
            energy = float(np.sum(blue_detail[fit] ** 2))
            if energy > 1e-8:
                slope = float(np.clip(np.sum(own_detail[fit] * blue_detail[fit]) / energy, 0., 1.))
        proposed = maximum * np.exp(slow[use] + q[use] + slope * blue_detail[use])
        weight = (old.sstep((count[use] - .07) / .07) *
                  old.sstep((support[use] - .04) / .06) *
                  old.sstep((b[use] - .02) / .02))
        amended[use] = dn[use] + weight * np.maximum(proposed - dn[use], 0.)
        stats[str(k)] = dict(anchors_before=int(same.sum()), anchors_after=int(anchors.sum()),
                             supported=int(use.sum()), slope=slope)
    changed = amended > dn
    assert np.array_equal(amended[(cfa == 2) | valid].view(np.uint32), dn[(cfa == 2) | valid].view(np.uint32))
    assert np.array_equal(amended[dn < 0].view(np.uint32), dn[dn < 0].view(np.uint32))
    edited = decode(amended)
    within = binary_dilation(changed, iterations=2) & ~np.signbit(before).any(-1)
    out = before.copy()
    if changed.any():
        dist = distance_transform_cdt(~changed, metric='taxicab')
        weight = old.sstep((3. - dist[within]) / 2.)[:, None]
        out[within] = before[within] + weight * (edited[within] - before[within])
    delta = out - before
    active = np.any(delta != 0., axis=-1) & ~np.signbit(before).any(-1)
    filtered = gaussian_filter(delta, (.9, .9, 0.))
    final = before.copy()
    if active.any():
        dist = distance_transform_cdt(active, metric='taxicab')
        final[active] = np.maximum(0., before[active] + old.sstep(dist[active] / 2.)[:, None] * filtered[active])
    assert np.array_equal(final[~active].view(np.uint32), before[~active].view(np.uint32))
    negative = np.signbit(before).any(-1)
    assert np.array_equal(final[negative].view(np.uint32), before[negative].view(np.uint32))
    return final, amended, use_by_colour, stats


def score(d, decode, raw, valid, dn, domain, truth, out=None):
    maximum, cfa, Y, wb = (d[k] for k in ('maximum', 'cfa', 'y_coeff', 'wb'))
    clip = decode(dn)
    ordinary, plain_dn, plain_use, plain_stats = candidate(clip, dn, maximum, valid, cfa, decode, False)
    guarded, guard_dn, guard_use, guard_stats = candidate(clip, dn, maximum, valid, cfa, decode, True)
    # Independent call to the existing replay checks the entire zero-guard RGB result.
    existing, _, seam = old.variants(clip, dn, maximum, valid, cfa, decode)
    assert np.array_equal(ordinary.view(np.uint32), existing['both_smooth_delta'].view(np.uint32))
    results = {}
    for name, image, values, uses in [('clip', clip, dn, {}), ('ordinary', ordinary, plain_dn, plain_use),
                                      ('guarded', guarded, guard_dn, guard_use)]:
        per_colour = {}
        for k in (0, 1):
            held = domain & (~valid) & (cfa == k)
            # Held domain is identical, even where the estimator has no support.
            per_colour[str(k)] = dict(count=int(held.sum()),
                mae_dn=float(np.abs(values[held] - raw[held]).mean()) if raw is not None and held.any() else None,
                supported=int((held & uses[k]).sum()) if k in uses else None,
                raised=int((held & (values > dn)).sum()))
        results[name] = dict(raw=per_colour,
            rgb=old.metrics(image, truth, Y, domain, dn / maximum, valid, cfa, wb, d['transform']),
            fixed_boundary=old.edge_measure(image, truth, seam, Y, d['transform'], domain))
    lost = {str(k): int((domain & plain_use[k] & ~guard_use[k]).sum()) for k in (0, 1)}
    if out is not None:
        yy, xx = np.where(d['roi'])
        sl = np.s_[yy.min():yy.max()+1, xx.min():xx.max()+1]
        panel = Image.new('RGB', (720, 265), (25, 25, 25))
        pen = ImageDraw.Draw(panel)
        for i, (label, image) in enumerate([('clip', clip), ('ordinary', ordinary), ('guarded', guarded)]):
            pen.text((240*i+5, 6), label, fill='white')
            panel.paste(old.encode(image[sl], d, -4).resize((240, 240), Image.Resampling.NEAREST), (240*i, 25))
        panel.save(out / 'anchor-native.png')
    return dict(score_count=int(domain.sum()), results=results, ordinary_support=plain_stats,
                guarded_support=guard_stats, lost_support_in_score_domain=lost,
                baseline_rgb_bit_equal=True)


def real(mode, out):
    d, path = old.read_case('magenta')
    maximum, cfa, roi = (d[k] for k in ('maximum', 'cfa', 'roi'))
    raw = np.rint(d['mosaic'] * maximum).astype(np.float32)
    valid = d['valid'].copy()
    dn = raw.copy()
    decode = old.decoder(d, path)
    truth = decode(raw)
    if mode == 'native':
        domain = roi & binary_dilation(~valid, iterations=2)
    else:
        known = roi & ~binary_dilation(~valid, iterations=4)
        white = int(np.floor(np.quantile(raw[known], mode)))
        held = valid & (raw > white)
        dn[held] = white
        valid[held] = False
        domain = known & binary_dilation(held & known, iterations=2)
    result = score(d, decode, raw if mode != 'native' else None, valid, dn,
                   domain, truth, out if mode == 'native' else None)
    result['native_reference_is_diagnostic'] = mode == 'native'
    if mode != 'native':
        result['artificial_white_dn'] = white
    return result


def synthetic(kind, sensor):
    path = old.RAW['_DSF4124' if sensor == 'xtrans' else 'IMGP1858']
    y, x = np.indices((174, 174))
    pattern = np.array([int(v) for v in old.subprocess.check_output([str(old.EXE), str(path)], text=True).split()]).reshape(6, 6)
    cfa = pattern[y % 6, x % 6]
    xx = x - .3*y
    field = .45 + .96*np.exp(-((xx-65.)/18)**2)
    structure = .055*np.cos(y*.76+x*.92)
    rgb = field[..., None]*np.array([1.18, .81, .71])
    if kind == 'shared':
        rgb += structure[..., None]*np.array([1.18, .81, .71])
    else:
        rgb[..., 2] += structure*2.
    maximum = 16319.
    wb = np.array([1.8, 1., 1.65])
    raw_unrounded = np.take_along_axis(rgb, cfa[..., None], axis=-1)[..., 0]*maximum
    valid = raw_unrounded < maximum
    dn = np.minimum(raw_unrounded, maximum).astype(np.float32)
    raw = raw_unrounded.astype(np.float32)
    roi = (y > 25) & (y < 149) & (x > 25) & (x < 149)
    d = dict(cfa=cfa, wb=wb, maximum=maximum, y_coeff=np.array([.2126, .7152, .0722]), transform=np.eye(3))
    decode = old.decoder(d, path)
    truth = decode(raw)
    domain = roi & binary_dilation(~valid, iterations=2)
    return score(d, decode, raw, valid, dn, domain, truth)


if __name__ == '__main__':
    out = Path(sys.argv[1])
    if not out.is_dir():
        raise ValueError('Output directory must already exist')
    result = dict(code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  replay_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                  real={str(mode): real(mode, out) for mode in ('native', .90, .97)},
                  synthetic={f'{sensor}_{kind}': synthetic(kind, sensor)
                             for sensor in ('bayer', 'xtrans') for kind in ('shared', 'blue_only')})
    (out / 'anchor-results.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
