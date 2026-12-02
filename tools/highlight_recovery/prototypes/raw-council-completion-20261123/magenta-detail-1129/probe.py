"""Fixed-support B-detail ablation and leakage-free near-saturation holdout.

Run with pixi run python /private/tmp/shadewave_magenta_detail_1129.py OUTPUT.json.
Output parent must exist; CPU decoder and fixtures are inherited from the replay.
"""
from pathlib import Path
import hashlib
import importlib.util
import inspect
import json
import sys

import numpy as np
from scipy.ndimage import binary_dilation

SOURCE = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123/magenta-anchor-1129/probe.py')
spec = importlib.util.spec_from_file_location('anchor', SOURCE)
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)
old = a.old

# Keep the replay implementation in one place. Freeze both RGB masks derived
# from the fitted baseline, and change only the B-detail prediction term.
source = inspect.getsource(a.candidate)
source = source.replace('def candidate(before, dn, maximum, valid, cfa, decode, guard):',
    'def candidate(before, dn, maximum, valid, cfa, decode, guard, detail=1., fixed=None, pseudo=False):')
source = source.replace('slope * blue_detail[use]', 'detail[k] * slope * blue_detail[use]')
source = source.replace('detail=1., fixed=None', 'detail=(1., 1.), fixed=None')
source = source.replace('amended[use] = dn[use] + weight * np.maximum(proposed - dn[use], 0.)',
    'amended[use] = proposed if pseudo else dn[use] + weight * np.maximum(proposed - dn[use], 0.)')
source = source.replace('    changed = amended > dn', '    if pseudo:\n        return None, amended, use_by_colour, stats, None\n    changed = amended > dn')
source = source.replace('changed = amended > dn', 'changed = amended > dn if fixed is None else fixed[0]')
source = source.replace('active = np.any(delta != 0., axis=-1) & ~np.signbit(before).any(-1)',
    'active = (np.any(delta != 0., axis=-1) & ~np.signbit(before).any(-1)) if fixed is None else fixed[1]')
source = source.replace('return final, amended, use_by_colour, stats',
    'return final, amended, use_by_colour, stats, (changed, active)')
namespace = dict(a.__dict__)
exec(compile(source, str(SOURCE), 'exec'), namespace)
candidate = namespace['candidate']


def compare(d, decode, raw, valid, dn, domain, truth):
    maximum, cfa = d['maximum'], d['cfa']
    clip = decode(dn)
    fitted, f_dn, use, stats, fixed = candidate(clip, dn, maximum, valid, cfa, decode, False)
    zero, z_dn, z_use, _, _ = candidate(clip, dn, maximum, valid, cfa, decode, False, detail=(0., 0.), fixed=fixed)
    green, g_dn, g_use, _, _ = candidate(clip, dn, maximum, valid, cfa, decode, False, detail=(0., 1.), fixed=fixed)
    replay, replay_dn, _, _ = a.candidate(clip, dn, maximum, valid, cfa, decode, False)
    assert np.array_equal(fitted.view(np.uint32), replay.view(np.uint32))
    assert np.array_equal(f_dn.view(np.uint32), replay_dn.view(np.uint32))
    assert all(np.array_equal(use[k], z_use[k]) for k in (0, 1))
    assert all(np.array_equal(use[k], g_use[k]) for k in (0, 1))
    _, _, seam = old.variants(clip, dn, maximum, valid, cfa, decode)
    result = {}
    for name, image, values in [('clip', clip, dn), ('fitted', fitted, f_dn),
                                ('zero', zero, z_dn), ('green_only', green, g_dn)]:
        per = {}
        for k in (0, 1):
            mask = domain & use[k]
            per[str(k)] = {'eligible': int(mask.sum()),
                'mae_dn': float(np.abs(values[mask] - raw[mask]).mean()) if raw is not None and mask.any() else None}
        # Saturated native truth is unknown; baseline difference is diagnostic only.
        ref = truth if truth is not None else clip
        result[name] = {'raw': per,
            'rgb': old.metrics(image, ref, d['y_coeff'], domain, dn / maximum, valid, cfa, d['wb'], d['transform']),
            'fixed_boundary': old.edge_measure(image, ref, seam, d['y_coeff'], d['transform'], domain)}
    return {'score_count': int(domain.sum()), 'results': result, 'slopes_support': stats,
            'baseline_rgb_dn_bit_equal': True, 'identical_eligibility': True,
            'fixed_rgb_changed_count': int(fixed[0].sum()), 'fixed_rgb_active_count': int(fixed[1].sum()),
            'native_reference_is_baseline_diagnostic': truth is None}


def real(mode):
    d, path = old.read_case('magenta')
    maximum, roi = d['maximum'], d['roi']
    raw = np.rint(d['mosaic'] * maximum).astype(np.float32)
    valid = d['valid'].copy()
    dn = raw.copy()
    decode = old.decoder(d, path)
    if mode == 'native':
        domain = roi & binary_dilation(~valid, iterations=2)
        truth = None
    else:
        known = roi & ~binary_dilation(~valid, iterations=4)
        white = int(np.floor(np.quantile(raw[known], mode)))
        held = valid & (raw > white)
        dn[held] = white
        valid[held] = False
        domain = known & binary_dilation(held & known, iterations=2)
        truth = decode(raw)
    return compare(d, decode, None if mode == 'native' else raw, valid, dn, domain, truth)


def synthetic(kind, sensor):
    path = old.RAW['_DSF4124' if sensor == 'xtrans' else 'IMGP1858']
    y, x = np.indices((174, 174))
    pattern = np.array([int(v) for v in old.subprocess.check_output([str(old.EXE), str(path)], text=True).split()]).reshape(6, 6)
    cfa = pattern[y % 6, x % 6]
    field = .45 + .96*np.exp(-(((x-.3*y)-65.)/18)**2)
    structure = .055*np.cos(y*.76+x*.92)
    rgb = field[..., None]*np.array([1.18, .81, .71])
    if kind == 'shared':
        rgb += structure[..., None]*np.array([1.18, .81, .71])
    else:
        rgb[..., 2] += structure*2.
    maximum = 16319.
    raw0 = np.take_along_axis(rgb, cfa[..., None], axis=-1)[..., 0]*maximum
    valid = raw0 < maximum
    dn = np.minimum(raw0, maximum).astype(np.float32)
    raw = raw0.astype(np.float32)
    roi = (y > 25) & (y < 149) & (x > 25) & (x < 149)
    d = dict(cfa=cfa, wb=np.array([1.8, 1., 1.65]), maximum=maximum,
             y_coeff=np.array([.2126, .7152, .0722]), transform=np.eye(3))
    decode = old.decoder(d, path)
    domain = roi & binary_dilation(~valid, iterations=2)
    return compare(d, decode, raw, valid, dn, domain, decode(raw))


def held_sites():
    d, _ = old.read_case('magenta')
    maximum, cfa, roi = d['maximum'], d['cfa'], d['roi']
    truth = np.rint(d['mosaic'] * maximum).astype(np.float32)
    original_valid = d['valid'].copy()
    y, x = np.indices(cfa.shape)
    # Fixed 6-pixel checkerboard blocks within ROI; use a near-white observed
    # target band. Selection is fixed before fitting; all held samples are 0.
    near = roi & original_valid & (truth >= .70*maximum) & (truth < maximum) & (cfa != 2)
    folds = []
    for fold in (0, 1):
        held = near & (((y//6 + x//6) % 2) == fold)
        dn = truth.copy()
        dn[held] = 0.
        valid = original_valid.copy()
        valid[held] = False
        _, f_dn, use, stats, _ = candidate(None, dn, maximum, valid, cfa, None, False, pseudo=True)
        _, z_dn, z_use, _, _ = candidate(None, dn, maximum, valid, cfa, None, False, detail=(0., 0.), pseudo=True)
        assert all(np.array_equal(use[k], z_use[k]) for k in (0, 1))
        per = {}
        for k in (0, 1):
            m = held & use[k]
            fe = np.abs(f_dn[m]-truth[m]); ze = np.abs(z_dn[m]-truth[m])
            per[str(k)] = {'held_count': int((held & (cfa == k)).sum()), 'eligible_count': int(m.sum()),
                'slope': stats[str(k)]['slope'], 'fitted_mae_dn': float(fe.mean()) if m.any() else None,
                'zero_mae_dn': float(ze.mean()) if m.any() else None,
                'paired_fitted_minus_zero_mae_dn': float((fe-ze).mean()) if m.any() else None}
        folds.append(per)
    return {'description': 'fixed 6px checkerboard; observed near-white R/G; removed before every spatial field and fit; B remains observed',
            'truth_used_only_for_target_selection_and_scoring': True, 'held_placeholder_dn': 0,
            'floor_and_taper_omitted': True, 'folds': folds}


if __name__ == '__main__':
    output = Path(sys.argv[1])
    result = {'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'anchor_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              'real': {str(mode): real(mode) for mode in ('native', .9, .97)},
              'held': held_sites(),
              'synthetic': {f'{sensor}_{kind}': synthetic(kind, sensor)
                            for sensor in ('bayer', 'xtrans') for kind in ('shared', 'blue_only')}}
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
