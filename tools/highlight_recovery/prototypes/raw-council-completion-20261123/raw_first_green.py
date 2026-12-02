"""Test an observed green carrier for clipped red and blue samples."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter

from raw_first_attribution import read, score
from raw_first_real import C, O, R, RAW, demosaicer, native
from highlight_raw_luminance import local_plane

sys.path.insert(0, str(O.parent / 'raw-ratio-propagation-20261117'))
from hull import enclosed


def reconstruct(d, current, run, *, real):
    m, c, v, before, wb, w, core = (d[k] for k in
                                    ('mosaic','cfa','valid','before','wb','weight','core'))
    active = (w > 0) & ~core & (current >= 0).all(-1) & (d['base'] >= 0).all(-1)
    missing = active & ~v
    own = np.take_along_axis(current, c[..., None], axis=-1)[..., 0].astype(float)
    green = current[..., 1]
    green_samples = (c == 1) & v & (m > 0)
    fit, supported, _ = local_plane(m.astype(float) * wb[1], green_samples.astype(float),
                                    radius=3)
    fit_ok = supported & enclosed(green_samples, 3)
    before_ok = ~maximum_filter((c == 1) & ~green_samples, size=7)
    result, counts, mosaics = {}, {}, {}
    for name, carrier, allowed in (
        ('direct', green, np.zeros_like(v)),
        ('raw_green_plane', fit, fit_ok),
        ('native_green', before[..., 1], before_ok),
    ):
        use = missing & allowed & (c != 1) & (green > 0) & (carrier > 0) & np.isfinite(carrier)
        pred = own / wb[c]
        pred[use] *= carrier[use] / green[use]
        new = m.copy()
        new[missing] = np.maximum(m[missing], pred[missing])
        assert np.array_equal(new[~missing].view(np.uint32), m[~missing].view(np.uint32))
        decoded = run(new)
        image = current.copy()
        if real:
            image[active] = current[active] + w[active, None] * (decoded[active] - current[active])
        else:
            image[active] = decoded[active]
        image[..., 1][active] = np.maximum(image[..., 1][active], before[..., 1][active])
        assert np.isfinite(image).all() and np.array_equal(image[~active], current[~active])
        assert np.array_equal(image[(w == 0) | core], d['base'][(w == 0) | core])
        result[name] = image
        counts[name] = int(use.sum())
        mosaics[name] = new
    return result, counts, mosaics, missing


def synthetic(path):
    name = path.name.removesuffix('-inputs.npz')
    d = read(path)
    current = read(path.with_name(name + '-current.npz'))['current']
    header = RAW['_DSF4124' if '_xtrans_' in name else 'IMGP1858']
    wb = np.ones(4, dtype=np.float32)

    def run(m):
        return native.demosaic(m, header, wb, 1.)

    assert np.array_equal(run(d['mosaic']), d['before'])
    result, counts, mosaics, missing = reconstruct(d, current, run, real=False)
    z = read(path.with_name(name + '-truth.npz'))
    truth, mask = z['truth'], z['score']
    yy, xx = np.indices(mask.shape)
    off = 60 + int(name[-1])
    line = mask & (abs(yy - off - (.32 * (xx - off) + 38)) <= 1.5)
    expected = np.take_along_axis(truth, d['cfa'][..., None], axis=-1)[..., 0]
    metrics = {}
    for method, image in result.items():
        metrics[method] = score(image, truth, mask, line, d['y_coeff'])
        metrics[method]['missing_CFA'] = float(abs(mosaics[method][missing] -
                                                     expected[missing]).mean())
        metrics[method]['above_one'] = int((image > 1).sum())
    return dict(support=counts, missing=int(missing.sum()), score=metrics)


def real(name):
    d = read(C / name / 'inputs.npz')
    current = read(C / name / 'result.npz')['ratio']
    run, phase, _ = demosaicer(d, name)
    result, counts, _, missing = reconstruct(d, current, run, real=True)
    result['fusion'] = current
    if name == 'sun':
        with np.load(R / 'tests/results/local-highlight-fill-v2/linear.npz') as z:
            target = z['colour-y']
            mask = z['affected']
        metrics = {k: float(abs(v[mask] - target[mask]).mean()) for k, v in result.items()}
    else:
        from observed_gradient import score as real_score
        metrics = real_score(result, d['roi'] & (d['weight'] > 0) & ~d['core'],
                             d['y_coeff'], None)
    return dict(support=counts, missing=int(missing.sum()), score=metrics, phase=phase)


if __name__ == '__main__':
    synthetic_cases = {}
    for path in sorted((O / 'holdout-padded').glob('magenta_warm_line_*-inputs.npz')):
        synthetic_cases[path.name] = synthetic(path)
    real_cases = {name: real(name) for name in ('sun', 'flower_petals')}
    Path(sys.argv[1]).write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        synthetic=synthetic_cases, real=real_cases), indent=2, allow_nan=False) + '\n')

