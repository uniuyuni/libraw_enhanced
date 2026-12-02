"""Attribute RAW reconstruction errors to donor colour and luminance separately."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from raw_first_real import O, RAW, native


def read(path):
    with np.load(path) as archive:
        return dict(archive)


def score(rgb, truth, mask, line, coeff):
    y = rgb @ coeff
    true_y = truth @ coeff
    assert (y[mask] > 0).all()
    return dict(rgb=float(abs(rgb[mask] - truth[mask]).mean()),
                q=float(abs(rgb[mask] / y[mask, None] -
                            truth[mask] / true_y[mask, None]).mean()),
                line_y=float(abs(y[line] - true_y[line]).mean()))


def evaluate(path):
    name = path.name.removesuffix('-inputs.npz')
    d = read(path)
    current = read(path.with_name(name + '-current.npz'))['current']
    z = read(path.with_name(name + '-truth.npz'))
    truth, mask = z['truth'], z['score']
    m, cfa, coeff, before = (d[k] for k in ('mosaic', 'cfa', 'y_coeff', 'before'))
    edit = (d['weight'] > 0) & ~d['core'] & (current >= 0).all(-1)
    missing = edit & ~d['valid']
    header = RAW['_DSF4124' if '_xtrans_' in name else 'IMGP1858']
    wb = np.ones(4, dtype=np.float32)
    assert np.array_equal(native.demosaic(m, header, wb, 1.), before)
    actual = np.take_along_axis(truth, cfa[..., None], axis=-1)[..., 0]
    current_y = current @ coeff
    true_y = truth @ coeff
    assert (current_y[missing] > 0).all() and (true_y[missing] > 0).all()
    ratio = np.ones_like(current_y)
    ratio[missing] = true_y[missing] / current_y[missing]
    variants = {
        'direct': current,
        'oracle_luminance': current * ratio[..., None],
        'oracle_colour': truth / ratio[..., None],
        'oracle_both': truth,
    }
    yy, xx = np.indices(m.shape)
    off = 60 + int(name[-1])
    line = mask & (abs(yy - off - (.32 * (xx - off) + 38)) <= 1.5)
    result = {}
    for label, donor in variants.items():
        own = np.take_along_axis(donor, cfa[..., None], axis=-1)[..., 0]
        new = m.copy()
        new[missing] = np.maximum(m[missing], own[missing])
        assert np.array_equal(new[~missing].view(np.uint32), m[~missing].view(np.uint32))
        decoded = native.demosaic(new, header, wb, 1.)
        image = current.copy()
        image[edit] = decoded[edit]
        image[..., 1][edit] = np.maximum(image[..., 1][edit], before[..., 1][edit])
        assert np.isfinite(image).all()
        assert np.array_equal(image[~edit], current[~edit])
        result[label] = score(image, truth, mask, line, coeff)
        result[label]['missing_cfa'] = float(abs(new[missing] - actual[missing]).mean())
        result[label]['clamped'] = int((own[missing] < m[missing]).sum())
    return result


if __name__ == '__main__':
    cases = {}
    for src in sorted((O / 'holdout-padded').glob('magenta_warm_line_*-inputs.npz')):
        cases[src.name] = evaluate(src)
        print(src.name, cases[src.name], flush=True)
    Path(sys.argv[1]).write_text(json.dumps(dict(
        purpose='Attribution with withheld truth. Oracles are diagnostics only.',
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cases=cases), indent=2, allow_nan=False) + '\n')

