"""Paired native demosaic intervention on two small known-truth scenes."""
from functools import partial
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter
from scipy.optimize import least_squares

root = Path('/Users/uniuyuni/PythonProjects/ShadeWave')
prototype = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
raws = Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/inputs/existing-test-raws')
sys.path.insert(0, str(root / 'scripts'))
from highlight_trial_native import demosaic

luma = np.array([.2126, .7152, .0722])
wb = np.ones(4, np.float32)


def spot(p, x, y, channel):
    cx, cy = p[:2]
    background, amplitude, sx, sy = p[2:].reshape(4, 3)
    return background[channel] + amplitude[channel] * np.exp(
        -.5 * (((x - cx) / sx[channel]) ** 2 + ((y - cy) / sy[channel]) ** 2)
    )


def observe(rgb, cfa):
    return np.take_along_axis(rgb, cfa[..., None], axis=-1)[..., 0]


def run(decode, mosaic, cfa, actual, center, scored, line=None, current=None):
    y, x = np.indices(cfa.shape)
    x = (x - center[0]) / 28
    y = (y - center[1]) / 28
    lost = mosaic >= 1
    edits = binary_dilation(lost, iterations=6) & scored
    observed = (~lost) & (x*x + y*y < 2.4**2)
    samples = observed & ((np.indices(cfa.shape).sum(axis=0) % 3) == 0)
    coords = x[samples], y[samples], cfa[samples]
    p0 = np.r_[0, 0, [.2]*3, [1.3]*3, [1.0]*6]
    lo = np.r_[[-.35]*2, [0.]*3, [.1]*3, [.35]*6]
    hi = np.r_[[ .35]*2, [.7]*3, [4.]*3, [2.5]*6]
    fit = least_squares(lambda p: spot(p, *coords) - mosaic[samples],
                        p0, bounds=(lo, hi), loss='soft_l1', f_scale=.035)
    if not fit.success:
        raise RuntimeError(fit.message)

    synthetic = spot(fit.x, x, y, cfa)
    simulated_clipped = decode(np.minimum(synthetic, 1))
    simulated_open = decode(synthetic)
    delta = simulated_open - simulated_clipped
    before = decode(mosaic)
    truth = decode(actual)
    unmasked = before + delta
    pre_y, post_y, true_y = before @ luma, unmasked @ luma, truth @ luma
    chromatic = edits & (post_y > 0) & (pre_y > 0) & (unmasked >= 0).all(-1)
    paired = before.copy()
    paired[edits] = unmasked[edits]
    preserve_y = before.copy()
    preserve_y[chromatic] = (unmasked[chromatic]
                             * (pre_y[chromatic]/post_y[chromatic])[:, None])
    fusion_y_paired_chroma = None
    if current is not None:
        fusion_y_paired_chroma = current.copy()
        fusion_y = current @ luma
        use = chromatic & (fusion_y > 0)
        fusion_y_paired_chroma[use] = (unmasked[use]
                                       * (fusion_y[use]/post_y[use])[:, None])
        assert np.array_equal(fusion_y_paired_chroma[~edits], current[~edits])
        np.testing.assert_allclose((fusion_y_paired_chroma @ luma)[use], fusion_y[use],
                                   rtol=2e-7)
    q_eval = edits & (true_y > .08)
    reference_hp = true_y - gaussian_filter(true_y, 1.5)

    def score(img):
        yi = img @ luma
        hp = yi - gaussian_filter(yi, 1.5)
        q = img[q_eval] / np.maximum(yi[q_eval, None], .08)
        qt = truth[q_eval] / true_y[q_eval, None]
        return {
            'rgb_mae': float(abs(img[edits] - truth[edits]).mean()),
            'chroma_q_mae': float(abs(q - qt).mean()),
            'detail_y_mae': float(abs(hp[edits] - reference_hp[edits]).mean()),
            'line_detail_y_mae': None if line is None else
                float(abs(hp[line & edits] - reference_hp[line & edits]).mean()),
        }

    for candidate in (paired, preserve_y):
        assert np.array_equal(candidate[~edits], before[~edits])
    return {
        'fit_raw_mae': float(abs(synthetic[observed] - mosaic[observed]).mean()),
        'lost': int(lost.sum()),
        'edits': int(edits.sum()),
        'raw_untouched': True,
        'same_demosaic_truth': True,
        'clip': score(before),
        'saved_fusion': None if current is None else score(current),
        'paired': score(paired),
        'fusion_y_paired_chroma': None if current is None else score(fusion_y_paired_chroma),
        'paired_fixed_y': score(preserve_y),
    }


def main(output):
    cases = {}
    for sensor, path in [('bayer', raws/'IMGP1858/IMGP1858.PEF'),
                         ('xtrans', raws/'_DSF4124/_DSF4124.RAF')]:
        key = f'magenta_warm_line_{sensor}_p0'
        base = prototype/'holdout-padded'
        with np.load(base/(key+'-inputs.npz')) as d, np.load(base/(key+'-truth.npz')) as z:
            with np.load(base/(key+'-current.npz')) as saved:
                current = saved['current']
            cfa = d['cfa']
            decode = partial(demosaic, path=path, wb=wb, maximum=1.)
            assert np.array_equal(decode(d['mosaic']), d['before'])
            y, x = np.indices(cfa.shape)
            smooth = spot(np.array([.04, -.05, .22,.25,.20, 1.4,1.0,1.25,
                                    1.01,.98,1.08, .95,1.01,1.08]),
                          (x-117)/28, (y-121)/28, cfa)
            cases[sensor] = {
                'smooth_control': run(decode, np.minimum(smooth, 1).astype(np.float32),
                                      cfa, smooth, (117, 121), d['roi']),
                'coloured_edge_and_line': run(
                    decode, d['mosaic'], cfa, observe(z['truth'], cfa),
                    (117, 121), z['score'], abs(y-60-(.32*(x-60)+38)) <= 1.5, current),
            }
    output.write_text(json.dumps({
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'method': 'Fit a shared-centre Gaussian with channel-specific widths only to live RAW samples. Add the unclipped-minus-clipped native demosaic delta, optionally projecting to baseline Y.',
        'cases': cases,
    }, indent=2)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
