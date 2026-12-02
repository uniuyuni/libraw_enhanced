"""Measure ambiguity of different highlight colours with identical recorded CFA."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

from appearance_core_majority import (
    EXE, R, RAW, apply, derive_preserve_mask, headroom_weight, load,
    masked_recovery, native, propagate, render, retain_green,
)


def camera_truth():
    yy, xx = np.indices((240, 240))
    y, x = yy - 120., xx - 120.
    y_scene = .20 + 6. * np.exp(-((x/42)**2 + (y/37)**2))
    neutral = y_scene[..., None] * np.array([1.12, .80, .65])
    return neutral, y, x


def evaluate(sensor, phase):
    truth_a, y, x = camera_truth()
    # Smooth zero-tapered alteration of a saturated channel only. G and B are
    # identical and at least one stays below clipping at every scored location.
    possible = (truth_a[..., 0] > 1.04) & (truth_a[..., 1] < .98)
    distance = distance_transform_edt(possible)
    fade = np.minimum(distance / 3., 1.)
    envelope = fade*fade*(3.-2.*fade)
    stripe = np.exp(-((y - .27*x - 31.) / 1.25)**2)
    truth_b = truth_a.copy()
    truth_b[..., 0] += envelope * (.34 + .34*stripe)
    raw = RAW['_DSF4124' if sensor == 'xtrans' else 'IMGP1858']
    pattern = np.array([int(v) for v in subprocess.check_output(
        [str(EXE), str(raw)], text=True).split()]).reshape(6, 6)
    yy, xx = np.indices(x.shape)
    cfa = pattern[(yy+phase)%6, (xx+phase)%6].astype(np.uint8)
    signals = [np.take_along_axis(a, cfa[..., None], -1)[..., 0]
               for a in (truth_a, truth_b)]
    clipped = [np.minimum(f, 1.).astype(np.float32) for f in signals]
    valid = signals[0] < 1.
    assert np.array_equal(valid, signals[1] < 1.)
    assert np.array_equal(clipped[0].view(np.uint32), clipped[1].view(np.uint32))
    m = clipped[0]
    # Shift the input into the native header's CFA origin and remove 6px of
    # reflected guard in native coordinates, preserving the interior phase.
    pad = ((6+phase, 6), (6+phase, 6))
    before = native.demosaic(np.pad(m, pad, mode='reflect'), raw,
                             np.ones(4, np.float32), 1.)[6+phase:-6,6+phase:-6]
    wb = np.ones(3)
    coeff = np.array([.2126, .7152, .0722])
    weight = headroom_weight(m, cfa, ~valid, wb)
    core = derive_preserve_mask(valid, cfa)
    stage = apply(load(R/'tests/results/rb-blend-support-v1/bridge/no-rb.dylib'), before, .5, 3)
    base, _ = retain_green(before, stage, masked_recovery(before, stage, weight), weight)
    current, _, _ = propagate(m, cfa, valid, wb, before, base, weight,
                              core, y_coeff=coeff)
    inputs = dict(base=base, before=before, valid=valid, cfa=cfa, y_coeff=coeff,
                  core=core, weight=weight, mosaic=m, wb=wb)
    appearance, details = render(inputs, current)
    mask = possible & ~core & (weight > 0)
    stripe_mask = mask & (stripe > .6)
    assert mask.any() and stripe_mask.any()
    assert (core & possible).sum() == 0
    a, b = truth_a[mask], truth_b[mask]
    y_a, y_b = a @ coeff, b @ coeff
    q_a, q_b = a/y_a[:, None], b/y_b[:, None]
    measures = {}
    for method, output in [('fusion', current), ('appearance', appearance)]:
        out = output[mask]
        out_q = out / (out @ coeff)[:, None]
        measures[method] = dict(
            rgb_a=float(abs(out-a).mean()), rgb_b=float(abs(out-b).mean()),
            q_a=float(abs(out_q-q_a).mean()), q_b=float(abs(out_q-q_b).mean()),
            stripe_y_a=float(abs((output[stripe_mask] - truth_a[stripe_mask]) @ coeff).mean()),
            stripe_y_b=float(abs((output[stripe_mask] - truth_b[stripe_mask]) @ coeff).mean()),
        )
    return dict(sensor=sensor, phase=phase, input_mosaic_equal=True,
                valid_equal=True, score_pixels=int(mask.sum()),
                stripe_pixels=int(stripe_mask.sum()), selected=details['changed'],
                selected_in_score=int(np.any(appearance != current, axis=-1)[mask].sum()),
                rgb_minimax_mae_bound=float(abs(a-b).mean()/2.),
                q_minimax_mae_bound=float(abs(q_a-q_b).mean()/2.),
                stripe_y_minimax_mae_bound=float(abs(
                    (truth_a[stripe_mask]-truth_b[stripe_mask]) @ coeff).mean()/2.),
                methods=measures)


if __name__ == '__main__':
    cases = [evaluate(sensor, phase) for sensor in ('bayer', 'xtrans')
             for phase in (0, 1)]
    Path(sys.argv[1]).write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        caveat='Ideal clip, analytic camera RGB scene, configured simulated sensor, not inference about the real sun.',
        cases=cases), indent=2, allow_nan=False) + '\n')

