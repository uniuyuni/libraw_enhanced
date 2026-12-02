"""Replay both recovery operators with two artificial RAW white levels."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt, label, maximum_filter

from appearance_core_majority import (
    C, EXE, R, RAW, apply, derive_preserve_mask, headroom_weight, load,
    masked_recovery, native, propagate, read, render, retain_green,
)
from raw_first_real import demosaicer


def synthetic_demosaicer(sensor):
    path = RAW['_DSF4124' if sensor == 'xtrans' else 'IMGP1858']

    def run(m):
        return native.demosaic(m, path, np.ones(4, np.float32), 1.)

    return run


def reflection():
    yy, xx = np.indices((240, 240))
    x, y = xx - 120, yy - 120
    brightness = .20 + 6. * np.exp(-((x / 42)**2 + (y / 37)**2))
    stripe = .19 * np.exp(-((x - (.30*y + 50))/1.2)**2)
    rgb = (brightness + stripe)[..., None] * np.where(
        (y > 0)[..., None], [1.12, .72, .94], [1.14, .96, .53])
    pattern = np.array([int(v) for v in subprocess.check_output(
        [str(EXE), str(RAW['_DSF4124'])], text=True).split()]).reshape(6, 6)
    cfa = pattern[yy%6, xx%6].astype(np.uint8)
    own = np.take_along_axis(rgb, cfa[..., None], -1)[..., 0]
    return dict(mosaic=np.minimum(1., own).astype(np.float32), cfa=cfa, valid=own < 1.,
                y_coeff=np.array([.2126, .7152, .0722]), wb=np.ones(3))


def main_island(mask):
    expanded = maximum_filter(mask, size=7)
    components, n = label(expanded, structure=np.ones((3, 3), bool))
    size = np.bincount(components.ravel(), minlength=n+1)
    size[0] = 0
    assert n > 0
    return components == size.argmax()


def channel_scores(predictions, recorded, use, c):
    counts = [int((use & (c == k)).sum()) for k in range(3)]
    mae = {}
    for method, pred in predictions.items():
        mae[method] = []
        for k in range(3):
            region = use & (c == k)
            error = abs(pred[region] - recorded[region])
            mae[method].append(float(error.mean()) if error.size >= 16 else None)
    return dict(n=counts, mae=mae)


def compare(d, run, white, alpha, recovery):
    m, c, v, coeff, wb = (d[k] for k in ('mosaic','cfa','valid','y_coeff','wb'))
    w_ceiling = (alpha * white[c]).astype(np.float32)
    artificially_invalid = ~v | (m >= w_ceiling)
    hidden = v & artificially_invalid
    # Every newly censored original value is replaced before demosaicing and
    # before any reconstruction input is calculated.
    clipped = np.minimum(m, w_ceiling)
    exposed = (clipped / alpha).astype(np.float32)
    assert (hidden & (clipped != w_ceiling)).sum() == 0
    native_before = run(exposed)
    weight = headroom_weight(exposed, c, artificially_invalid, white)
    core = derive_preserve_mask(~artificially_invalid, c)
    stage = recovery(native_before)
    base, _ = retain_green(native_before, stage, masked_recovery(native_before, stage, weight), weight)
    fusion, _, _ = propagate(exposed, c, ~artificially_invalid, wb, native_before, base,
                             weight, core, y_coeff=coeff)
    instance = dict(base=base, before=native_before, valid=~artificially_invalid, cfa=c,
                    y_coeff=coeff, core=core, weight=weight, mosaic=exposed, wb=wb)
    appearance, stats = render(instance, fusion)
    original_island = main_island(~v)
    new_island = main_island(artificially_invalid)
    use = hidden & (weight > 0) & ~core & new_island
    preds = {name: np.take_along_axis(rgb, c[..., None], -1)[..., 0] * alpha
             for name, rgb in [('fusion', fusion), ('appearance', appearance)]}
    recorded = m * wb[c]
    summary = channel_scores(preds, recorded, use, c)
    y, x = np.indices(use.shape)
    cy, cx = np.argwhere(original_island).mean(axis=0)
    distance = distance_transform_edt(~original_island)
    block_masks = {'inner': distance <= 3, 'outer': distance > 3,
                   'left': x < cx, 'right': x >= cx, 'upper': y < cy, 'lower': y >= cy}
    blocks = {name: channel_scores(preds, recorded, use & band, c)
              for name, band in block_masks.items()}
    wins = [
        alternate < base
        for block in blocks.values()
        for base, alternate in zip(block['mae']['fusion'], block['mae']['appearance'])
        if base is not None and alternate is not None
    ]
    return dict(alpha=alpha, hidden_sites=int(hidden.sum()),
                changed_in_scored=int(np.any(appearance != fusion, axis=-1)[use].sum()),
                scored_sites=int(use.sum()), total=summary, blocks=blocks,
                all_18_groups_win=len(wins) == 18 and all(wins), group_wins=sum(wins),
                groups_with_support=len(wins))


def evaluate_all():
    c = C.parent
    inputs = {'sun': read(C/'sun/inputs.npz'),
              'warm': read(c/'warm_to_neutral-colour-pair-inputs.npz'),
              'reflection': reflection()}
    bridge = load(R/'tests/results/rb-blend-support-v1/bridge/no-rb.dylib')
    out = {}
    for name, d in inputs.items():
        run = demosaicer(d, 'sun')[0] if name == 'sun' else synthetic_demosaicer('xtrans')
        if name == 'warm':
            p = np.array([int(v) for v in subprocess.check_output(
                [str(EXE), str(RAW['_DSF4124'])], text=True).split()]).reshape(6, 6)
            y, x = np.indices(d['cfa'].shape)
            phases = [(j, i) for i in range(6) for j in range(6)
                      if np.array_equal(d['cfa'], p[(y+j)%6,(x+i)%6])]
            assert phases, "saved warm CFA must match the X-Trans header"
            dy, dx = phases[0]
            original_run = run

            def run(m):
                pad = ((6+dy, 6), (6+dx, 6))
                return original_run(np.pad(m, pad, mode='reflect'))[6+dy:-6,6+dx:-6]

        # The known real reference is white-averaging ON. Existing synthetic
        # controls use the frozen no-RB stage.
        def recovery(before):
            if name == 'sun':
                return native.recover(before, .50, white_average=True)
            return apply(bridge, before, .50, 3)

        m, cfa, valid = (d[k] for k in ('mosaic','cfa','valid'))
        white = np.array([np.median(m[(cfa == k) & ~valid]) for k in range(3)])
        assert np.all(white > 0)
        out[name] = dict(white=white.tolist(), cases=[
            compare(d, run, white, alpha, recovery) for alpha in (.90, .80)])
    return out


if __name__ == '__main__':
    result = evaluate_all()
    Path(sys.argv[1]).write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        holdout='Previously valid RAW above lower white; both candidate inputs recomputed.',
        caveat='CPU cutout, artificial clipping without real exposure noise.',
        cases=result), allow_nan=False, indent=2) + '\n')

