"""Combine independently supported RAW chroma with band-passed luminance."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_dilation

from appearance_detail_bandpass import bandpass
from appearance_local_curvature import evaluate
from appearance_core_majority import C,O,R,read,score
from highlight_raw_luminance import local_plane
from hull import enclosed


def combine(d,current):
    outputs, info = bandpass(d,current)
    base = outputs['bandpass_Y']
    active = np.any(outputs['majority'] != current,axis=-1)
    c, v, wb, m, coeff = (d[k] for k in ('cfa','valid','wb','mosaic','y_coeff'))
    output = base.copy()
    supported = np.zeros(active.shape,bool)
    if active.any():
        obs = m.astype(float) * wb[c]
        fields = []
        supported = active.copy()
        for k in range(3):
            sites = v & (c==k) & (obs>0)
            rgb, fit, _ = local_plane(obs,sites.astype(float),radius=3)
            supported &= fit & enclosed(sites,3) & (rgb>0)
            fields.append(rgb)
        proposed = np.stack([field[supported] for field in fields],axis=-1)
        chroma = proposed/(proposed@coeff)[:,None]
        y = base[supported] @ coeff
        floor = d['before'][...,1][supported]
        minimum = floor/chroma[:,1]
        output[supported] = chroma * np.maximum(y,minimum)[:,None]
        output[...,1][supported] = np.maximum(output[...,1][supported],floor)
    keep = d['core'] | (d['weight']==0) | (current<0).any(-1)
    assert np.isfinite(output).all() and np.array_equal(output[keep],current[keep])
    outputs['independent_q_and_bandpass_Y'] = output
    info['supported_raw_color'] = int(supported.sum())
    return outputs, info


def previous_regressions():
    old = C.parent
    result = {}
    for name in ('true_magenta','colour_boundary','no_op'):
        d = read(old/(name+'-colour-pair-inputs.npz'))
        current = read(old/(name+'-colour-pair.npz'))['current']
        outputs, stats = combine(d,current)
        truth = read(R/'tests/results/no-rb-synthetic'/(name+'.npz'))['truth']
        mask = binary_dilation(~d['valid'],iterations=8) & (truth.min(-1)<1.)
        result[name] = dict(supported=stats['supported_raw_color'],
              all_unchanged=all(np.array_equal(out,current) for out in outputs.values()))
        if mask.any():
            result[name]['score'] = {k:score(a,truth,mask,mask,d['y_coeff'])
                                     for k,a in outputs.items()}
    return result


if __name__ == '__main__':
    Path(sys.argv[1]).write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        additional=previous_regressions(), cases=evaluate(recovery=combine)),
        indent=2,allow_nan=False)+'\n')

