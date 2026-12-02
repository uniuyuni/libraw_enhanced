"""Test additive light/background colour on RAW samples withheld by spatial block."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import least_squares

from appearance_operator_holdout import C, main_island, read, reflection


def fit(design, channel, response, train, additive):
    # Green fixes the arbitrary absolute scale of the intensity field. Its
    # intercept absorbs the field's constant; the field has no constant term.
    columns = design.shape[1]
    initial = np.r_[np.array([np.median(response[train & (channel == k)])
                               for k in range(3)]), np.zeros(columns), 0., 0.]

    def model(parameters):
        offset = parameters[:3]
        spatial = design @ parameters[3:3+columns]
        slope = np.exp([parameters[-2], 0., parameters[-1]])
        if additive:
            return offset[channel] + slope[channel]*spatial
        return slope[channel]*(offset[1] + spatial)

    lower, upper = np.full(initial.shape, -np.inf), np.full(initial.shape, np.inf)
    lower[-2:] = -4.
    upper[-2:] = 4.
    scale = float(np.median(response[train]))
    res = least_squares(lambda p: (model(p)[train] - response[train])/scale,
                        initial, bounds=(lower, upper), max_nfev=70)
    return model(res.x), bool(res.success)


def evaluate(d):
    m, cfa, valid, wb = (d[k] for k in ('mosaic','cfa','valid','wb'))
    island = main_island(~valid)
    distance = distance_transform_edt(~island)
    pocket = (distance >= 1.) & (distance <= 12.) & valid & (m > 0.)
    yy, xx = np.indices(m.shape)
    cy, cx = np.argwhere(island).mean(axis=0)
    x = (xx[pocket] - cx) / 64.
    y = (yy[pocket] - cy) / 64.
    dist = distance[pocket] / 12.
    angle = np.arctan2(y,x)
    design = np.column_stack((x,y,x*x,x*y,y*y,dist,dist*dist))
    channels = cfa[pocket]
    sample = m[pocket] * wb[channels]
    angular = np.floor((angle + np.pi)*8/(2*np.pi)).astype(int)%8
    masks = {'outer_train': dist <= (4./12.),
             'alternate_arcs_0': angular%2 == 0,
             'alternate_arcs_1': angular%2 == 1}
    cases = {}
    for name, held in masks.items():
        counts = [int((held & (channels == k)).sum()) for k in range(3)]
        methods = {}
        for mode in ('proportional', 'additive'):
            out, converged = fit(design, channels, sample, ~held, mode == 'additive')
            errors = abs(out[held] - sample[held]) / sample[held]
            methods[mode] = dict(relative_mae=errors.mean().item(), converged=converged,
                                 relative_mae_RGB=[errors[channels[held] == k].mean().item()
                                                   for k in range(3)],
                                 non_positive=int((out[held] <= 0).sum()))
        cases[name] = dict(n=counts, methods=methods)
    return cases


if __name__ == '__main__':
    collection = {'sun': read(C/'sun/inputs.npz'),
                  'warm': read(C.parent/'warm_to_neutral-colour-pair-inputs.npz'),
                  'reflection': reflection()}
    cases = {k: evaluate(v) for k, v in collection.items()}
    Path(sys.argv[1]).write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        purpose='Does an additive mixing model improve out-of-block prediction outside the clipped component?',
        cases=cases), allow_nan=False, indent=2) + '\n')

